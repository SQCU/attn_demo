"""Device-independent schedule operands, ordinal arithmetic, and block axes."""
from __future__ import annotations

from functools import lru_cache
import math
from typing import NamedTuple
import torch

INVERSE_SQRT2 = 2.0 ** -0.5
CHIRP_RATE_Q16_DENOMINATOR = 1 << 16


def exclusive_prefix_offsets(counts: torch.Tensor) -> torch.Tensor:
    """Lower one counted ragged relation to its exclusive prefix offsets."""

    offsets = torch.empty(
        counts.shape[0] + 1,
        dtype=counts.dtype,
        device=counts.device,
    )
    offsets[:1].zero_()
    torch.cumsum(counts, dim=0, out=offsets[1:])
    return offsets


def positive_int64_bit_lengths(values: torch.Tensor) -> torch.Tensor:
    """Count positive int64 magnitude bits in six batched partition steps."""

    remaining = values
    lengths = torch.zeros_like(values)
    for shift in (32, 16, 8, 4, 2, 1):
        upper = remaining.ge(1 << shift)
        lengths += upper.to(torch.int64) * shift
        remaining = torch.where(
            upper,
            torch.bitwise_right_shift(remaining, shift),
            remaining,
        )
    return lengths + remaining.gt(0).to(torch.int64)


class ProductRefinementSchedule(NamedTuple):
    """One source-declared sequence of product-axis refinement events."""

    axis_extents: torch.Tensor
    temporal_axis_count: torch.Tensor
    stage_event_axis_ids: torch.Tensor
    stage_event_axis_digit_ordinals: torch.Tensor
    stage_event_radices: torch.Tensor
    stage_event_offsets: torch.Tensor


def dyadic_product_schedule(
    axis_extents: torch.Tensor,
    temporal_axis_count: int | torch.Tensor,
) -> ProductRefinementSchedule:
    """Build synchronized MSB-first dyadic stages for arbitrary ``R``/``T``."""

    extents = torch.as_tensor(axis_extents, dtype=torch.int64)
    temporal_count = torch.as_tensor(
        temporal_axis_count,
        dtype=torch.int64,
        device=extents.device,
    )
    maximum_extent = int(
        torch.cat((extents, extents.new_ones(1))).max().to("cpu")
    )
    stage_count = max(maximum_extent - 1, 0).bit_length()
    widths = positive_int64_bit_lengths((extents - 1).clamp_min(0))
    stages = torch.arange(
        stage_count,
        dtype=torch.int64,
        device=extents.device,
    )
    axes = torch.arange(
        extents.shape[0],
        dtype=torch.int64,
        device=extents.device,
    )
    active = stages[:, None] < widths[None, :]
    event_axis_ids = axes[None, :].expand(stage_count, -1)[active]
    event_axis_digit_ordinals = stages[:, None].expand(
        -1,
        extents.shape[0],
    )[active]
    event_counts = active.to(torch.int64).sum(1)
    return ProductRefinementSchedule(
        axis_extents=extents,
        temporal_axis_count=temporal_count,
        stage_event_axis_ids=event_axis_ids,
        stage_event_axis_digit_ordinals=event_axis_digit_ordinals,
        stage_event_radices=torch.full_like(event_axis_ids, 2),
        stage_event_offsets=exclusive_prefix_offsets(event_counts),
    )


def _schedule_event_suffix_divisors(
    schedule: ProductRefinementSchedule,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve one schedule's event operands without a dense child product."""

    axes = schedule.stage_event_axis_ids.to(device)
    radices = schedule.stage_event_radices.to(device)
    divisors = torch.ones_like(radices)
    running = torch.ones(
        schedule.axis_extents.shape[0],
        dtype=torch.int64,
        device=device,
    )
    for event in reversed(range(axes.shape[0])):
        axis = axes[event : event + 1]
        suffix = running.index_select(0, axis)
        divisors[event : event + 1] = suffix
        running.index_copy_(
            0,
            axis,
            suffix * radices[event : event + 1],
        )
    return axes, radices, divisors


def _schedule_digit_relation(
    coordinates: torch.Tensor,
    axes: torch.Tensor,
    radices: torch.Tensor,
    divisors: torch.Tensor,
) -> torch.Tensor:
    return torch.remainder(
        torch.div(
            coordinates[:, axes],
            divisors[None, :],
            rounding_mode="floor",
        ),
        radices[None, :],
    )


def schedule_morton_ranks(
    coordinates: torch.Tensor,
    schedule: ProductRefinementSchedule,
) -> torch.Tensor:
    """Rank rows in one finite rectangular generalized-Morton domain.

    The result is the contiguous position among coordinates inside
    ``schedule.axis_extents``, not a packed representation of a graph path.
    At each literal schedule event, the reduction counts only rectangular
    suffixes compatible with the already-fixed prefix.  It therefore handles
    non-power-of-radix extents without enumerating absent children or the
    complete coordinate product.
    """

    values = torch.as_tensor(coordinates, dtype=torch.int64)
    extents = schedule.axis_extents.to(values.device)
    axes, radices, divisors = _schedule_event_suffix_divisors(
        schedule,
        values.device,
    )
    digits = _schedule_digit_relation(values, axes, radices, divisors)
    prefix_lower_bounds = torch.zeros_like(values)
    compatible_axis_counts = extents[None, :].expand_as(values).clone()
    compatible_product_counts = extents.prod().expand(values.shape[0]).clone()
    ranks = values.new_zeros(values.shape[0])
    event_axes = axes.to(device="cpu").tolist()
    for event, axis in enumerate(event_axes):
        parent_lower = prefix_lower_bounds[:, axis]
        child_extent = divisors[event]
        child_lower = (
            parent_lower + digits[:, event] * child_extent
        )
        smaller_axis_count = (
            torch.minimum(extents[axis], child_lower) - parent_lower
        ).clamp_min(0)
        parent_axis_count = compatible_axis_counts[:, axis]
        other_axis_count = torch.div(
            compatible_product_counts,
            parent_axis_count,
            rounding_mode="floor",
        )
        ranks = ranks + smaller_axis_count * other_axis_count
        child_axis_count = (
            torch.minimum(extents[axis], child_lower + child_extent)
            - child_lower
        ).clamp_min(0)
        compatible_axis_counts[:, axis] = child_axis_count
        compatible_product_counts = other_axis_count * child_axis_count
        prefix_lower_bounds[:, axis] = child_lower
    return ranks


def butterfly_fold(
    even: torch.Tensor,
    odd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One unitary Haar butterfly: paired operands to smooth and detail."""

    return (even + odd) * INVERSE_SQRT2, (even - odd) * INVERSE_SQRT2


def butterfly_unfold(
    smooth: torch.Tensor,
    detail: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert one unitary Haar butterfly into its paired operands."""

    return (
        (smooth + detail) * INVERSE_SQRT2,
        (smooth - detail) * INVERSE_SQRT2,
    )


def _chirp_phase(
    block_count: int,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    domain_rank = block_extents.shape[0]
    phase = torch.zeros(
        (block_count,) + tuple(int(value) for value in block_extents),
        dtype=dtype,
        device=device,
    )
    rates = chirp_rates_q16.to(dtype) / float(CHIRP_RATE_Q16_DENOMINATOR)
    for axis in range(domain_rank):
        extent = int(block_extents[axis])
        local = (
            torch.arange(extent, dtype=dtype, device=device) + 0.5
        ) / float(extent) - 0.5
        local_shape = [1] * (domain_rank + 1)
        local_shape[axis + 1] = extent
        rate_shape = [block_count] + [1] * domain_rank
        phase = phase + rates[:, axis].reshape(rate_shape) * local.square().reshape(
            local_shape
        )
    return phase


def _modulation(count, extents, rates, dtype, device, sign):
    if isinstance(rates, int):
        n, = extents
        return _one_window(int(n), rates, dtype, device, sign)
    phase = _chirp_phase(count, extents, rates, dtype, device)
    return torch.polar(torch.ones_like(phase), sign * 2.0 * math.pi * phase)


@lru_cache(maxsize=64)
def _one_window(n, rate, dtype, device, sign):
    return _modulation(
        1, torch.tensor([n]), torch.tensor([[rate]], device=device), dtype, device, sign
    )


def _axis_haar_forward(tensor: torch.Tensor, axis: int) -> torch.Tensor:
    """Full-depth bounded orthonormal Haar along one axis, Mallat-packed."""

    parts: list[torch.Tensor] = []
    current = tensor
    while current.shape[axis] > 1:
        even = current[(slice(None),) * axis + (slice(0, None, 2),)]
        odd = current[(slice(None),) * axis + (slice(1, None, 2),)]
        pairs = odd.shape[axis]
        smooth_pairs, detail = butterfly_fold(even.narrow(axis, 0, pairs), odd)
        smooth = torch.cat(
            (smooth_pairs, even.narrow(axis, pairs, even.shape[axis] - pairs)),
            dim=axis,
        )
        parts.append(detail)
        current = smooth
    return torch.cat([current] + list(reversed(parts)), dim=axis)


def _axis_haar_inverse(tensor: torch.Tensor, axis: int) -> torch.Tensor:
    length = tensor.shape[axis]
    fold_pairs: list[int] = []
    current_length = length
    while current_length > 1:
        fold_pairs.append(current_length // 2)
        current_length = current_length - current_length // 2
    current = tensor.narrow(axis, 0, current_length)
    cursor = current_length
    for pairs in reversed(fold_pairs):
        detail = tensor.narrow(axis, cursor, pairs)
        cursor += pairs
        smooth_pairs = current.narrow(axis, 0, pairs)
        tail = current.narrow(axis, pairs, current.shape[axis] - pairs)
        even, odd = butterfly_unfold(smooth_pairs, detail)
        child_shape = list(even.shape)
        child_shape[axis] = pairs * 2
        interleaved = torch.stack((even, odd), dim=axis + 1).reshape(child_shape)
        current = torch.cat((interleaved, tail), dim=axis)
    return current


def analyze_spatial_axes(blocks: torch.Tensor, axes: range) -> torch.Tensor:
    """Apply unmodulated Haar analysis, retaining real input precision."""

    for axis in axes:
        blocks = _axis_haar_forward(blocks, axis)
    return blocks


def synthesize_spatial_axes(blocks: torch.Tensor, axes: range) -> torch.Tensor:
    for axis in reversed(axes):
        blocks = _axis_haar_inverse(blocks, axis)
    return blocks


def analyze_blocks(
    blocks: torch.Tensor,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor | int,
    temporal_axis_count: int,
    *,
    centered: bool = True,
) -> torch.Tensor:
    """Apply the declared within-block basis to already selected blocks."""

    modulation = _modulation(
        blocks.shape[0], block_extents, chirp_rates_q16, blocks.dtype, blocks.device, -1
    )
    temporal_axes = tuple(range(1, temporal_axis_count + 1))
    coefficients = blocks.to(modulation.dtype) * modulation[..., None]
    if temporal_axes:
        coefficients = torch.fft.fftn(coefficients, dim=temporal_axes, norm="ortho")
        if centered:
            coefficients = torch.fft.fftshift(coefficients, dim=temporal_axes)
    return analyze_spatial_axes(
        coefficients, range(temporal_axis_count + 1, block_extents.shape[0] + 1)
    )


def synthesize_blocks(
    coefficients: torch.Tensor,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor | int,
    temporal_axis_count: int,
    *,
    centered: bool = True,
) -> torch.Tensor:
    """Invert the same selected blocks, before cropping or placing the result."""

    coefficients = synthesize_spatial_axes(
        coefficients, range(temporal_axis_count + 1, block_extents.shape[0] + 1)
    )
    temporal_axes = tuple(range(1, temporal_axis_count + 1))
    blocks = coefficients
    if temporal_axes:
        blocks = torch.fft.ifftn(
            torch.fft.ifftshift(coefficients, dim=temporal_axes) if centered else coefficients,
            dim=temporal_axes,
            norm="ortho",
        )
    modulation = _modulation(
        blocks.shape[0], block_extents, chirp_rates_q16, blocks.real.dtype, blocks.device, 1
    )
    return (blocks * modulation[..., None]).real
