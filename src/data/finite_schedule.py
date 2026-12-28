"""Device-independent schedule operands and ordinal arithmetic."""
from __future__ import annotations

import math
from typing import NamedTuple
import torch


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
    remaining = (extents - 1).clamp_min(0)
    widths = torch.zeros_like(extents)
    for _ in range(stage_count):
        widths = widths + remaining.gt(0).to(torch.int64)
        remaining = torch.bitwise_right_shift(remaining, 1)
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


class ScheduleCursor:
    """Invert a compact ordinal at a time, without a table of coordinates.

    A prefix fixes an axis-aligned box. Each preceding child contributes
    one full slab of suffixes. Only the last occupied child can be shorter.
    """

    def __init__(self, schedule: ProductRefinementSchedule):
        self.extents = tuple(schedule.axis_extents.tolist())
        self.size = math.prod(self.extents)
        axes, _, divisors = _schedule_event_suffix_divisors(schedule, torch.device("cpu"))
        self.events = tuple(zip(axes.tolist(), divisors.tolist()))

    def coordinate(self, ordinal: int) -> tuple[int, ...]:
        counts = list(self.extents)
        total = self.size
        if not 0 <= ordinal < total:
            raise ValueError("ordinal outside the scheduled domain")
        lower = [0]*len(counts)
        for axis, width in self.events:
            other = total//counts[axis]
            digit, ordinal = divmod(ordinal, other*width)
            lower[axis] += digit*width
            counts[axis] = min(width, self.extents[axis]-lower[axis])
            total = other*counts[axis]
        return tuple(lower)

    def coordinates(self, ordinals: torch.Tensor) -> torch.Tensor:
        """Invert a vector of occupied ranks with the same counted suffixes."""
        remaining = ordinals.to(torch.int64)
        shape = remaining.new_tensor(self.extents)
        counts = shape.expand(remaining.numel(),-1).clone()
        lower = torch.zeros_like(counts)
        total = self.size
        for axis, width in self.events:
            other = total//counts[:,axis]
            stride = other*width
            lower[:,axis] += (remaining//stride)*width
            remaining = remaining % stride
            counts[:,axis] = (shape[axis]-lower[:,axis]).clamp_max(width)
            total = other*counts[:,axis]
        return lower
