"""Packed projection of continuous fields into CDF 9/7 coefficients.

Every sampled field and lifting intermediate is a flat concatenation of
independent variable-size planes.  Shapes are host metadata; no document axis
is padded and no sampled field is materialized with height and width tensor
axes.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

import wavelets


@dataclass(frozen=True)
class PackedPlane:
    """Document-major flat values and their unrelated two-dimensional shapes."""

    values: torch.Tensor
    shapes: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class PackedSubbands:
    """A packed ragged multiresolution coefficient hierarchy."""

    levels: int
    shapes: tuple[tuple[int, int], ...]
    approx: PackedPlane
    details: tuple[
        tuple[PackedPlane, PackedPlane, PackedPlane],
        ...,
    ]


@dataclass(frozen=True)
class _PackedLiftingPlan:
    """Flat input and neighbor indices for one heterogeneous 1-D lift."""

    low: torch.Tensor
    high: torch.Tensor


def _to_device(values: torch.Tensor, device: torch.device) -> torch.Tensor:
    return values.to(
        device=device,
        non_blocking=device.type == "cuda",
    )


def _lifting_plan(
    lengths: tuple[int, ...],
    device: torch.device,
) -> _PackedLiftingPlan:
    sequence_lengths = torch.tensor(lengths, dtype=torch.int64)
    low_lengths = torch.div(
        sequence_lengths + 1,
        2,
        rounding_mode="floor",
    )
    high_lengths = torch.div(
        sequence_lengths,
        2,
        rounding_mode="floor",
    )
    input_offsets = torch.cat(
        (
            sequence_lengths.new_zeros(1),
            sequence_lengths.cumsum(0),
        )
    )
    low_offsets = torch.cat(
        (
            low_lengths.new_zeros(1),
            low_lengths.cumsum(0),
        )
    )
    high_offsets = torch.cat(
        (
            high_lengths.new_zeros(1),
            high_lengths.cumsum(0),
        )
    )
    sequence_numbers = torch.arange(len(lengths), dtype=torch.int64)
    low_ids = torch.repeat_interleave(
        sequence_numbers,
        low_lengths,
        output_size=int(low_offsets[-1]),
    )
    high_ids = torch.repeat_interleave(
        sequence_numbers,
        high_lengths,
        output_size=int(high_offsets[-1]),
    )
    low_positions = (
        torch.arange(int(low_offsets[-1]), dtype=torch.int64)
        - low_offsets[:-1].index_select(0, low_ids)
    )
    high_positions = (
        torch.arange(int(high_offsets[-1]), dtype=torch.int64)
        - high_offsets[:-1].index_select(0, high_ids)
    )
    low = torch.stack(
        (
            input_offsets[:-1].index_select(0, low_ids)
            + 2 * low_positions,
            high_offsets[:-1].index_select(0, low_ids)
            + (low_positions - 1).clamp_min(0),
            high_offsets[:-1].index_select(0, low_ids)
            + torch.minimum(
                low_positions,
                high_lengths.index_select(0, low_ids) - 1,
            ),
        )
    )
    high = torch.stack(
        (
            input_offsets[:-1].index_select(0, high_ids)
            + 2 * high_positions
            + 1,
            low_offsets[:-1].index_select(0, high_ids)
            + high_positions,
            low_offsets[:-1].index_select(0, high_ids)
            + torch.minimum(
                high_positions + 1,
                low_lengths.index_select(0, high_ids) - 1,
            ),
        )
    )
    return _PackedLiftingPlan(
        low=_to_device(low, device),
        high=_to_device(high, device),
    )


def _dwt1_packed(
    values: torch.Tensor,
    lengths: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    plan = _lifting_plan(lengths, values.device)
    low = values.index_select(0, plan.low[0])
    high = values.index_select(0, plan.high[0])
    high = high + wavelets.CDF97_ALPHA * (
        low.index_select(0, plan.high[1])
        + low.index_select(0, plan.high[2])
    )
    low = low + wavelets.CDF97_BETA * (
        high.index_select(0, plan.low[1])
        + high.index_select(0, plan.low[2])
    )
    high = high + wavelets.CDF97_GAMMA * (
        low.index_select(0, plan.high[1])
        + low.index_select(0, plan.high[2])
    )
    low = low + wavelets.CDF97_DELTA * (
        high.index_select(0, plan.low[1])
        + high.index_select(0, plan.low[2])
    )
    gain_low = 2.0 ** 0.5 / wavelets.CDF97_K
    gain_high = wavelets.CDF97_K / 2.0 ** 0.5
    return low * gain_low, high * gain_high


def _transpose_packed(
    values: torch.Tensor,
    shapes: tuple[tuple[int, int], ...],
) -> torch.Tensor:
    heights = torch.tensor(
        tuple(height for height, _ in shapes),
        dtype=torch.int64,
    )
    widths = torch.tensor(
        tuple(width for _, width in shapes),
        dtype=torch.int64,
    )
    counts = heights * widths
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    document_ids = torch.repeat_interleave(
        torch.arange(len(shapes), dtype=torch.int64),
        counts,
        output_size=int(offsets[-1]),
    )
    local = (
        torch.arange(int(offsets[-1]), dtype=torch.int64)
        - offsets[:-1].index_select(0, document_ids)
    )
    selected_heights = heights.index_select(0, document_ids)
    selected_widths = widths.index_select(0, document_ids)
    rows = local.remainder(selected_heights)
    columns = torch.div(
        local,
        selected_heights,
        rounding_mode="floor",
    )
    indices = (
        offsets[:-1].index_select(0, document_ids)
        + rows * selected_widths
        + columns
    )
    return values.index_select(
        0,
        _to_device(indices, values.device),
    )


def _dwt2_packed(
    plane: PackedPlane,
) -> tuple[PackedPlane, PackedPlane, PackedPlane, PackedPlane]:
    horizontal_lengths = tuple(
        width
        for height, width in plane.shapes
        for _ in range(height)
    )
    horizontal_low, horizontal_high = _dwt1_packed(
        plane.values,
        horizontal_lengths,
    )
    low_widths = tuple((width + 1) // 2 for _, width in plane.shapes)
    high_widths = tuple(width // 2 for _, width in plane.shapes)
    low_transposed_shapes = tuple(
        (height, low_width)
        for (height, _), low_width in zip(plane.shapes, low_widths)
    )
    high_transposed_shapes = tuple(
        (height, high_width)
        for (height, _), high_width in zip(plane.shapes, high_widths)
    )
    horizontal_low = _transpose_packed(
        horizontal_low,
        low_transposed_shapes,
    )
    horizontal_high = _transpose_packed(
        horizontal_high,
        high_transposed_shapes,
    )
    low_vertical_lengths = tuple(
        height
        for (height, _), low_width in zip(plane.shapes, low_widths)
        for _ in range(low_width)
    )
    high_vertical_lengths = tuple(
        height
        for (height, _), high_width in zip(plane.shapes, high_widths)
        for _ in range(high_width)
    )
    ll, hl = _dwt1_packed(
        horizontal_low,
        low_vertical_lengths,
    )
    lh, hh = _dwt1_packed(
        horizontal_high,
        high_vertical_lengths,
    )
    low_heights = tuple((height + 1) // 2 for height, _ in plane.shapes)
    high_heights = tuple(height // 2 for height, _ in plane.shapes)
    ll_column_shapes = tuple(
        (low_width, low_height)
        for low_height, low_width in zip(low_heights, low_widths)
    )
    lh_column_shapes = tuple(
        (high_width, low_height)
        for low_height, high_width in zip(low_heights, high_widths)
    )
    hl_column_shapes = tuple(
        (low_width, high_height)
        for high_height, low_width in zip(high_heights, low_widths)
    )
    hh_column_shapes = tuple(
        (high_width, high_height)
        for high_height, high_width in zip(high_heights, high_widths)
    )
    ll_shapes = tuple(zip(low_heights, low_widths))
    lh_shapes = tuple(zip(low_heights, high_widths))
    hl_shapes = tuple(zip(high_heights, low_widths))
    hh_shapes = tuple(zip(high_heights, high_widths))
    return (
        PackedPlane(_transpose_packed(ll, ll_column_shapes), ll_shapes),
        PackedPlane(_transpose_packed(lh, lh_column_shapes), lh_shapes),
        PackedPlane(_transpose_packed(hl, hl_column_shapes), hl_shapes),
        PackedPlane(_transpose_packed(hh, hh_column_shapes), hh_shapes),
    )


def _packed_coordinates(
    shapes: tuple[tuple[int, int], ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    counts = tuple(height * width for height, width in shapes)
    counts_tensor = torch.tensor(counts, dtype=torch.int64)
    offsets_host = torch.cat(
        (counts_tensor.new_zeros(1), counts_tensor.cumsum(0))
    )
    document_ids = _to_device(
        torch.repeat_interleave(
            torch.arange(len(shapes), dtype=torch.int64),
            counts_tensor,
            output_size=sum(counts),
        ),
        device,
    )
    offsets = _to_device(offsets_host, device)
    heights = _to_device(
        torch.tensor(tuple(height for height, _ in shapes), dtype=dtype),
        device,
    )
    widths = _to_device(
        torch.tensor(tuple(width for _, width in shapes), dtype=dtype),
        device,
    )
    local = (
        torch.arange(sum(counts), device=device, dtype=torch.int64)
        - offsets[:-1].index_select(0, document_ids)
    )
    selected_widths = widths.index_select(0, document_ids)
    selected_heights = heights.index_select(0, document_ids)
    columns = local.remainder(selected_widths.to(torch.int64)).to(dtype)
    rows = torch.div(
        local,
        selected_widths.to(torch.int64),
        rounding_mode="floor",
    ).to(dtype)
    xy = torch.stack(
        (
            -1.0 + 2.0 * columns / (selected_widths - 1.0),
            -1.0 + 2.0 * rows / (selected_heights - 1.0),
        ),
        dim=-1,
    )
    aspect_scale = torch.stack(
        (
            (selected_widths / selected_heights).sqrt(),
            (selected_heights / selected_widths).sqrt(),
        ),
        dim=-1,
    )
    return xy * aspect_scale, document_ids


def analyze_packed_scanlines(
    sample_points: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    shapes: tuple[tuple[int, int], ...],
    levels: int,
    device: torch.device,
    maximum_points_per_call: int,
    dtype: torch.dtype = torch.float32,
) -> PackedSubbands:
    """Project unrelated fields with batch-wide flat sampling and lifting."""

    xy, document_ids = _packed_coordinates(
        shapes,
        device=device,
        dtype=dtype,
    )
    sampled_spans = []
    for start in range(0, xy.shape[0], maximum_points_per_call):
        stop = min(xy.shape[0], start + maximum_points_per_call)
        sampled_spans.append(
            sample_points(
                xy[start:stop],
                document_ids[start:stop],
            )
        )
    current = PackedPlane(torch.cat(tuple(sampled_spans)), shapes)
    details = []
    for _ in range(levels):
        current, lh, hl, hh = _dwt2_packed(current)
        details.append((lh, hl, hh))
    details.reverse()
    return PackedSubbands(
        levels=levels,
        shapes=shapes,
        approx=current,
        details=tuple(details),
    )
