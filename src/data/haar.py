"""Packed separable Haar analysis for spectral-tokenizer data sources."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .sampled_fields import PackedSampledFields
from .source_sampling import exclusive_prefix_offsets


INVERSE_SQRT2 = 2.0 ** -0.5


@triton.jit
def _haar_approximation_prefix_weight_sum_tl(
    depth,
    leaf_count,
    prefix_count,
    INVERSE_SQRT2_TL: tl.constexpr,
    MAXIMUM_LEVEL_COUNT: tl.constexpr,
):
    """Unary-tail approximation prefix sum shared by rectangle consumers."""

    remaining_depth = depth
    remaining_leaves = leaf_count
    remaining_prefix = prefix_count
    multiplier = tl.full(depth.shape, 1.0, tl.float32)
    accumulated = tl.zeros(depth.shape, tl.float32)
    for _ in range(MAXIMUM_LEVEL_COUNT):
        active = remaining_depth > 0
        half_extent = 1 << tl.maximum(remaining_depth - 1, 0)
        paired = remaining_leaves > half_extent
        right = active & paired & (remaining_prefix > half_extent)
        accumulated += tl.where(
            right,
            multiplier
            * INVERSE_SQRT2_TL
            * tl.sqrt(half_extent.to(tl.float32)),
            0.0,
        )
        remaining_prefix = tl.where(
            right, remaining_prefix - half_extent, remaining_prefix
        )
        remaining_leaves = tl.where(
            right, remaining_leaves - half_extent, remaining_leaves
        )
        remaining_leaves = tl.where(
            active & paired & ~right, half_extent, remaining_leaves
        )
        multiplier = tl.where(
            active & paired,
            multiplier * INVERSE_SQRT2_TL,
            multiplier,
        )
        remaining_depth = tl.where(
            active, remaining_depth - 1, remaining_depth
        )
    return accumulated + multiplier * remaining_prefix.to(tl.float32)


@triton.jit
def _haar_detail_prefix_weight_sum_tl(
    depth,
    leaf_count,
    prefix_count,
    INVERSE_SQRT2_TL: tl.constexpr,
    MAXIMUM_LEVEL_COUNT: tl.constexpr,
):
    half_extent = 1 << tl.maximum(depth - 1, 0)
    left_count = tl.minimum(prefix_count, half_extent)
    right_count = tl.maximum(prefix_count - half_extent, 0)
    right_leaf_count = tl.maximum(leaf_count - half_extent, 0)
    right_sum = _haar_approximation_prefix_weight_sum_tl(
        tl.maximum(depth - 1, 0),
        right_leaf_count,
        right_count,
        INVERSE_SQRT2_TL,
        MAXIMUM_LEVEL_COUNT,
    )
    return INVERSE_SQRT2_TL * (
        left_count.to(tl.float32) * tl.rsqrt(half_extent.to(tl.float32))
        - right_sum
    )


@triton.jit
def _haar_axis_interval_weight_sum_tl(
    basis_round,
    node_coordinate,
    detail,
    interval_start,
    interval_stop,
    axis_extent,
    level_count,
    INVERSE_SQRT2_TL: tl.constexpr,
    MAXIMUM_LEVEL_COUNT: tl.constexpr,
):
    """Exact odd-tail Haar interval weight for one address axis."""

    depth = tl.where(
        basis_round == 0,
        level_count,
        level_count - basis_round + 1,
    )
    depth = tl.maximum(depth, 0)
    span = 1 << depth
    node_start = node_coordinate * span
    leaf_count = tl.minimum(tl.maximum(axis_extent - node_start, 0), span)
    local_start = tl.minimum(
        tl.maximum(interval_start - node_start, 0), leaf_count
    )
    local_stop = tl.minimum(
        tl.maximum(interval_stop - node_start, 0), leaf_count
    )
    approximation_start = _haar_approximation_prefix_weight_sum_tl(
        depth,
        leaf_count,
        local_start,
        INVERSE_SQRT2_TL,
        MAXIMUM_LEVEL_COUNT,
    )
    approximation_stop = _haar_approximation_prefix_weight_sum_tl(
        depth,
        leaf_count,
        local_stop,
        INVERSE_SQRT2_TL,
        MAXIMUM_LEVEL_COUNT,
    )
    detail_start = _haar_detail_prefix_weight_sum_tl(
        depth,
        leaf_count,
        local_start,
        INVERSE_SQRT2_TL,
        MAXIMUM_LEVEL_COUNT,
    )
    detail_stop = _haar_detail_prefix_weight_sum_tl(
        depth,
        leaf_count,
        local_stop,
        INVERSE_SQRT2_TL,
        MAXIMUM_LEVEL_COUNT,
    )
    return tl.where(
        detail,
        detail_stop - detail_start,
        approximation_stop - approximation_start,
    )


@triton.jit
def haar_rectangle_interval_weight_tl(
    basis_round,
    row,
    column,
    orientation,
    row_start,
    row_stop,
    column_start,
    column_stop,
    raster_height,
    raster_width,
    level_count,
    INVERSE_SQRT2_TL: tl.constexpr,
    MAXIMUM_LEVEL_COUNT: tl.constexpr,
):
    """Exact separable Haar weight shared by all rectangle evaluations."""

    row_weight = _haar_axis_interval_weight_sum_tl(
        basis_round,
        row,
        (orientation & 2) != 0,
        row_start,
        row_stop,
        raster_height,
        level_count,
        INVERSE_SQRT2_TL,
        MAXIMUM_LEVEL_COUNT,
    )
    column_weight = _haar_axis_interval_weight_sum_tl(
        basis_round,
        column,
        (orientation & 1) != 0,
        column_start,
        column_stop,
        raster_width,
        level_count,
        INVERSE_SQRT2_TL,
        MAXIMUM_LEVEL_COUNT,
    )
    return row_weight * column_weight


@triton.jit
def _requested_haar_rectangle_weights_kernel(
    addresses,
    row_starts,
    row_stops,
    column_starts,
    column_stops,
    raster_heights,
    raster_widths,
    level_counts,
    output,
    count,
    INVERSE_SQRT2_TL: tl.constexpr,
    MAXIMUM_LEVEL_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = position < count
    address = addresses + position * 4
    weight = haar_rectangle_interval_weight_tl(
        tl.load(address, mask=live, other=0).to(tl.int64),
        tl.load(address + 1, mask=live, other=0).to(tl.int64),
        tl.load(address + 2, mask=live, other=0).to(tl.int64),
        tl.load(address + 3, mask=live, other=0).to(tl.int64),
        tl.load(row_starts + position, mask=live, other=0).to(tl.int64),
        tl.load(row_stops + position, mask=live, other=0).to(tl.int64),
        tl.load(column_starts + position, mask=live, other=0).to(tl.int64),
        tl.load(column_stops + position, mask=live, other=0).to(tl.int64),
        tl.load(raster_heights + position, mask=live, other=1).to(tl.int64),
        tl.load(raster_widths + position, mask=live, other=1).to(tl.int64),
        tl.load(level_counts + position, mask=live, other=0).to(tl.int64),
        INVERSE_SQRT2_TL,
        MAXIMUM_LEVEL_COUNT,
    )
    tl.store(output + position, weight, mask=live)


class HaarPopulationBandStatistics(NamedTuple):
    """Complete scalar count and squared mass by coarse-to-fine band."""

    sum_squares: torch.Tensor
    scalar_counts: torch.Tensor


class PackedHaarAnalysisSchedule(NamedTuple):
    """Source-neutral packed low/low layers for heterogeneous Haar depths."""

    level_counts: torch.Tensor
    layer_document_offsets: torch.Tensor
    layer_shapes: torch.Tensor
    layer_value_offsets: torch.Tensor
    layer_value_counts: tuple[int, ...]
    maximum_level_count: int
    arena_value_count: int


def packed_haar_analysis_schedule(
    source_shapes: torch.Tensor,
    level_counts: torch.Tensor,
    device: torch.device | str,
) -> PackedHaarAnalysisSchedule:
    """Compile exact packed approximation layers from CPU planning operands.

    A document occurs through its terminal approximation layer and nowhere
    afterward. Consequently the arena stores each necessary low/low value
    once and never repeats shorter-depth roots merely to match another
    document's depth. Physical arena capacity is derived entirely from the
    source-authored CPU geometry, never from a device scalar.
    """

    shapes = source_shapes.to(dtype=torch.int64, device="cpu")
    levels = level_counts.to(dtype=torch.int64, device="cpu")
    maximum_level_count = (
        0 if levels.shape[0] == 0 else int(levels.max())
    )
    layer_shapes = []
    layer_document_offsets = []
    layer_value_counts = []
    current_shapes = shapes
    for analysis_step in range(maximum_level_count + 1):
        live = levels.ge(analysis_step)
        counts = torch.where(
            live,
            current_shapes.prod(1),
            torch.zeros_like(levels),
        )
        offsets = torch.empty(
            counts.shape[0] + 1,
            dtype=torch.int64,
        )
        offsets[0] = 0
        torch.cumsum(counts, dim=0, out=offsets[1:])
        layer_shapes.append(current_shapes)
        layer_document_offsets.append(offsets)
        layer_value_counts.append(int(offsets[-1]))
        current_shapes = torch.div(
            current_shapes + 1,
            2,
            rounding_mode="floor",
        )

    arena_offsets = [0]
    arena_value_count = 0
    for count in layer_value_counts[1:]:
        arena_offsets.append(arena_value_count)
        arena_value_count += count
    target_device = torch.device(device)
    return PackedHaarAnalysisSchedule(
        level_counts=levels.to(device=target_device),
        layer_document_offsets=torch.stack(
            layer_document_offsets
        ).to(device=target_device),
        layer_shapes=torch.stack(layer_shapes).to(device=target_device),
        layer_value_offsets=torch.tensor(
            arena_offsets,
            dtype=torch.int64,
            device=target_device,
        ),
        layer_value_counts=tuple(layer_value_counts),
        maximum_level_count=maximum_level_count,
        arena_value_count=arena_value_count,
    )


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


@triton.jit
def _packed_haar_offset_owner_tl(
    positions,
    document_offsets,
    DOCUMENT_COUNT: tl.constexpr,
    DOCUMENT_SEARCH_STEPS: tl.constexpr,
):
    lower = tl.zeros(positions.shape, tl.int64)
    upper = tl.full(positions.shape, DOCUMENT_COUNT, tl.int64)
    for _ in range(DOCUMENT_SEARCH_STEPS):
        middle = (lower + upper) // 2
        safe_middle = tl.minimum(middle, DOCUMENT_COUNT - 1)
        ends = tl.load(document_offsets + safe_middle + 1)
        advances = positions >= ends
        lower = tl.where(advances, middle + 1, lower)
        upper = tl.where(advances, upper, middle)
    return tl.minimum(lower, DOCUMENT_COUNT - 1)


@triton.jit
def _packed_haar_low_low_kernel(
    native_values,
    pyramid_values,
    layer_document_offsets,
    layer_shapes,
    output_value_count,
    current_document_offset,
    next_document_offset,
    current_shape_offset,
    next_shape_offset,
    current_layer_value_offset,
    next_layer_value_offset,
    INVERSE_SQRT2_TL: tl.constexpr,
    INPUT_IS_NATIVE: tl.constexpr,
    DOCUMENT_COUNT: tl.constexpr,
    DOCUMENT_SEARCH_STEPS: tl.constexpr,
    SCALAR_CAPACITY: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_SCALARS: tl.constexpr,
):
    output_positions = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    scalar_positions = tl.arange(0, BLOCK_SCALARS)
    live_rows = output_positions < output_value_count
    live_scalars = scalar_positions < SCALAR_CAPACITY
    next_offsets = layer_document_offsets + next_document_offset
    documents = _packed_haar_offset_owner_tl(
        output_positions,
        next_offsets,
        DOCUMENT_COUNT,
        DOCUMENT_SEARCH_STEPS,
    )
    next_origins = tl.load(next_offsets + documents)
    local_positions = output_positions - next_origins
    next_shape_positions = next_shape_offset + 2 * documents
    next_widths = tl.load(layer_shapes + next_shape_positions + 1)
    output_rows = local_positions // next_widths
    output_columns = local_positions - output_rows * next_widths

    current_offsets = layer_document_offsets + current_document_offset
    current_origins = tl.load(current_offsets + documents)
    current_shape_positions = current_shape_offset + 2 * documents
    current_heights = tl.load(layer_shapes + current_shape_positions)
    current_widths = tl.load(layer_shapes + current_shape_positions + 1)
    row_bases = output_rows * 2
    column_bases = output_columns * 2
    row_paired = row_bases + 1 < current_heights
    column_paired = column_bases + 1 < current_widths
    accumulated = tl.zeros((BLOCK_ROWS, BLOCK_SCALARS), tl.float32)
    for row_child in range(2):
        source_rows = row_bases + row_child
        row_live = source_rows < current_heights
        row_weights = tl.where(row_paired, INVERSE_SQRT2_TL, 1.0)
        for column_child in range(2):
            source_columns = column_bases + column_child
            child_live = row_live & (source_columns < current_widths)
            column_weights = tl.where(
                column_paired,
                INVERSE_SQRT2_TL,
                1.0,
            )
            source_positions = (
                current_origins
                + source_rows * current_widths
                + source_columns
            )
            source_offsets = (
                source_positions[:, None] * SCALAR_CAPACITY
                + scalar_positions[None, :]
            )
            load_mask = (
                live_rows[:, None]
                & child_live[:, None]
                & live_scalars[None, :]
            )
            if INPUT_IS_NATIVE:
                child_values = tl.load(
                    native_values + source_offsets,
                    mask=load_mask,
                    other=0.0,
                )
            else:
                child_values = tl.load(
                    pyramid_values
                    + current_layer_value_offset * SCALAR_CAPACITY
                    + source_offsets,
                    mask=load_mask,
                    other=0.0,
                )
            accumulated += child_values * (
                row_weights * column_weights
            )[:, None]
    output_offsets = (
        (next_layer_value_offset + output_positions)[:, None]
        * SCALAR_CAPACITY
        + scalar_positions[None, :]
    )
    tl.store(
        pyramid_values + output_offsets,
        accumulated,
        mask=live_rows[:, None] & live_scalars[None, :],
    )


@triton.jit
def _selected_packed_haar_values_kernel(
    native_values,
    pyramid_values,
    addresses,
    document_ids,
    level_counts,
    layer_document_offsets,
    layer_shapes,
    layer_value_offsets,
    output,
    request_count,
    INVERSE_SQRT2_TL: tl.constexpr,
    DOCUMENT_COUNT: tl.constexpr,
    SCALAR_CAPACITY: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_SCALARS: tl.constexpr,
):
    request_positions = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    scalar_positions = tl.arange(0, BLOCK_SCALARS)
    live_rows = request_positions < request_count
    live_scalars = scalar_positions < SCALAR_CAPACITY
    documents = tl.load(document_ids + request_positions, mask=live_rows, other=0)
    address_offsets = request_positions * 4
    basis_rounds = tl.load(addresses + address_offsets, mask=live_rows, other=0)
    rows = tl.load(addresses + address_offsets + 1, mask=live_rows, other=0)
    columns = tl.load(addresses + address_offsets + 2, mask=live_rows, other=0)
    orientations = tl.load(addresses + address_offsets + 3, mask=live_rows, other=0)
    document_levels = tl.load(level_counts + documents, mask=live_rows, other=0)
    roots = basis_rounds == 0
    analysis_steps = tl.where(
        roots,
        document_levels,
        document_levels - basis_rounds,
    )
    document_offset_positions = (
        analysis_steps * (DOCUMENT_COUNT + 1) + documents
    )
    document_origins = tl.load(
        layer_document_offsets + document_offset_positions,
        mask=live_rows,
        other=0,
    )
    shape_positions = 2 * (
        analysis_steps * DOCUMENT_COUNT + documents
    )
    heights = tl.load(layer_shapes + shape_positions, mask=live_rows, other=1)
    widths = tl.load(layer_shapes + shape_positions + 1, mask=live_rows, other=1)
    layer_origins = tl.load(
        layer_value_offsets + analysis_steps,
        mask=live_rows,
        other=0,
    )
    accumulated = tl.zeros((BLOCK_ROWS, BLOCK_SCALARS), tl.float32)

    root_positions = document_origins + rows * widths + columns
    root_offsets = (
        root_positions[:, None] * SCALAR_CAPACITY
        + scalar_positions[None, :]
    )
    root_mask = live_rows[:, None] & roots[:, None] & live_scalars[None, :]
    native_roots = tl.load(
        native_values + root_offsets,
        mask=root_mask & (analysis_steps[:, None] == 0),
        other=0.0,
    )
    pyramid_roots = tl.load(
        pyramid_values
        + layer_origins[:, None] * SCALAR_CAPACITY
        + root_offsets,
        mask=root_mask & (analysis_steps[:, None] > 0),
        other=0.0,
    )
    accumulated += native_roots + pyramid_roots

    row_bases = rows * 2
    column_bases = columns * 2
    row_paired = row_bases + 1 < heights
    column_paired = column_bases + 1 < widths
    row_detail = (orientations & 2) != 0
    column_detail = (orientations & 1) != 0
    for row_child in range(2):
        source_rows = row_bases + row_child
        row_live = source_rows < heights
        row_signs = tl.full(row_detail.shape, 1.0, tl.float32)
        if row_child == 1:
            row_signs = tl.where(row_detail, -1.0, 1.0)
        row_weights = row_signs * tl.where(
            row_paired,
            INVERSE_SQRT2_TL,
            1.0,
        )
        for column_child in range(2):
            source_columns = column_bases + column_child
            child_live = row_live & (source_columns < widths)
            column_signs = tl.full(column_detail.shape, 1.0, tl.float32)
            if column_child == 1:
                column_signs = tl.where(column_detail, -1.0, 1.0)
            column_weights = column_signs * tl.where(
                column_paired,
                INVERSE_SQRT2_TL,
                1.0,
            )
            source_positions = (
                document_origins
                + source_rows * widths
                + source_columns
            )
            source_offsets = (
                source_positions[:, None] * SCALAR_CAPACITY
                + scalar_positions[None, :]
            )
            detail_mask = (
                live_rows[:, None]
                & ~roots[:, None]
                & child_live[:, None]
                & live_scalars[None, :]
            )
            native_children = tl.load(
                native_values + source_offsets,
                mask=detail_mask & (analysis_steps[:, None] == 0),
                other=0.0,
            )
            pyramid_children = tl.load(
                pyramid_values
                + layer_origins[:, None] * SCALAR_CAPACITY
                + source_offsets,
                mask=detail_mask & (analysis_steps[:, None] > 0),
                other=0.0,
            )
            accumulated += (native_children + pyramid_children) * (
                row_weights * column_weights
            )[:, None]
    output_offsets = (
        request_positions[:, None] * SCALAR_CAPACITY
        + scalar_positions[None, :]
    )
    tl.store(
        output + output_offsets,
        accumulated,
        mask=live_rows[:, None] & live_scalars[None, :],
    )


def _packed_haar_approximation_pyramid(
    values: torch.Tensor,
    schedule: PackedHaarAnalysisSchedule,
) -> torch.Tensor:
    """Materialize every necessary low/low layer into one bounded arena."""

    scalar_capacity = values.shape[1]
    block_rows = 64
    block_scalars = triton.next_power_of_2(scalar_capacity)
    document_count = schedule.level_counts.shape[0]
    document_search_steps = max(1, document_count.bit_length())
    pyramid_values = values.new_empty(
        (max(1, schedule.arena_value_count), scalar_capacity)
    )
    document_stride = document_count + 1
    for analysis_step in range(schedule.maximum_level_count):
        output_value_count = schedule.layer_value_counts[analysis_step + 1]
        _packed_haar_low_low_kernel[
            (triton.cdiv(output_value_count, block_rows),)
        ](
            values,
            pyramid_values,
            schedule.layer_document_offsets,
            schedule.layer_shapes,
            output_value_count,
            analysis_step * document_stride,
            (analysis_step + 1) * document_stride,
            analysis_step * document_count * 2,
            (analysis_step + 1) * document_count * 2,
            0 if analysis_step == 0 else sum(
                schedule.layer_value_counts[1:analysis_step]
            ),
            sum(schedule.layer_value_counts[1:analysis_step + 1]),
            INVERSE_SQRT2_TL=INVERSE_SQRT2,
            INPUT_IS_NATIVE=analysis_step == 0,
            DOCUMENT_COUNT=document_count,
            DOCUMENT_SEARCH_STEPS=document_search_steps,
            SCALAR_CAPACITY=scalar_capacity,
            BLOCK_ROWS=block_rows,
            BLOCK_SCALARS=block_scalars,
            num_warps=4,
        )
    return pyramid_values


def analyze_requested_haar_sampled_fields(
    sampled_fields: PackedSampledFields,
    addresses: torch.Tensor,
    document_ids: torch.Tensor,
    schedule: PackedHaarAnalysisSchedule,
) -> torch.Tensor:
    """Analyze a selected row relation over one ragged sampled-field pack.

    Native sampled fields necessarily contribute to their approximation roots.
    This reduction constructs only their packed low/low pyramids and the
    requested detail butterflies. It never pads, shape-buckets, splits the
    carrier into singleton transforms, or materializes rejected detail rows.
    """

    device = sampled_fields.values.device
    request_documents = document_ids.to(
        dtype=torch.int64,
        device=device,
    ).contiguous()
    requested = addresses.to(
        dtype=torch.int64,
        device=device,
    ).contiguous()
    match requested.shape[0]:
        case 0:
            return sampled_fields.values.new_zeros(
                (0, sampled_fields.values.shape[1])
            )
    values = sampled_fields.values.contiguous()
    pyramid_values = _packed_haar_approximation_pyramid(
        values,
        schedule,
    )
    output = values.new_empty((requested.shape[0], values.shape[1]))
    block_rows = 64
    block_scalars = triton.next_power_of_2(values.shape[1])
    _selected_packed_haar_values_kernel[
        (triton.cdiv(requested.shape[0], block_rows),)
    ](
        values,
        pyramid_values,
        requested,
        request_documents,
        schedule.level_counts,
        schedule.layer_document_offsets,
        schedule.layer_shapes,
        schedule.layer_value_offsets,
        output,
        requested.shape[0],
        INVERSE_SQRT2_TL=INVERSE_SQRT2,
        DOCUMENT_COUNT=schedule.level_counts.shape[0],
        SCALAR_CAPACITY=values.shape[1],
        BLOCK_ROWS=block_rows,
        BLOCK_SCALARS=block_scalars,
        num_warps=4,
    )
    return output


@triton.jit
def _accumulate_packed_haar_coefficients_kernel(
    native_values,
    coefficient_values,
    values,
    addresses,
    document_ids,
    valid_counts,
    level_counts,
    layer_document_offsets,
    layer_shapes,
    layer_value_offsets,
    row_count,
    DOCUMENT_COUNT: tl.constexpr,
    SCALAR_CAPACITY: tl.constexpr,
    VALUE_CAPACITY: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_SCALARS: tl.constexpr,
):
    """Scatter one decoded row span into the shared inverse-pyramid arena."""

    row_positions = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    scalar_positions = tl.arange(0, BLOCK_SCALARS)
    live_rows = row_positions < row_count
    documents = tl.load(document_ids + row_positions, mask=live_rows, other=0)
    address_offsets = row_positions * 4
    basis_rounds = tl.load(addresses + address_offsets, mask=live_rows, other=0)
    rows = tl.load(addresses + address_offsets + 1, mask=live_rows, other=0)
    columns = tl.load(addresses + address_offsets + 2, mask=live_rows, other=0)
    orientations = tl.load(
        addresses + address_offsets + 3,
        mask=live_rows,
        other=0,
    )
    document_levels = tl.load(level_counts + documents, mask=live_rows, other=0)
    layer_steps = tl.where(
        basis_rounds == 0,
        document_levels,
        document_levels - basis_rounds + 1,
    )
    document_origins = tl.load(
        layer_document_offsets
        + layer_steps * (DOCUMENT_COUNT + 1)
        + documents,
        mask=live_rows,
        other=0,
    )
    widths = tl.load(
        layer_shapes
        + 2 * (layer_steps * DOCUMENT_COUNT + documents)
        + 1,
        mask=live_rows,
        other=1,
    )
    layer_positions = document_origins + rows * widths + columns
    live_scalars = scalar_positions[None, :] < tl.load(
        valid_counts + row_positions,
        mask=live_rows,
        other=0,
    )[:, None]
    source_offsets = (
        row_positions[:, None] * VALUE_CAPACITY
        + scalar_positions[None, :]
    )
    source = tl.load(
        values + source_offsets,
        mask=live_rows[:, None] & live_scalars,
        other=0.0,
    ).to(tl.float32)
    native = layer_steps == 0
    tl.atomic_add(
        native_values
        + layer_positions[:, None] * SCALAR_CAPACITY
        + scalar_positions[None, :],
        source,
        mask=live_rows[:, None] & native[:, None] & live_scalars,
    )
    arena_origins = tl.load(
        layer_value_offsets + layer_steps,
        mask=live_rows & ~native,
        other=0,
    )
    arena_rows = (
        (arena_origins + layer_positions) * 4 + orientations
    )
    tl.atomic_add(
        coefficient_values
        + arena_rows[:, None] * SCALAR_CAPACITY
        + scalar_positions[None, :],
        source,
        mask=live_rows[:, None] & ~native[:, None] & live_scalars,
    )


def accumulate_packed_haar_coefficients_(
    sampled_fields: PackedSampledFields,
    coefficient_values: torch.Tensor,
    values: torch.Tensor,
    addresses: torch.Tensor,
    document_ids: torch.Tensor,
    valid_counts: torch.Tensor,
    schedule: PackedHaarAnalysisSchedule,
) -> None:
    """Accumulate decoded sparse rows without expanding their raster support."""

    match values.shape[0]:
        case 0:
            return
    scalar_capacity = sampled_fields.values.shape[1]
    block_rows = 64
    block_scalars = triton.next_power_of_2(scalar_capacity)
    _accumulate_packed_haar_coefficients_kernel[
        (triton.cdiv(values.shape[0], block_rows),)
    ](
        sampled_fields.values,
        coefficient_values,
        values.contiguous(),
        addresses.to(dtype=torch.int64, device=values.device).contiguous(),
        document_ids.to(dtype=torch.int64, device=values.device).contiguous(),
        valid_counts.to(dtype=torch.int64, device=values.device).contiguous(),
        schedule.level_counts,
        schedule.layer_document_offsets,
        schedule.layer_shapes,
        schedule.layer_value_offsets,
        values.shape[0],
        DOCUMENT_COUNT=schedule.level_counts.shape[0],
        SCALAR_CAPACITY=scalar_capacity,
        VALUE_CAPACITY=values.shape[1],
        BLOCK_ROWS=block_rows,
        BLOCK_SCALARS=block_scalars,
        num_warps=4,
    )


@triton.jit
def _unfold_packed_haar_layer_kernel(
    native_values,
    coefficient_values,
    level_counts,
    layer_document_offsets,
    layer_shapes,
    layer_value_offsets,
    output_value_count,
    output_layer_step,
    INVERSE_SQRT2_TL: tl.constexpr,
    OUTPUT_IS_NATIVE: tl.constexpr,
    DOCUMENT_COUNT: tl.constexpr,
    DOCUMENT_SEARCH_STEPS: tl.constexpr,
    SCALAR_CAPACITY: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_SCALARS: tl.constexpr,
):
    """Unfold one heterogeneous packed layer from coarse to fine."""

    output_positions = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    scalar_positions = tl.arange(0, BLOCK_SCALARS)
    live_rows = output_positions < output_value_count
    live_scalars = scalar_positions < SCALAR_CAPACITY
    output_offsets = layer_document_offsets + output_layer_step * (
        DOCUMENT_COUNT + 1
    )
    documents = _packed_haar_offset_owner_tl(
        output_positions,
        output_offsets,
        DOCUMENT_COUNT,
        DOCUMENT_SEARCH_STEPS,
    )
    levels = tl.load(level_counts + documents, mask=live_rows, other=0)
    refined = levels > output_layer_step
    output_origins = tl.load(output_offsets + documents, mask=live_rows, other=0)
    local_positions = output_positions - output_origins
    output_shape_positions = 2 * (
        output_layer_step * DOCUMENT_COUNT + documents
    )
    output_heights = tl.load(
        layer_shapes + output_shape_positions,
        mask=live_rows,
        other=1,
    )
    output_widths = tl.load(
        layer_shapes + output_shape_positions + 1,
        mask=live_rows,
        other=1,
    )
    output_rows = local_positions // output_widths
    output_columns = local_positions - output_rows * output_widths
    parent_rows = output_rows // 2
    parent_columns = output_columns // 2
    parent_step = output_layer_step + 1
    parent_offsets = layer_document_offsets + parent_step * (DOCUMENT_COUNT + 1)
    parent_origins = tl.load(parent_offsets + documents, mask=live_rows, other=0)
    parent_shape_positions = 2 * (parent_step * DOCUMENT_COUNT + documents)
    parent_widths = tl.load(
        layer_shapes + parent_shape_positions + 1,
        mask=live_rows,
        other=1,
    )
    parent_positions = parent_origins + parent_rows * parent_widths + parent_columns
    parent_arena_origins = tl.load(
        layer_value_offsets + parent_step,
        mask=live_rows & refined,
        other=0,
    )
    parent_arena_rows = (parent_arena_origins + parent_positions) * 4
    coefficient_offsets = (
        parent_arena_rows[:, None] * SCALAR_CAPACITY
        + scalar_positions[None, :]
    )
    coefficient_mask = (
        live_rows[:, None] & refined[:, None] & live_scalars[None, :]
    )
    approximation = tl.load(
        coefficient_values + coefficient_offsets,
        mask=coefficient_mask,
        other=0.0,
    )
    horizontal = tl.load(
        coefficient_values + coefficient_offsets + SCALAR_CAPACITY,
        mask=coefficient_mask,
        other=0.0,
    )
    vertical = tl.load(
        coefficient_values + coefficient_offsets + 2 * SCALAR_CAPACITY,
        mask=coefficient_mask,
        other=0.0,
    )
    diagonal = tl.load(
        coefficient_values + coefficient_offsets + 3 * SCALAR_CAPACITY,
        mask=coefficient_mask,
        other=0.0,
    )
    row_paired = parent_rows * 2 + 1 < output_heights
    column_paired = parent_columns * 2 + 1 < output_widths
    row_low = tl.where(row_paired, INVERSE_SQRT2_TL, 1.0)
    column_low = tl.where(column_paired, INVERSE_SQRT2_TL, 1.0)
    row_detail = row_low * tl.where((output_rows & 1) != 0, -1.0, 1.0)
    column_detail = column_low * tl.where(
        (output_columns & 1) != 0,
        -1.0,
        1.0,
    )
    unfolded = (
        approximation * (row_low * column_low)[:, None]
        + horizontal * (row_low * column_detail)[:, None]
        + vertical * (row_detail * column_low)[:, None]
        + diagonal * (row_detail * column_detail)[:, None]
    )
    store_mask = coefficient_mask
    if OUTPUT_IS_NATIVE:
        tl.store(
            native_values
            + output_positions[:, None] * SCALAR_CAPACITY
            + scalar_positions[None, :],
            unfolded,
            mask=store_mask,
        )
    else:
        output_arena_origin = tl.load(
            layer_value_offsets + output_layer_step
        )
        output_arena_rows = (output_arena_origin + output_positions) * 4
        tl.store(
            coefficient_values
            + output_arena_rows[:, None] * SCALAR_CAPACITY
            + scalar_positions[None, :],
            unfolded,
            mask=store_mask,
        )


def synthesize_packed_haar_coefficients_(
    sampled_fields: PackedSampledFields,
    coefficient_values: torch.Tensor,
    schedule: PackedHaarAnalysisSchedule,
) -> None:
    """Synthesize every document through one packed coarse-to-fine pyramid."""

    scalar_capacity = sampled_fields.values.shape[1]
    block_rows = 64
    block_scalars = triton.next_power_of_2(scalar_capacity)
    document_count = schedule.level_counts.shape[0]
    document_search_steps = max(1, document_count.bit_length())
    for output_layer_step in range(schedule.maximum_level_count - 1, -1, -1):
        output_value_count = schedule.layer_value_counts[output_layer_step]
        _unfold_packed_haar_layer_kernel[
            (triton.cdiv(output_value_count, block_rows),)
        ](
            sampled_fields.values,
            coefficient_values,
            schedule.level_counts,
            schedule.layer_document_offsets,
            schedule.layer_shapes,
            schedule.layer_value_offsets,
            output_value_count,
            output_layer_step,
            INVERSE_SQRT2_TL=INVERSE_SQRT2,
            OUTPUT_IS_NATIVE=output_layer_step == 0,
            DOCUMENT_COUNT=document_count,
            DOCUMENT_SEARCH_STEPS=document_search_steps,
            SCALAR_CAPACITY=scalar_capacity,
            BLOCK_ROWS=block_rows,
            BLOCK_SCALARS=block_scalars,
            num_warps=4,
        )


def haar_population_band_statistics(
    sampled_fields: PackedSampledFields,
    schedule: PackedHaarAnalysisSchedule,
) -> HaarPopulationBandStatistics:
    """Measure every complete Haar band by unitary packed energy telescoping."""

    values = sampled_fields.values.contiguous()
    geometry = sampled_fields.geometry
    levels = schedule.level_counts
    maximum_level_count = schedule.maximum_level_count
    sum_squares = torch.zeros(
        maximum_level_count + 1,
        dtype=torch.float64,
        device=values.device,
    )
    scalar_counts = torch.zeros(
        maximum_level_count + 1,
        dtype=torch.int64,
        device=values.device,
    )
    runtime_scalar_counts = geometry.runtime_scalar_counts.to(
        dtype=torch.int64,
        device=values.device,
    )
    document_count = levels.shape[0]
    document_positions = torch.arange(
        document_count,
        dtype=torch.int64,
        device=values.device,
    )
    pyramid_values = _packed_haar_approximation_pyramid(
        values,
        schedule,
    )

    native_offsets = schedule.layer_document_offsets[0]
    native_documents = torch.repeat_interleave(
        document_positions,
        native_offsets.diff(),
        output_size=schedule.layer_value_counts[0],
    )
    native_energy = sum_squares.new_zeros(document_count).index_add(
        0,
        native_documents,
        values.to(torch.float64).square().sum(1),
    )
    native_counts = native_offsets.diff() * runtime_scalar_counts
    native_roots = levels.eq(0)
    sum_squares[0] = native_energy[native_roots].sum()
    scalar_counts[0] = native_counts[native_roots].sum()

    for analysis_step in range(maximum_level_count):
        active = levels.gt(analysis_step)
        before_offsets = schedule.layer_document_offsets[analysis_step]
        before_value_count = schedule.layer_value_counts[analysis_step]
        if analysis_step == 0:
            before_values = values
            before_energy = native_energy
            before_counts = native_counts
        else:
            before_value_origin = sum(
                schedule.layer_value_counts[1:analysis_step]
            )
            before_values = pyramid_values.narrow(
                0,
                before_value_origin,
                before_value_count,
            )
            before_documents = torch.repeat_interleave(
                document_positions,
                before_offsets.diff(),
                output_size=before_value_count,
            )
            before_energy = sum_squares.new_zeros(document_count).index_add(
                0,
                before_documents,
                before_values.to(torch.float64).square().sum(1),
            )
            before_counts = before_offsets.diff() * runtime_scalar_counts

        after_offsets = schedule.layer_document_offsets[analysis_step + 1]
        after_value_count = schedule.layer_value_counts[analysis_step + 1]
        after_value_origin = sum(
            schedule.layer_value_counts[1:analysis_step + 1]
        )
        after_values = pyramid_values.narrow(
            0,
            after_value_origin,
            after_value_count,
        )
        after_documents = torch.repeat_interleave(
            document_positions,
            after_offsets.diff(),
            output_size=after_value_count,
        )
        after_energy = sum_squares.new_zeros(document_count).index_add(
            0,
            after_documents,
            after_values.to(torch.float64).square().sum(1),
        )
        after_counts = after_offsets.diff() * runtime_scalar_counts
        bands = levels[active] - analysis_step
        sum_squares.index_add_(
            0,
            bands,
            (before_energy - after_energy)[active],
        )
        scalar_counts.index_add_(
            0,
            bands,
            (before_counts - after_counts)[active],
        )
        terminal = levels.eq(analysis_step + 1)
        sum_squares[0] += after_energy[terminal].sum()
        scalar_counts[0] += after_counts[terminal].sum()
    return HaarPopulationBandStatistics(sum_squares, scalar_counts)


def requested_haar_rectangle_weights(
    addresses: torch.Tensor,
    row_starts: torch.Tensor,
    row_stops: torch.Tensor,
    column_starts: torch.Tensor,
    column_stops: torch.Tensor,
    *,
    raster_height: int | torch.Tensor,
    raster_width: int | torch.Tensor,
    levels: int | torch.Tensor,
    maximum_level_count: int,
) -> torch.Tensor:
    """Sum exact Haar weights over aligned half-open raster rectangles.

    The reduction follows unary odd-tail carries algebraically and never
    expands rectangle area. Each input row is one explicit address/rectangle
    incidence; rectangles outside that address's support contribute zero.
    """

    count = addresses.shape[0]
    output = torch.empty(count, dtype=torch.float32, device=addresses.device)
    if count == 0:
        return output
    address_values = addresses.to(torch.int64).contiguous()
    row_start_values = row_starts.to(torch.int64).contiguous()
    row_stop_values = row_stops.to(torch.int64).contiguous()
    column_start_values = column_starts.to(torch.int64).contiguous()
    column_stop_values = column_stops.to(torch.int64).contiguous()
    basis_rounds = address_values[:, 0]
    heights = torch.as_tensor(
        raster_height, dtype=torch.int64, device=addresses.device
    ).expand_as(basis_rounds).contiguous()
    widths = torch.as_tensor(
        raster_width, dtype=torch.int64, device=addresses.device
    ).expand_as(basis_rounds).contiguous()
    level_values = torch.as_tensor(
        levels, dtype=torch.int64, device=addresses.device
    ).expand_as(basis_rounds).contiguous()
    block = 256
    _requested_haar_rectangle_weights_kernel[(triton.cdiv(count, block),)](
        address_values,
        row_start_values,
        row_stop_values,
        column_start_values,
        column_stop_values,
        heights,
        widths,
        level_values,
        output,
        count,
        INVERSE_SQRT2_TL=INVERSE_SQRT2,
        MAXIMUM_LEVEL_COUNT=maximum_level_count,
        BLOCK=block,
        num_warps=8,
    )
    return output


__all__ = [
    "INVERSE_SQRT2",
    "accumulate_packed_haar_coefficients_",
    "analyze_requested_haar_sampled_fields",
    "haar_population_band_statistics",
    "HaarPopulationBandStatistics",
    "packed_haar_analysis_schedule",
    "PackedHaarAnalysisSchedule",
    "butterfly_fold",
    "butterfly_unfold",
    "requested_haar_rectangle_weights",
    "synthesize_packed_haar_coefficients_",
]
