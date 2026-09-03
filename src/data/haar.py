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


def requested_haar_raster_support(
    addresses: torch.Tensor,
    *,
    raster_height: int,
    raster_width: int,
    levels: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compile unique requested Haar rows into one raster-support relation.

    ``addresses`` uses the source-authored
    ``(basis_round, row, column, orientation)`` relation. The returned tensors
    are, respectively, flattened raster positions, unique-row owner IDs,
    orthonormal basis weights, unique-row offsets, and the inverse mapping from
    supplied request rows to unique request rows. All relation construction
    remains on the address device. Duplicate requests therefore share both
    source reads and coefficient reduction while retaining their input order.
    """

    requested = addresses.to(torch.int64)
    unique_addresses, requested_row_inverse = torch.unique(
        requested,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    basis_rounds = unique_addresses[:, 0]
    analysis_depths = torch.where(
        basis_rounds.eq(0),
        torch.full_like(basis_rounds, levels),
        levels - basis_rounds + 1,
    )
    support_extents = torch.bitwise_left_shift(
        torch.ones_like(analysis_depths),
        analysis_depths,
    )
    row_starts = unique_addresses[:, 1] * support_extents
    column_starts = unique_addresses[:, 2] * support_extents
    row_counts = torch.minimum(
        support_extents,
        raster_height - row_starts,
    )
    column_counts = torch.minimum(
        support_extents,
        raster_width - column_starts,
    )
    support_counts = row_counts * column_counts
    support_offsets = torch.cat(
        (
            support_counts.new_zeros(1),
            support_counts.cumsum(0),
        )
    )
    support_row_ids = torch.repeat_interleave(
        torch.arange(
            unique_addresses.shape[0],
            dtype=torch.int64,
            device=unique_addresses.device,
        ),
        support_counts,
    )
    support_ordinals = (
        torch.arange(
            support_offsets[-1],
            dtype=torch.int64,
            device=unique_addresses.device,
        )
        - support_offsets.index_select(0, support_row_ids)
    )
    row_extents = support_extents.index_select(0, support_row_ids)
    live_column_counts = column_counts.index_select(0, support_row_ids)
    local_rows = torch.div(
        support_ordinals,
        live_column_counts,
        rounding_mode="floor",
    )
    local_columns = support_ordinals.remainder(live_column_counts)
    row_addresses = unique_addresses.index_select(0, support_row_ids)
    raster_rows = row_addresses[:, 1] * row_extents + local_rows
    raster_columns = row_addresses[:, 2] * row_extents + local_columns
    raster_positions = raster_rows * raster_width + raster_columns

    support_weights = requested_haar_point_weights(
        row_addresses,
        raster_rows,
        raster_columns,
        raster_height=raster_height,
        raster_width=raster_width,
        levels=levels,
    )
    return (
        raster_positions,
        support_row_ids,
        support_weights,
        support_offsets,
        requested_row_inverse,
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


def requested_haar_point_weights(
    addresses: torch.Tensor,
    raster_rows: torch.Tensor,
    raster_columns: torch.Tensor,
    *,
    raster_height: int | torch.Tensor,
    raster_width: int | torch.Tensor,
    levels: int | torch.Tensor,
) -> torch.Tensor:
    """Evaluate aligned explicit Haar address/point incidences.

    Unlike :func:`requested_haar_raster_support`, this operation never expands
    a coefficient's rectangular raster support.  The caller supplies only the
    point/address incidences it needs.  This is the shared unary-tail weight
    owner for analytic sparse sources as well as sampled-raster support.
    """

    requested = addresses.to(torch.int64)
    basis_rounds = requested[:, 0]
    level_values = torch.as_tensor(
        levels, dtype=torch.int64, device=requested.device
    ).expand_as(basis_rounds)
    raster_heights = torch.as_tensor(
        raster_height, dtype=torch.int64, device=requested.device
    ).expand_as(basis_rounds)
    raster_widths = torch.as_tensor(
        raster_width, dtype=torch.int64, device=requested.device
    ).expand_as(basis_rounds)
    analysis_depths = torch.where(
        basis_rounds.eq(0),
        level_values,
        level_values - basis_rounds + 1,
    )
    orientations = requested[:, 3]
    row_weights = _requested_haar_axis_weights(
        raster_rows.to(torch.int64),
        axis_extent=raster_heights,
        analysis_depths=analysis_depths,
        detail=torch.bitwise_and(orientations, 2).ne(0),
        levels=level_values,
    )
    column_weights = _requested_haar_axis_weights(
        raster_columns.to(torch.int64),
        axis_extent=raster_widths,
        analysis_depths=analysis_depths,
        detail=torch.bitwise_and(orientations, 1).ne(0),
        levels=level_values,
    )
    support_extents = torch.bitwise_left_shift(
        torch.ones_like(analysis_depths),
        analysis_depths,
    )
    row_starts = requested[:, 1] * support_extents
    column_starts = requested[:, 2] * support_extents
    in_support = (
        raster_rows.to(torch.int64).ge(row_starts)
        & raster_rows.to(torch.int64).lt(
            torch.minimum(
                row_starts + support_extents,
                raster_heights,
            )
        )
        & raster_columns.to(torch.int64).ge(column_starts)
        & raster_columns.to(torch.int64).lt(
            torch.minimum(
                column_starts + support_extents,
                raster_widths,
            )
        )
    )
    return torch.where(
        in_support,
        row_weights * column_weights,
        row_weights.new_zeros(()),
    )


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


def _requested_haar_axis_weights(
    sample_positions: torch.Tensor,
    *,
    axis_extent: int | torch.Tensor,
    analysis_depths: torch.Tensor,
    detail: torch.Tensor,
    levels: int | torch.Tensor,
) -> torch.Tensor:
    """Evaluate one-dimensional Haar path weights under unary tail carry."""

    weights = torch.ones(
        sample_positions.shape[0],
        dtype=torch.float32,
        device=sample_positions.device,
    )
    extent_values = torch.as_tensor(
        axis_extent,
        dtype=torch.int64,
        device=sample_positions.device,
    ).expand_as(sample_positions)
    level_values = torch.as_tensor(
        levels,
        dtype=torch.int64,
        device=sample_positions.device,
    ).expand_as(sample_positions)
    maximum_level_count = (
        int(level_values.max().to(device="cpu"))
        if level_values.shape[0]
        else 0
    )
    for level in range(maximum_level_count):
        stride = 1 << level
        preceding_extent = torch.div(
            extent_values + stride - 1,
            stride,
            rounding_mode="floor",
        )
        preceding_positions = torch.bitwise_right_shift(
            sample_positions,
            level,
        )
        unpaired_tail = preceding_positions.eq(preceding_extent - 1) & (
            torch.remainder(preceding_extent, 2).to(torch.bool)
        )
        weights = weights * torch.where(
            level_values.gt(level)
            & analysis_depths.gt(level)
            & ~unpaired_tail,
            torch.full_like(weights, INVERSE_SQRT2),
            torch.ones_like(weights),
        )
    top_child_positions = torch.bitwise_right_shift(
        sample_positions,
        (analysis_depths - 1).clamp_min(0),
    )
    return weights * torch.where(
        detail & torch.bitwise_and(top_child_positions, 1).ne(0),
        -torch.ones_like(weights),
        torch.ones_like(weights),
    )


__all__ = [
    "INVERSE_SQRT2",
    "analyze_requested_haar_sampled_fields",
    "haar_population_band_statistics",
    "HaarPopulationBandStatistics",
    "packed_haar_analysis_schedule",
    "PackedHaarAnalysisSchedule",
    "butterfly_fold",
    "butterfly_unfold",
    "requested_haar_point_weights",
    "requested_haar_rectangle_weights",
    "requested_haar_raster_support",
]
