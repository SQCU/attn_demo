"""Source-neutral sparse Haar and epsilon zero-tree tensor algebra.

Dataset sources emit sparse spatial contributions.  This module is the sole
owner of the transform from those contributions to coefficient rows and ZTC
links.  Its storage grows with supplied sparse contributions and admitted
scale depth; raster area and the unvisited coefficient address space are not
storage dimensions.

All public operations mutate caller-owned tensors and retain device-resident
logical counts.  They contain no document loop, scale loop, tree walk, or
coefficient-capacity validity mask.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from dc_attention.sparse_keyed_segmented_reduce import (
    sparse_keyed_segmented_reduce,
    sparse_keyed_segmented_reduction_workspace,
)


@triton.jit
def _mix_sparse_key(document, scale, ordinal):
    value = (
        document.to(tl.uint64) * 0x9E3779B185EBCA87
        ^ scale.to(tl.uint64) * 0xC2B2AE3D27D4EB4F
        ^ ordinal.to(tl.uint64)
    )
    value ^= value >> 30
    value *= 0xBF58476D1CE4E5B9
    value ^= value >> 27
    value *= 0x94D049BB133111EB
    return value ^ (value >> 31)


@triton.jit
def _find_or_insert_sparse_key(
    document_ids,
    scale_ids,
    ordinals,
    document,
    scale,
    ordinal,
    active,
    capacity,
):
    empty = tl.full(document.shape, 0x7FFFFFFFFFFFFFFF, tl.int64)
    claimed = tl.full(document.shape, -0x8000000000000000, tl.int64)
    slot = (_mix_sparse_key(document, scale, ordinal) % capacity.to(tl.uint64)).to(
        tl.int64
    )
    probes = tl.zeros(document.shape, tl.int64)
    matched = tl.zeros(document.shape, tl.int1)
    created = tl.zeros(document.shape, tl.int1)
    searching = active
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        pointer = document_ids + slot
        prior = tl.atomic_cas(
            tl.where(searching, pointer, document_ids),
            tl.where(searching, empty, tl.full(empty.shape, -1, tl.int64)),
            claimed,
        )
        new = searching & (prior == empty)
        tl.store(scale_ids + slot, scale, mask=new)
        tl.store(ordinals + slot, ordinal, mask=new)
        tl.atomic_xchg(pointer, document, mask=new)
        pending = searching & (prior == claimed)
        existing = searching & (prior == document)
        same = existing & (
            (tl.load(scale_ids + slot, mask=existing, other=-1) == scale)
            & (tl.load(ordinals + slot, mask=existing, other=-1) == ordinal)
        )
        accepted = new | same
        matched |= accepted
        created |= new
        collision = searching & ~accepted & ~pending
        probes += collision.to(tl.int64)
        slot = tl.where(collision, (slot + 1) % capacity, slot)
        searching = active & ~matched & (probes < capacity)
    return slot, matched, created


@triton.jit
def _compact_rectangular_morton_rank(row, column, height, width, bit_count):
    """Invert the compact Morton traversal for one rectangular coordinate."""

    rank = tl.zeros(row.shape, tl.int64)
    local_row = row
    local_column = column
    local_height = height
    local_width = width
    bit = bit_count - 1
    while bit >= 0:
        half = 1 << bit
        upper = tl.minimum(tl.maximum(local_height, 0), half)
        lower = tl.minimum(tl.maximum(local_height - half, 0), half)
        left = tl.minimum(tl.maximum(local_width, 0), half)
        right = tl.minimum(tl.maximum(local_width - half, 0), half)
        down = local_row >= half
        rightward = local_column >= half
        child = down.to(tl.int64) * 2 + rightward.to(tl.int64)
        rank += tl.where(child >= 1, upper * left, 0)
        rank += tl.where(child >= 2, upper * right, 0)
        rank += tl.where(child >= 3, lower * left, 0)
        local_row = tl.where(down, local_row - half, local_row)
        local_column = tl.where(
            rightward, local_column - half, local_column
        )
        local_height = tl.where(down, lower, upper)
        local_width = tl.where(rightward, right, left)
        bit -= 1
    return rank


@triton.jit(
    do_not_specialize=[
        "point_capacity",
        "scale_capacity",
        "maximum_morton_bit_count",
    ],
    do_not_specialize_on_alignment=["point_capacity", "scale_capacity"],
)
def _scatter_sparse_point_haar_kernel(
    point_document_ids,
    point_rows,
    point_columns,
    point_values,
    point_count,
    image_sizes,
    levels,
    output_document_ids,
    output_scale_ids,
    output_ordinals,
    output_values,
    point_capacity,
    scale_capacity,
    maximum_morton_bit_count,
    CELLS_PER_BRICK: tl.constexpr,
    CHANNELS: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    contribution = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    contribution_capacity = point_capacity * scale_capacity
    physical = contribution < contribution_capacity
    point = contribution // scale_capacity
    scale = contribution - point * scale_capacity
    source_live = point < tl.load(point_count)
    document = tl.load(point_document_ids + point, mask=source_live, other=0)
    level = tl.load(levels + document, mask=source_live, other=-1)
    live = physical & source_live & (scale <= level)
    row = tl.load(point_rows + point, mask=live, other=0)
    column = tl.load(point_columns + point, mask=live, other=0)
    height = tl.load(image_sizes + document * 2, mask=live, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
    exponent = tl.where(scale <= 1, level, level - scale + 1)
    span = 1 << tl.maximum(exponent, 0)
    shape_height = (height + span - 1) // span
    shape_width = (width + span - 1) // span
    cell_row = row // span
    cell_column = column // span
    cell_rank = _compact_rectangular_morton_rank(
        cell_row,
        cell_column,
        shape_height,
        shape_width,
        maximum_morton_bit_count,
    )
    brick = cell_rank // CELLS_PER_BRICK
    cell = cell_rank - brick * CELLS_PER_BRICK
    sentinel = tl.full(contribution.shape, 0x7FFFFFFFFFFFFFFF, tl.int64)
    tl.store(
        output_document_ids + contribution,
        tl.where(live, document, sentinel),
        mask=physical,
    )
    tl.store(
        output_scale_ids + contribution,
        tl.where(live, scale, sentinel),
        mask=physical,
    )
    tl.store(
        output_ordinals + contribution,
        tl.where(live, brick, sentinel),
        mask=physical,
    )
    inverse_span = 1.0 / span.to(tl.float32)
    half = span >> 1
    column_sign = tl.where((column % span) < half, 1.0, -1.0)
    row_sign = tl.where((row % span) < half, 1.0, -1.0)
    for output_column in range(ROW_WIDTH):
        value = tl.zeros(contribution.shape, tl.float32)
        for channel in range(CHANNELS):
            source = tl.load(
                point_values + point * CHANNELS + channel,
                mask=live,
                other=0.0,
            ).to(tl.float32) * inverse_span
            approximation_column = channel * CELLS_PER_BRICK + cell
            value = tl.where(
                (scale == 0) & (output_column == approximation_column),
                source,
                value,
            )
            for orientation in range(3):
                detail_column = (
                    orientation * CHANNELS * CELLS_PER_BRICK
                    + channel * CELLS_PER_BRICK
                    + cell
                )
                sign = tl.where(
                    orientation == 0,
                    column_sign,
                    tl.where(
                        orientation == 1,
                        row_sign,
                        row_sign * column_sign,
                    ),
                )
                value = tl.where(
                    (scale != 0) & (output_column == detail_column),
                    source * sign,
                    value,
                )
        tl.store(
            output_values + contribution * ROW_WIDTH + output_column,
            tl.where(live, value, 0.0),
            mask=physical,
        )


@triton.jit
def _scatter_sparse_region_haar_block(
    region_document_ids,
    region_rows,
    region_columns,
    region_sizes,
    region_sums,
    image_sizes,
    levels,
    output_document_ids,
    output_scale_ids,
    output_ordinals,
    output_values,
    output_count,
    required_capacity,
    status,
    contribution,
    contribution_count,
    scale_capacity,
    output_capacity,
    maximum_morton_bit_count,
    CELLS_PER_BRICK: tl.constexpr,
    CHANNELS: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    physical = contribution < contribution_count
    region = contribution // scale_capacity
    scale = contribution - region * scale_capacity
    region_live = physical
    document = tl.load(region_document_ids + region, mask=region_live, other=0)
    level = tl.load(levels + document, mask=region_live, other=-1)
    top = tl.load(region_rows + region, mask=region_live, other=0)
    left = tl.load(region_columns + region, mask=region_live, other=0)
    region_size = tl.load(region_sizes + region, mask=region_live, other=1)
    exponent = tl.where(scale <= 1, level, level - scale + 1)
    span = 1 << tl.maximum(exponent, 0)
    live = (
        physical
        & region_live
        & (scale <= level)
        & (
            ((scale == 0) & (region_size <= span))
            | ((scale != 0) & (region_size <= (span >> 1)))
        )
    )
    height = tl.load(image_sizes + document * 2, mask=live, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
    shape_height = (height + span - 1) // span
    shape_width = (width + span - 1) // span
    cell_row = top // span
    cell_column = left // span
    cell_rank = _compact_rectangular_morton_rank(
        cell_row,
        cell_column,
        shape_height,
        shape_width,
        maximum_morton_bit_count,
    )
    brick = cell_rank // CELLS_PER_BRICK
    cell = cell_rank - brick * CELLS_PER_BRICK
    output, stored, created = _find_or_insert_sparse_key(
        output_document_ids,
        output_scale_ids,
        output_ordinals,
        document,
        scale,
        brick,
        live,
        output_capacity,
    )
    inverse_span = 1.0 / span.to(tl.float32)
    half = span >> 1
    column_sign = tl.where((left % span) < half, 1.0, -1.0)
    row_sign = tl.where((top % span) < half, 1.0, -1.0)
    for channel in range(CHANNELS):
        source = tl.load(
            region_sums + region * CHANNELS + channel,
            mask=live,
            other=0.0,
        ).to(tl.float32) * inverse_span
        approximation_column = channel * CELLS_PER_BRICK + cell
        tl.atomic_add(
            output_values + output * ROW_WIDTH + approximation_column,
            source,
            mask=stored & (scale == 0) & (source != 0.0),
        )
        for orientation in range(3):
            detail_column = (
                orientation * CHANNELS * CELLS_PER_BRICK
                + channel * CELLS_PER_BRICK
                + cell
            )
            sign = tl.where(
                orientation == 0,
                column_sign,
                tl.where(
                    orientation == 1,
                    row_sign,
                    row_sign * column_sign,
                ),
            )
            detail = source * sign
            tl.atomic_add(
                output_values + output * ROW_WIDTH + detail_column,
                detail,
                mask=stored & (scale != 0) & (detail != 0.0),
            )
    created_count = tl.sum(created.to(tl.int32), axis=0)
    logical_base = tl.atomic_add(
        output_count, created_count, mask=created_count != 0
    )
    tl.atomic_max(
        required_capacity,
        logical_base + created_count,
        mask=created_count != 0,
    )
    failed = live & ~stored
    tl.atomic_max(
        required_capacity,
        output_capacity * 2,
        mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
    )
    tl.atomic_or(
        status,
        16,
        mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
    )


@triton.jit(
    do_not_specialize=[
        "region_capacity",
        "scale_capacity",
        "output_capacity",
        "maximum_morton_bit_count",
    ],
    do_not_specialize_on_alignment=["region_capacity", "output_capacity"],
)
def _scatter_sparse_region_haar_kernel(
    region_document_ids,
    region_rows,
    region_columns,
    region_sizes,
    region_sums,
    region_count,
    image_sizes,
    levels,
    output_document_ids,
    output_scale_ids,
    output_ordinals,
    output_values,
    output_count,
    required_capacity,
    status,
    region_capacity,
    scale_capacity,
    output_capacity,
    maximum_morton_bit_count,
    CELLS_PER_BRICK: tl.constexpr,
    CHANNELS: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    region_limit = tl.minimum(tl.load(region_count), region_capacity)
    contribution_count = region_limit * scale_capacity
    contribution = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    stride = tl.num_programs(0) * BLOCK
    active = contribution < contribution_count
    while tl.sum(active.to(tl.int32), axis=0) > 0:
        _scatter_sparse_region_haar_block(
            region_document_ids,
            region_rows,
            region_columns,
            region_sizes,
            region_sums,
            image_sizes,
            levels,
            output_document_ids,
            output_scale_ids,
            output_ordinals,
            output_values,
            output_count,
            required_capacity,
            status,
            contribution,
            contribution_count,
            scale_capacity,
            output_capacity,
            maximum_morton_bit_count,
            CELLS_PER_BRICK=CELLS_PER_BRICK,
            CHANNELS=CHANNELS,
            ROW_WIDTH=ROW_WIDTH,
            BLOCK=BLOCK,
        )
        contribution += stride
        active = contribution < contribution_count


@triton.jit(
    do_not_specialize=["capacity"],
    do_not_specialize_on_alignment=["capacity"],
)
def _initialize_sparse_keyed_rows_kernel(
    document_ids,
    scale_ids,
    ordinals,
    values,
    logical_count,
    capacity,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = row < capacity
    tl.store(
        document_ids + row,
        tl.full(row.shape, 0x7FFFFFFFFFFFFFFF, tl.int64),
        mask=live,
    )
    tl.store(
        scale_ids + row,
        tl.full(row.shape, 0x7FFFFFFFFFFFFFFF, tl.int64),
        mask=live,
    )
    tl.store(
        ordinals + row,
        tl.full(row.shape, 0x7FFFFFFFFFFFFFFF, tl.int64),
        mask=live,
    )
    for column in range(WIDTH):
        tl.store(values + row * WIDTH + column, 0, mask=live)
    if tl.program_id(0) == 0:
        tl.store(logical_count, 0)


@triton.jit(
    do_not_specialize=[
        "coefficient_capacity",
        "route_capacity",
        "document_capacity",
        "scale_capacity",
    ],
    do_not_specialize_on_alignment=[
        "coefficient_capacity",
        "route_capacity",
    ],
)
def _finalize_sparse_ztc_rows_kernel(
    coefficient_document_ids,
    coefficient_scale_ids,
    coefficient_ordinals,
    coefficient_values,
    coefficient_support,
    coefficient_count,
    route_document_ids,
    route_scale_ids,
    route_ordinals,
    route_mask_bits,
    route_count,
    image_sizes,
    levels,
    values,
    valid_counts,
    significant,
    successor_masks,
    scale_document_counts,
    scale_squared_sums,
    scale_nonzero_counts,
    status,
    coefficient_capacity,
    route_capacity,
    documents,
    document_capacity,
    scale_capacity,
    CELLS_PER_BRICK: tl.constexpr,
    CHANNELS: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = (row < route_capacity) & (row < tl.load(route_count))
    document = tl.load(route_document_ids + row, mask=live, other=0)
    scale = tl.load(route_scale_ids + row, mask=live, other=0)
    ordinal = tl.load(route_ordinals + row, mask=live, other=0)
    low = tl.zeros(row.shape, tl.int64)
    high = tl.full(row.shape, coefficient_capacity, tl.int64)
    coefficient_rows = tl.minimum(
        tl.load(coefficient_count), coefficient_capacity
    )
    high = tl.where(live, coefficient_rows, 0)
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        candidate_document = tl.load(
            coefficient_document_ids + middle, mask=searching, other=0
        )
        candidate_scale = tl.load(
            coefficient_scale_ids + middle, mask=searching, other=0
        )
        candidate_ordinal = tl.load(
            coefficient_ordinals + middle, mask=searching, other=0
        )
        less = (
            (candidate_scale < scale)
            | (
                (candidate_scale == scale)
                & (candidate_document < document)
            )
            | (
                (candidate_scale == scale)
                & (candidate_document == document)
                & (candidate_ordinal < ordinal)
            )
        )
        low = tl.where(searching & less, middle + 1, low)
        high = tl.where(searching & ~less, middle, high)
        searching = live & (low < high)
    found_document = tl.load(
        coefficient_document_ids + low,
        mask=live & (low < coefficient_rows),
        other=-1,
    )
    found_scale = tl.load(
        coefficient_scale_ids + low,
        mask=live & (low < coefficient_rows),
        other=-1,
    )
    found_ordinal = tl.load(
        coefficient_ordinals + low,
        mask=live & (low < coefficient_rows),
        other=-1,
    )
    found = (
        live
        & (found_document == document)
        & (found_scale == scale)
        & (found_ordinal == ordinal)
    )
    tl.atomic_or(
        status,
        64,
        mask=tl.sum((live & ~found).to(tl.int32), axis=0) != 0,
    )
    height = tl.load(image_sizes + document * 2, mask=found, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=found, other=1)
    level = tl.load(levels + document, mask=found, other=0)
    exponent = tl.where(scale <= 1, level, level - scale + 1)
    span = 1 << tl.maximum(exponent, 0)
    cells = ((height + span - 1) // span) * ((width + span - 1) // span)
    valid_cells = tl.minimum(
        tl.maximum(cells - ordinal * CELLS_PER_BRICK, 0),
        CELLS_PER_BRICK,
    )
    scalar_count = valid_cells * tl.where(scale == 0, CHANNELS, 3 * CHANNELS)
    tl.store(valid_counts + row, scalar_count, mask=found)
    is_significant = tl.load(coefficient_support + low, mask=found, other=False)
    tl.store(significant + row, is_significant, mask=found)
    packed = tl.zeros(row.shape, tl.int32)
    for bit in range(4):
        packed |= (
            tl.load(route_mask_bits + row * 4 + bit, mask=found, other=0) > 0
        ).to(tl.int32) << bit
    tl.store(successor_masks + row, packed.to(tl.uint8), mask=found)
    square_sum = tl.zeros(row.shape, tl.float32)
    nonzero_count = tl.zeros(row.shape, tl.int64)
    for column in range(ROW_WIDTH):
        value = tl.load(
            coefficient_values + low * ROW_WIDTH + column,
            mask=found & (column < scalar_count),
            other=0.0,
        )
        tl.store(values + row * ROW_WIDTH + column, value, mask=found)
        square_sum += value.to(tl.float32) * value.to(tl.float32)
        nonzero_count += (value != 0.0).to(tl.int64)
    statistic_index = scale * document_capacity + document
    count_index = scale * documents + document
    tl.atomic_add(scale_document_counts + count_index, 1, mask=found)
    tl.atomic_add(
        scale_squared_sums + statistic_index, square_sum, mask=found
    )
    tl.atomic_add(
        scale_nonzero_counts + statistic_index, nonzero_count, mask=found
    )


@triton.jit(
    do_not_specialize=[
        "documents",
        "scales",
        "document_capacity",
        "scale_stride",
    ],
    do_not_specialize_on_alignment=["documents", "scales"],
)
def _initialize_sparse_geometry_kernel(
    image_sizes,
    levels,
    scale_capacities,
    document_scale_counts,
    field_geometry,
    coefficient_geometry,
    scale_valid_counts,
    documents,
    scales,
    document_capacity,
    scale_stride,
    CELLS_PER_BRICK: tl.constexpr,
    CHANNELS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    document = index % documents
    scale = index // documents
    live = (scale < scales) & (document < documents)
    height = tl.load(image_sizes + document * 2, mask=live, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
    level = tl.load(levels + document, mask=live, other=0)
    admitted = tl.minimum(level + 1, scales)
    exponent = tl.where(scale <= 1, level, level - scale + 1)
    span = 1 << tl.maximum(exponent, 0)
    cells = ((height + span - 1) // span) * ((width + span - 1) // span)
    capacity = (cells + CELLS_PER_BRICK - 1) // CELLS_PER_BRICK
    active = live & (scale < admitted)
    tl.store(
        scale_capacities + document * scale_stride + scale,
        tl.where(active, capacity, 0),
        mask=live,
    )
    scalar_count = cells * tl.where(scale == 0, CHANNELS, 3 * CHANNELS)
    tl.store(
        scale_valid_counts + scale * document_capacity + document,
        tl.where(active, scalar_count, 0),
        mask=live,
    )
    first_scale = live & (scale == 0)
    tl.store(
        document_scale_counts + document,
        admitted,
        mask=first_scale,
    )
    for column in range(5):
        field_value = tl.where(
            column == 0,
            height,
            tl.where(
                column == 1,
                width,
                tl.where(
                    column == 2,
                    level,
                    tl.where(
                        column == 3,
                        CELLS_PER_BRICK,
                        admitted,
                    ),
                ),
            ),
        )
        coefficient_value = tl.where(column == 4, CHANNELS, field_value)
        tl.store(
            field_geometry + document * 5 + column,
            field_value,
            mask=first_scale,
        )
        tl.store(
            coefficient_geometry + document * 5 + column,
            coefficient_value,
            mask=first_scale,
        )


@triton.jit(
    do_not_specialize=["documents", "scales", "document_capacity"],
    do_not_specialize_on_alignment=["documents", "scales"],
)
def _publish_sparse_offsets_kernel(
    counts,
    inclusive_prefix,
    scale_offsets,
    scale_document_offsets,
    documents,
    scales,
    document_capacity,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    terminal = documents * scales
    live = index < terminal
    scale = index // documents
    document = index - scale * documents
    inclusive = tl.load(inclusive_prefix + index, mask=live, other=0)
    count = tl.load(counts + index, mask=live, other=0)
    exclusive = inclusive - count
    output = scale * (document_capacity + 1) + document
    tl.store(scale_document_offsets + output, exclusive, mask=live)
    scale_terminal = live & (document + 1 == documents)
    tl.store(scale_document_offsets + output + 1, inclusive, mask=scale_terminal)
    tl.store(scale_offsets + scale, exclusive, mask=live & (document == 0))
    tl.store(
        scale_offsets + scales + (index - index),
        inclusive,
        mask=live & (index + 1 == terminal),
    )


@triton.jit(
    do_not_specialize=["row_capacity"],
    do_not_specialize_on_alignment=["row_capacity"],
)
def _epsilon_support_kernel(
    document_ids,
    scale_ids,
    values,
    logical_row_count,
    document_rms,
    relative_epsilon,
    support,
    row_capacity,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = (row < row_capacity) & (row < tl.load(logical_row_count))
    document = tl.load(document_ids + row, mask=live, other=0)
    scale = tl.load(scale_ids + row, mask=live, other=0)
    maximum = tl.zeros(row.shape, tl.float32)
    for column in range(ROW_WIDTH):
        maximum = tl.maximum(
            maximum,
            tl.abs(
                tl.load(
                    values + row * ROW_WIDTH + column,
                    mask=live,
                    other=0.0,
                ).to(tl.float32)
            ),
        )
    threshold = (
        tl.load(document_rms + document, mask=live, other=0.0)
        * tl.load(relative_epsilon + document, mask=live, other=0.0)
    )
    tl.store(support + row, (scale == 0) | (maximum > threshold), mask=live)


@triton.jit(
    do_not_specialize=[
        "row_capacity",
        "scale_capacity",
        "output_capacity",
    ],
    do_not_specialize_on_alignment=["row_capacity", "output_capacity"],
)
def _scatter_ztc_closure_kernel(
    document_ids,
    scale_ids,
    ordinals,
    support,
    logical_row_count,
    output_document_ids,
    output_scale_ids,
    output_ordinals,
    output_mask_bits,
    output_count,
    required_capacity,
    status,
    row_capacity,
    scale_capacity,
    output_capacity,
    BLOCK: tl.constexpr,
):
    link = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    link_capacity = row_capacity * (scale_capacity + 1)
    physical = link < link_capacity
    row = link // (scale_capacity + 1)
    slot = link - row * (scale_capacity + 1)
    row_live = row < tl.load(logical_row_count)
    document = tl.load(document_ids + row, mask=row_live, other=0)
    scale = tl.load(scale_ids + row, mask=row_live, other=0)
    ordinal = tl.load(ordinals + row, mask=row_live, other=0)
    significant = tl.load(support + row, mask=row_live, other=False)
    self_link = row_live & (slot == 0) & ((scale == 0) | significant)
    hop = tl.maximum(slot - 1, 0)
    ancestor_link = row_live & significant & (slot > 0) & (hop < scale)
    child_scale = scale - hop
    fine_hops = tl.minimum(hop, tl.maximum(scale - 1, 0))
    child_ordinal = ordinal >> (2 * fine_hops)
    parent_scale = child_scale - 1
    parent_ordinal = tl.where(
        child_scale == 1,
        child_ordinal,
        child_ordinal >> 2,
    )
    child_slot = child_ordinal & 3
    mask_bit = tl.where(child_scale == 1, 1, 1 << child_slot)
    live = physical & (self_link | ancestor_link)
    emitted_scale = tl.where(self_link, scale, parent_scale)
    emitted_ordinal = tl.where(self_link, ordinal, parent_ordinal)
    output, stored, created = _find_or_insert_sparse_key(
        output_document_ids,
        output_scale_ids,
        output_ordinals,
        document,
        emitted_scale,
        emitted_ordinal,
        live,
        output_capacity,
    )
    for bit in range(4):
        tl.atomic_add(
            output_mask_bits + output * 4 + bit,
            tl.where(
                ancestor_link & ((mask_bit & (1 << bit)) != 0),
                1,
                0,
            ),
            mask=stored,
        )
    created_count = tl.sum(created.to(tl.int32), axis=0)
    logical_base = tl.atomic_add(
        output_count, created_count, mask=created_count != 0
    )
    tl.atomic_max(
        required_capacity,
        logical_base + created_count,
        mask=created_count != 0,
    )
    failed = live & ~stored
    tl.atomic_max(
        required_capacity,
        output_capacity * 2,
        mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
    )
    tl.atomic_or(
        status,
        32,
        mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
    )


@triton.jit(
    do_not_specialize=[
        "coefficient_capacity",
        "route_capacity",
        "scale_capacity",
    ],
    do_not_specialize_on_alignment=[
        "coefficient_capacity",
        "route_capacity",
    ],
)
def _measure_sparse_ztc_critical_edges_kernel(
    coefficient_document_ids,
    coefficient_scale_ids,
    coefficient_ordinals,
    coefficient_values,
    coefficient_count,
    route_document_ids,
    route_scale_ids,
    route_ordinals,
    route_count,
    critical_edge_magnitudes,
    coefficient_capacity,
    route_capacity,
    scale_capacity,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Reduce every physical coefficient into each retained ancestor edge."""

    link = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    link_capacity = coefficient_capacity * scale_capacity
    physical = link < link_capacity
    row = link // scale_capacity
    hop = link - row * scale_capacity
    coefficient_rows = tl.minimum(
        tl.load(coefficient_count), coefficient_capacity
    )
    row_live = physical & (row < coefficient_rows)
    document = tl.load(
        coefficient_document_ids + row, mask=row_live, other=0
    )
    scale = tl.load(coefficient_scale_ids + row, mask=row_live, other=0)
    ordinal = tl.load(coefficient_ordinals + row, mask=row_live, other=0)
    live = row_live & (scale > 0) & (hop < scale)
    child_scale = scale - hop
    fine_hops = tl.minimum(hop, tl.maximum(scale - 1, 0))
    child_ordinal = ordinal >> (2 * fine_hops)
    parent_scale = child_scale - 1
    parent_ordinal = tl.where(
        child_scale == 1,
        child_ordinal,
        child_ordinal >> 2,
    )
    child_slot = tl.where(child_scale == 1, 0, child_ordinal & 3)

    maximum = tl.zeros(link.shape, tl.float32)
    for column in range(ROW_WIDTH):
        maximum = tl.maximum(
            maximum,
            tl.abs(tl.load(
                coefficient_values + row * ROW_WIDTH + column,
                mask=live,
                other=0.0,
            ).to(tl.float32)),
        )

    route_rows = tl.minimum(tl.load(route_count), route_capacity)
    low = tl.zeros(link.shape, tl.int64)
    high = tl.where(live, route_rows, 0)
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        candidate_scale = tl.load(
            route_scale_ids + middle, mask=searching, other=0
        )
        candidate_document = tl.load(
            route_document_ids + middle, mask=searching, other=0
        )
        candidate_ordinal = tl.load(
            route_ordinals + middle, mask=searching, other=0
        )
        less = (
            (candidate_scale < parent_scale)
            | (
                (candidate_scale == parent_scale)
                & (candidate_document < document)
            )
            | (
                (candidate_scale == parent_scale)
                & (candidate_document == document)
                & (candidate_ordinal < parent_ordinal)
            )
        )
        low = tl.where(searching & less, middle + 1, low)
        high = tl.where(searching & ~less, middle, high)
        searching = live & (low < high)
    found_scale = tl.load(
        route_scale_ids + low,
        mask=live & (low < route_rows),
        other=-1,
    )
    found_document = tl.load(
        route_document_ids + low,
        mask=live & (low < route_rows),
        other=-1,
    )
    found_ordinal = tl.load(
        route_ordinals + low,
        mask=live & (low < route_rows),
        other=-1,
    )
    found = (
        live
        & (found_scale == parent_scale)
        & (found_document == document)
        & (found_ordinal == parent_ordinal)
    )
    tl.atomic_max(
        critical_edge_magnitudes + low * 4 + child_slot,
        maximum,
        mask=found,
    )


@triton.jit(
    do_not_specialize=["route_capacity"],
    do_not_specialize_on_alignment=["route_capacity"],
)
def _normalize_sparse_ztc_critical_edges_kernel(
    route_document_ids,
    route_count,
    document_rms,
    log_critical_epsilon,
    route_capacity,
    BLOCK: tl.constexpr,
):
    edge = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = edge // 4
    live = (row < route_capacity) & (row < tl.load(route_count))
    document = tl.load(route_document_ids + row, mask=live, other=0)
    magnitude = tl.load(log_critical_epsilon + edge, mask=live, other=0.0)
    rms = tl.load(document_rms + document, mask=live, other=1.0)
    relative = magnitude / tl.maximum(rms.to(tl.float32), 1.17549435e-38)
    tl.store(
        log_critical_epsilon + edge,
        tl.log(tl.maximum(relative, 1.17549435e-38)),
        mask=live,
    )


def scatter_sparse_point_haar_contributions(
    point_document_ids: torch.Tensor,
    point_rows: torch.Tensor,
    point_columns: torch.Tensor,
    point_values: torch.Tensor,
    point_count: torch.Tensor,
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    output_document_ids: torch.Tensor,
    output_scale_ids: torch.Tensor,
    output_ordinals: torch.Tensor,
    output_values: torch.Tensor,
    *,
    scale_capacity: int,
    cells_per_brick: int,
    maximum_morton_bit_count: int,
) -> None:
    """Scatter sparse spatial deltas directly to every affected Haar band."""

    point_capacity = point_document_ids.shape[0]
    contribution_capacity = point_capacity * scale_capacity
    _scatter_sparse_point_haar_kernel[(triton.cdiv(contribution_capacity, 128),)](
        point_document_ids,
        point_rows,
        point_columns,
        point_values,
        point_count,
        image_sizes,
        levels,
        output_document_ids,
        output_scale_ids,
        output_ordinals,
        output_values,
        point_capacity,
        scale_capacity,
        maximum_morton_bit_count,
        CELLS_PER_BRICK=cells_per_brick,
        CHANNELS=point_values.shape[1],
        ROW_WIDTH=output_values.shape[1],
        BLOCK=128,
    )


def initialize_sparse_keyed_rows(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    values: torch.Tensor,
    logical_count: torch.Tensor,
) -> None:
    """Reset one reusable keyed arena without allocating a validity tensor."""

    capacity = document_ids.shape[0]
    _initialize_sparse_keyed_rows_kernel[(triton.cdiv(capacity, 128),)](
        document_ids,
        scale_ids,
        ordinals,
        values,
        logical_count,
        capacity,
        WIDTH=values.shape[1],
        BLOCK=128,
    )


def scatter_sparse_region_haar_contributions(
    region_document_ids: torch.Tensor,
    region_rows: torch.Tensor,
    region_columns: torch.Tensor,
    region_sizes: torch.Tensor,
    region_sums: torch.Tensor,
    region_count: torch.Tensor,
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    output_document_ids: torch.Tensor,
    output_scale_ids: torch.Tensor,
    output_ordinals: torch.Tensor,
    output_values: torch.Tensor,
    output_count: torch.Tensor,
    required_capacity: torch.Tensor,
    status: torch.Tensor,
    *,
    scale_capacity: int,
    cells_per_brick: int,
    maximum_morton_bit_count: int,
) -> None:
    """Scatter an epsilon-flat source partition into all ancestor bands."""

    combinations = region_document_ids.shape[0] * scale_capacity
    programs = min(256, triton.cdiv(combinations, 128))
    _scatter_sparse_region_haar_kernel[(programs,)](
        region_document_ids,
        region_rows,
        region_columns,
        region_sizes,
        region_sums,
        region_count,
        image_sizes,
        levels,
        output_document_ids,
        output_scale_ids,
        output_ordinals,
        output_values,
        output_count,
        required_capacity,
        status,
        region_document_ids.shape[0],
        scale_capacity,
        output_document_ids.shape[0],
        maximum_morton_bit_count,
        CELLS_PER_BRICK=cells_per_brick,
        CHANNELS=region_sums.shape[1],
        ROW_WIDTH=output_values.shape[1],
        BLOCK=128,
    )


def stable_reduce_sparse_keyed_sums(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    values: torch.Tensor,
    output_document_ids: torch.Tensor,
    output_scale_ids: torch.Tensor,
    output_ordinals: torch.Tensor,
    output_values: torch.Tensor,
    output_logical_count: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    """Radix-sort equal sparse keys and sum their contiguous segments."""

    sparse_keyed_segmented_reduce(
        document_ids,
        scale_ids,
        ordinals,
        values,
        output_document_ids,
        output_scale_ids,
        output_ordinals,
        output_values,
        output_logical_count,
        workspace,
    )


def haar_coefficients_from_child_moments(
    child_sums: torch.Tensor,
    normalization_spans: torch.Tensor,
    output_approximation: torch.Tensor,
    output_details: torch.Tensor,
) -> None:
    """Form approximation and three detail orientations from four moments."""

    inverse_span = torch.reciprocal(normalization_spans.to(child_sums.dtype))
    ul = child_sums[:, 0]
    ur = child_sums[:, 1]
    ll = child_sums[:, 2]
    lr = child_sums[:, 3]
    output_approximation.copy_((ul + ur + ll + lr) * inverse_span[:, None])
    output_details[:, 0].copy_((ul - ur + ll - lr) * inverse_span[:, None])
    output_details[:, 1].copy_((ul + ur - ll - lr) * inverse_span[:, None])
    output_details[:, 2].copy_((ul - ur - ll + lr) * inverse_span[:, None])


def sparse_parseval_rms(
    document_ids: torch.Tensor,
    values: torch.Tensor,
    logical_row_count: torch.Tensor,
    image_sizes: torch.Tensor,
    document_energy: torch.Tensor,
    document_rms: torch.Tensor,
    *,
    channels: int,
) -> None:
    """Compute image RMS from sparse orthonormal coefficients by Parseval."""

    row = torch.arange(document_ids.shape[0], device=document_ids.device)
    live = row < logical_row_count
    documents = torch.where(live, document_ids, 0)
    energy = torch.sum(values.to(torch.float32).square(), dim=1)
    document_energy.zero_()
    document_energy.index_add_(
        0, documents, energy * live.to(energy.dtype)
    )
    pixels = image_sizes[:, 0] * image_sizes[:, 1] * channels
    document_rms.copy_(
        torch.sqrt(document_energy / pixels.to(document_energy.dtype))
    )


def epsilon_support_from_sparse_coefficients(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    values: torch.Tensor,
    logical_row_count: torch.Tensor,
    document_rms: torch.Tensor,
    relative_epsilon: torch.Tensor,
    support: torch.Tensor,
) -> None:
    """Threshold only physically present coefficient rows."""

    row_capacity = document_ids.shape[0]
    _epsilon_support_kernel[(triton.cdiv(row_capacity, 128),)](
        document_ids,
        scale_ids,
        values,
        logical_row_count,
        document_rms,
        relative_epsilon,
        support,
        row_capacity,
        ROW_WIDTH=values.shape[1],
        BLOCK=128,
    )


def scatter_sparse_ztc_closure(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    support: torch.Tensor,
    logical_row_count: torch.Tensor,
    output_document_ids: torch.Tensor,
    output_scale_ids: torch.Tensor,
    output_ordinals: torch.Tensor,
    output_mask_bits: torch.Tensor,
    output_count: torch.Tensor,
    required_capacity: torch.Tensor,
    status: torch.Tensor,
    *,
    scale_capacity: int,
) -> None:
    """Emit only significant rows and their ancestor successor links."""

    row_capacity = document_ids.shape[0]
    link_capacity = row_capacity * (scale_capacity + 1)
    _scatter_ztc_closure_kernel[(triton.cdiv(link_capacity, 128),)](
        document_ids,
        scale_ids,
        ordinals,
        support,
        logical_row_count,
        output_document_ids,
        output_scale_ids,
        output_ordinals,
        output_mask_bits,
        output_count,
        required_capacity,
        status,
        row_capacity,
        scale_capacity,
        output_document_ids.shape[0],
        BLOCK=128,
    )


def measure_sparse_ztc_critical_edges(
    coefficient_document_ids: torch.Tensor,
    coefficient_scale_ids: torch.Tensor,
    coefficient_ordinals: torch.Tensor,
    coefficient_values: torch.Tensor,
    coefficient_count: torch.Tensor,
    route_document_ids: torch.Tensor,
    route_scale_ids: torch.Tensor,
    route_ordinals: torch.Tensor,
    route_count: torch.Tensor,
    document_rms: torch.Tensor,
    log_critical_epsilon: torch.Tensor,
    *,
    scale_capacity: int,
) -> None:
    """Publish the continuous ε field over retained sparse graph edges.

    Every physically present coefficient contributes its exact magnitude to
    all retained ancestor edges. The sampled ε controls which parent rows are
    executed, but never changes the target value of an edge that is present.
    """

    log_critical_epsilon.zero_()
    coefficient_capacity = coefficient_document_ids.shape[0]
    link_capacity = coefficient_capacity * scale_capacity
    _measure_sparse_ztc_critical_edges_kernel[(
        triton.cdiv(link_capacity, 128),
    )](
        coefficient_document_ids,
        coefficient_scale_ids,
        coefficient_ordinals,
        coefficient_values,
        coefficient_count,
        route_document_ids,
        route_scale_ids,
        route_ordinals,
        route_count,
        log_critical_epsilon,
        coefficient_capacity,
        route_document_ids.shape[0],
        scale_capacity,
        ROW_WIDTH=coefficient_values.shape[1],
        BLOCK=128,
    )
    _normalize_sparse_ztc_critical_edges_kernel[(
        triton.cdiv(route_document_ids.shape[0] * 4, 128),
    )](
        route_document_ids,
        route_count,
        document_rms,
        log_critical_epsilon,
        route_document_ids.shape[0],
        BLOCK=128,
    )


def finalize_sparse_ztc_rows(
    coefficient_document_ids: torch.Tensor,
    coefficient_scale_ids: torch.Tensor,
    coefficient_ordinals: torch.Tensor,
    coefficient_values: torch.Tensor,
    coefficient_support: torch.Tensor,
    coefficient_count: torch.Tensor,
    route_document_ids: torch.Tensor,
    route_scale_ids: torch.Tensor,
    route_ordinals: torch.Tensor,
    route_mask_bits: torch.Tensor,
    route_count: torch.Tensor,
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    values: torch.Tensor,
    valid_counts: torch.Tensor,
    significant: torch.Tensor,
    successor_masks: torch.Tensor,
    metadata_counts: torch.Tensor,
    metadata_prefix: torch.Tensor,
    scale_offsets: torch.Tensor,
    scale_document_offsets: torch.Tensor,
    scale_capacities: torch.Tensor,
    document_scale_counts: torch.Tensor,
    field_geometry: torch.Tensor,
    coefficient_geometry: torch.Tensor,
    scale_squared_sums: torch.Tensor,
    scale_valid_counts: torch.Tensor,
    scale_nonzero_counts: torch.Tensor,
    status: torch.Tensor,
    *,
    scale_count: int,
    cells_per_brick: int,
    channels: int,
) -> None:
    """Join reduced coefficients with reduced ZTC links and publish offsets."""

    documents = image_sizes.shape[0]
    document_capacity = scale_valid_counts.shape[1]
    metadata_rows = documents * scale_count
    metadata_counts[:metadata_rows].zero_()
    scale_squared_sums[:scale_count].zero_()
    scale_valid_counts[:scale_count].zero_()
    scale_nonzero_counts[:scale_count].zero_()
    _initialize_sparse_geometry_kernel[(triton.cdiv(metadata_rows, 128),)](
        image_sizes,
        levels,
        scale_capacities,
        document_scale_counts,
        field_geometry,
        coefficient_geometry,
        scale_valid_counts,
        documents,
        scale_count,
        document_capacity,
        scale_capacities.shape[1],
        CELLS_PER_BRICK=cells_per_brick,
        CHANNELS=channels,
        BLOCK=128,
    )
    _finalize_sparse_ztc_rows_kernel[
        (triton.cdiv(route_document_ids.shape[0], 128),)
    ](
        coefficient_document_ids,
        coefficient_scale_ids,
        coefficient_ordinals,
        coefficient_values,
        coefficient_support,
        coefficient_count,
        route_document_ids,
        route_scale_ids,
        route_ordinals,
        route_mask_bits,
        route_count,
        image_sizes,
        levels,
        values,
        valid_counts,
        significant,
        successor_masks,
        metadata_counts,
        scale_squared_sums,
        scale_nonzero_counts,
        status,
        coefficient_document_ids.shape[0],
        route_document_ids.shape[0],
        documents,
        document_capacity,
        scale_count,
        CELLS_PER_BRICK=cells_per_brick,
        CHANNELS=channels,
        ROW_WIDTH=values.shape[1],
        BLOCK=128,
    )
    torch.cumsum(
        metadata_counts[:metadata_rows],
        dim=0,
        out=metadata_prefix[:metadata_rows],
    )
    _publish_sparse_offsets_kernel[(triton.cdiv(metadata_rows, 128),)](
        metadata_counts,
        metadata_prefix,
        scale_offsets,
        scale_document_offsets,
        documents,
        scale_count,
        document_capacity,
        BLOCK=128,
    )


def pack_reduced_ztc_masks(
    reduced_mask_bits: torch.Tensor,
    logical_row_count: torch.Tensor,
    successor_masks: torch.Tensor,
) -> None:
    """Pack four reduced child-presence columns into successor-mask bytes."""

    row = torch.arange(reduced_mask_bits.shape[0], device=reduced_mask_bits.device)
    live = row < logical_row_count
    packed = (
        (reduced_mask_bits[:, 0] > 0).to(torch.uint8)
        | ((reduced_mask_bits[:, 1] > 0).to(torch.uint8) << 1)
        | ((reduced_mask_bits[:, 2] > 0).to(torch.uint8) << 2)
        | ((reduced_mask_bits[:, 3] > 0).to(torch.uint8) << 3)
    )
    successor_masks.copy_(torch.where(live, packed, 0))


@triton.jit
def _zero_selected_coefficient_statistics_kernel(
    document_energy,
    scale_squared_sums,
    scale_nonzero_counts,
    statistic_count,
    document_count,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(document_energy + index, 0.0, mask=index < document_count)
    tl.store(scale_squared_sums + index, 0.0, mask=index < statistic_count)
    tl.store(scale_nonzero_counts + index, 0, mask=index < statistic_count)


@triton.jit(
    do_not_specialize=["row_capacity", "scale_count"],
    do_not_specialize_on_alignment=["row_capacity", "scale_count"],
)
def _accumulate_selected_coefficient_statistics_kernel(
    document_ids,
    scale_ids,
    values,
    valid_counts,
    logical_row_count,
    document_energy,
    scale_squared_sums,
    scale_nonzero_counts,
    row_capacity,
    scale_count,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = (row < row_capacity) & (row < tl.load(logical_row_count))
    document = tl.load(document_ids + row, mask=live, other=0)
    scale = tl.load(scale_ids + row, mask=live, other=0)
    valid = tl.load(valid_counts + row, mask=live, other=0).to(tl.int64)
    squared = tl.zeros(row.shape, tl.float32)
    nonzero = tl.zeros(row.shape, tl.int64)
    for column in range(ROW_WIDTH):
        column_live = live & (column < valid)
        value = tl.load(
            values + row * ROW_WIDTH + column,
            mask=column_live,
            other=0.0,
        ).to(tl.float32)
        squared += value * value
        nonzero += column_live & (value != 0.0)
    statistic = document * scale_count + scale
    tl.atomic_add(document_energy + document, squared, mask=live)
    tl.atomic_add(scale_squared_sums + statistic, squared, mask=live)
    tl.atomic_add(scale_nonzero_counts + statistic, nonzero, mask=live)


@triton.jit
def _finalize_selected_document_rms_kernel(
    coefficient_layout_geometry,
    document_energy,
    document_rms,
    document_count,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = document < document_count
    geometry = coefficient_layout_geometry + document * 5
    height = tl.load(geometry, mask=live, other=1)
    width = tl.load(geometry + 1, mask=live, other=1)
    channels = tl.load(geometry + 4, mask=live, other=1)
    energy = tl.load(document_energy + document, mask=live, other=0.0)
    scalar_count = tl.maximum(height * width * channels, 1).to(tl.float32)
    tl.store(document_rms + document, tl.sqrt(energy / scalar_count), mask=live)


def selected_sparse_coefficient_statistics(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    values: torch.Tensor,
    valid_counts: torch.Tensor,
    logical_row_count: torch.Tensor,
    coefficient_layout_geometry: torch.Tensor,
    document_energy: torch.Tensor,
    document_rms: torch.Tensor,
    scale_squared_sums: torch.Tensor,
    scale_nonzero_counts: torch.Tensor,
    *,
    scale_count: int,
) -> None:
    """Reduce one coefficient document without reference to its producer."""

    document_count = coefficient_layout_geometry.shape[0]
    statistic_count = document_count * scale_count
    _zero_selected_coefficient_statistics_kernel[(
        triton.cdiv(max(statistic_count, document_count), 128),
    )](
        document_energy,
        scale_squared_sums,
        scale_nonzero_counts,
        statistic_count,
        document_count,
        BLOCK=128,
    )
    _accumulate_selected_coefficient_statistics_kernel[(
        triton.cdiv(document_ids.shape[0], 128),
    )](
        document_ids,
        scale_ids,
        values,
        valid_counts,
        logical_row_count,
        document_energy,
        scale_squared_sums,
        scale_nonzero_counts,
        document_ids.shape[0],
        scale_count,
        ROW_WIDTH=values.shape[1],
        BLOCK=128,
    )
    _finalize_selected_document_rms_kernel[(
        triton.cdiv(document_count, 128),
    )](
        coefficient_layout_geometry,
        document_energy,
        document_rms,
        document_count,
        BLOCK=128,
    )


__all__ = [
    "epsilon_support_from_sparse_coefficients",
    "finalize_sparse_ztc_rows",
    "measure_sparse_ztc_critical_edges",
    "haar_coefficients_from_child_moments",
    "initialize_sparse_keyed_rows",
    "pack_reduced_ztc_masks",
    "scatter_sparse_point_haar_contributions",
    "scatter_sparse_region_haar_contributions",
    "scatter_sparse_ztc_closure",
    "selected_sparse_coefficient_statistics",
    "sparse_parseval_rms",
    "sparse_keyed_segmented_reduction_workspace",
    "stable_reduce_sparse_keyed_sums",
]
