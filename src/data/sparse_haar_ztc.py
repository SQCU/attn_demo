"""Ground-truth epsilon support, zero-tree closure, and counted publication."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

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
    height = tl.load(image_sizes + document * 2, mask=live, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
    level = tl.load(levels + document, mask=live, other=0)
    exponent = tl.where(scale <= 1, level, level - scale + 1)
    span = 1 << tl.maximum(exponent, 0)
    cells = ((height + span - 1) // span) * ((width + span - 1) // span)
    valid_cells = tl.minimum(
        tl.maximum(cells - ordinal * CELLS_PER_BRICK, 0),
        CELLS_PER_BRICK,
    )
    scalar_count = valid_cells * tl.where(scale == 0, CHANNELS, 3 * CHANNELS)
    tl.store(valid_counts + row, scalar_count, mask=live)
    is_significant = tl.load(coefficient_support + low, mask=found, other=False)
    tl.store(significant + row, is_significant, mask=live)
    packed = tl.zeros(row.shape, tl.int32)
    for bit in range(4):
        packed |= (
            tl.load(route_mask_bits + row * 4 + bit, mask=live, other=0) > 0
        ).to(tl.int32) << bit
    tl.store(successor_masks + row, packed.to(tl.uint8), mask=live)
    square_sum = tl.zeros(row.shape, tl.float32)
    nonzero_count = tl.zeros(row.shape, tl.int64)
    for column in range(ROW_WIDTH):
        value = tl.load(
            coefficient_values + low * ROW_WIDTH + column,
            mask=found & (column < scalar_count),
            other=0.0,
        )
        tl.store(values + row * ROW_WIDTH + column, value, mask=live)
        square_sum += value.to(tl.float32) * value.to(tl.float32)
        nonzero_count += (value != 0.0).to(tl.int64)
    statistic_index = scale * document_capacity + document
    count_index = scale * documents + document
    tl.atomic_add(scale_document_counts + count_index, 1, mask=live)
    tl.atomic_add(
        scale_squared_sums + statistic_index, square_sum, mask=live
    )
    tl.atomic_add(
        scale_nonzero_counts + statistic_index, nonzero_count, mask=live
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
    physical = link < output_capacity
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
    tl.store(output_document_ids + link, document, mask=live)
    tl.store(output_scale_ids + link, emitted_scale, mask=live)
    tl.store(output_ordinals + link, emitted_ordinal, mask=live)
    for bit in range(4):
        tl.store(
            output_mask_bits + link * 4 + bit,
            tl.where(
                ancestor_link & ((mask_bit & (1 << bit)) != 0),
                1,
                0,
            ),
            mask=live,
        )
    leader = tl.program_id(0) == 0
    required = tl.load(logical_row_count) * (scale_capacity + 1)
    tl.store(output_count, tl.minimum(required, output_capacity), mask=leader)
    tl.atomic_max(
        required_capacity,
        required,
        mask=leader,
    )
    tl.atomic_or(
        status,
        32,
        mask=leader & (required > output_capacity),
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
    output_capacity = output_document_ids.shape[0]
    _scatter_ztc_closure_kernel[(triton.cdiv(output_capacity, 128),)](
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

__all__ = [
    "epsilon_support_from_sparse_coefficients",
    "finalize_sparse_ztc_rows",
    "pack_reduced_ztc_masks",
    "scatter_sparse_ztc_closure",
]

