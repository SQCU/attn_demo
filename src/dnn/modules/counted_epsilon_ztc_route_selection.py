"""Parallel selected-row publication kernels for counted routes."""

from __future__ import annotations

import triton
import triton.language as tl

@triton.jit(do_not_specialize=["scale", "scale_count"])
def _select_publish_count_block(
    row,
    scale,
    scale_count,
    current_documents,
    current_ordinals,
    current_count,
    current_document_offsets,
    selected_masks,
    field_geometry,
    scale_offsets,
    route_documents,
    route_scales,
    route_ordinals,
    route_masks,
    child_capacities,
    status,
    required_capacity,
    DOCUMENTS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
):
    count = tl.load(current_count)
    logical = row < count
    live = logical & (row < ROW_CAPACITY)
    document = tl.load(current_documents + row, mask=live, other=0)
    ordinal = tl.load(current_ordinals + row, mask=live, other=0)
    route_base = tl.load(scale_offsets + scale)
    output = route_base + row
    output_live = live & (output < ROW_CAPACITY)
    selected = tl.load(selected_masks + row, mask=live, other=0).to(tl.int32)
    geometry = field_geometry + document * 5
    height = tl.load(geometry, mask=live, other=0)
    width = tl.load(geometry + 1, mask=live, other=0)
    level = tl.load(geometry + 2, mask=live, other=0)
    cells_per_brick = tl.load(geometry + 3, mask=live, other=1)
    admitted = tl.load(geometry + 4, mask=live, other=0)
    child_scale = scale + 1
    exponent = tl.where(child_scale <= 1, level, level - child_scale + 1)
    span = 1 << tl.maximum(exponent, 0)
    cells = ((height + span - 1) // span) * ((width + span - 1) // span)
    child_capacity = tl.where(
        live & (child_scale < admitted),
        (cells + cells_per_brick - 1) // cells_per_brick,
        0,
    )
    valid_bits = tl.zeros(row.shape, tl.int32)
    for slot in range(4):
        detail_valid = (ordinal * 4 + slot) < child_capacity
        root_valid = (slot == 0) & (ordinal < child_capacity)
        valid_bits |= tl.where(
            scale == 0, root_valid, detail_valid
        ).to(tl.int32) << slot
    selected &= tl.where(
        scale + 1 < scale_count, valid_bits, 0
    )
    tl.atomic_or(
        status + row * 0,
        tl.full(row.shape, 1, tl.int32),
        mask=logical & ~output_live,
    )
    tl.atomic_max(
        required_capacity + row * 0,
        output + 1,
        mask=logical,
    )
    tl.store(route_documents + output, document, mask=output_live)
    tl.store(route_scales + output, scale, mask=output_live)
    tl.store(route_ordinals + output, ordinal, mask=output_live)
    tl.store(route_masks + output, selected, mask=output_live)
    document_start = tl.load(
        current_document_offsets + document, mask=live, other=-1
    )
    tl.store(
        child_capacities + document,
        child_capacity,
        mask=live & (row == document_start),
    )


@triton.jit(do_not_specialize=["scale", "scale_count"])
def _select_publish_count_kernel(
    scale,
    scale_count,
    current_scale_output,
    current_documents,
    current_ordinals,
    current_count,
    current_document_offsets,
    selected_masks,
    field_geometry,
    scale_offsets,
    route_documents,
    route_scales,
    route_ordinals,
    route_masks,
    child_capacities,
    status,
    required_capacity,
    DOCUMENTS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    terminal = tl.minimum(tl.load(current_count), ROW_CAPACITY)
    row = start + tl.arange(0, BLOCK)
    tl.store(
        current_scale_output,
        scale,
        mask=tl.program_id(0) == 0,
    )
    _select_publish_count_block(
        row,
        scale,
        scale_count,
        current_documents,
        current_ordinals,
        current_count,
        current_document_offsets,
        selected_masks,
        field_geometry,
        scale_offsets,
        route_documents,
        route_scales,
        route_ordinals,
        route_masks,
        child_capacities,
        status,
        required_capacity,
        DOCUMENTS,
        ROW_CAPACITY,
    )


@triton.jit(do_not_specialize=["scale"])
def _finish_scale_kernel(
    scale,
    current_count,
    next_count,
    overflow_count,
    scale_offsets,
    logical_count,
    status,
    required_capacity,
    ROW_CAPACITY: tl.constexpr,
):
    base = tl.load(scale_offsets + scale)
    count = tl.load(current_count)
    exact_next_count = tl.load(next_count) + tl.load(overflow_count)
    exact_stop = base + count
    stop = tl.minimum(exact_stop, ROW_CAPACITY)
    tl.store(scale_offsets + scale + 1, stop)
    tl.store(logical_count, stop)
    tl.atomic_or(
        status,
        1,
        mask=(exact_stop > ROW_CAPACITY) | (tl.load(overflow_count) > 0),
    )
    tl.atomic_max(required_capacity, exact_stop + exact_next_count)


@triton.jit(do_not_specialize=["scale"])
def _next_offsets_kernel(
    scale,
    counts,
    offsets,
    scale_offsets,
    scale_document_offsets,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    base = tl.load(scale_offsets + scale)
    count = tl.load(counts + document, mask=live, other=0)
    prefix = tl.cumsum(count, axis=0) - count
    total = tl.sum(count, axis=0)
    tl.store(offsets + document, prefix, mask=live)
    tl.store(
        scale_document_offsets + scale * (DOCUMENT_CAPACITY + 1) + document,
        base + prefix,
        mask=live,
    )
    first = document == 0
    tl.store(offsets + DOCUMENTS + document, total, mask=first)
    tl.store(
        scale_document_offsets
        + scale * (DOCUMENT_CAPACITY + 1)
        + DOCUMENTS
        + document,
        base + total,
        mask=first,
    )



__all__ = [
    "_finish_scale_kernel",
    "_next_offsets_kernel",
    "_select_publish_count_kernel",
]
