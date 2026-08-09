"""Counted Triton tree scheduler for discrete analytic sparse Haar rows."""

import torch
import triton
import triton.language as tl

from .analytic_field_program import (
    PackedAnalyticFieldOutputs,
    PackedAnalyticFieldQueries,
    PackedAnalyticSourceProgram,
    execute_packed_analytic_field,
)
from .analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedAnalyticTraversalWorkspace,
)
from . import analytic_field_triton as _analytic_field_cuda  # noqa: F401


SCAN_BLOCK = 1024


@triton.jit
def _initialize_metadata_kernel(
    image_sizes,
    levels,
    candidate_count,
    required_rows,
    required_work,
    status,
    scale_candidate_offsets,
    scale_document_offsets,
    scale_capacities,
    document_scale_counts,
    scale_valid_counts,
    field_geometry,
    coefficient_geometry,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    SCALES: tl.constexpr,
    CELLS: tl.constexpr,
    CHANNELS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    height = tl.load(image_sizes + document * 2, mask=live, other=0)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=0)
    level = tl.load(levels + document, mask=live, other=0)
    admitted = tl.minimum(level + 1, SCALES)
    tl.store(document_scale_counts + document, admitted, mask=live)
    tl.store(field_geometry + document * 5, height, mask=live)
    tl.store(field_geometry + document * 5 + 1, width, mask=live)
    tl.store(field_geometry + document * 5 + 2, level, mask=live)
    tl.store(field_geometry + document * 5 + 3, CELLS, mask=live)
    tl.store(field_geometry + document * 5 + 4, admitted, mask=live)
    tl.store(coefficient_geometry + document * 5, height, mask=live)
    tl.store(coefficient_geometry + document * 5 + 1, width, mask=live)
    tl.store(coefficient_geometry + document * 5 + 2, level, mask=live)
    tl.store(coefficient_geometry + document * 5 + 3, CELLS, mask=live)
    tl.store(coefficient_geometry + document * 5 + 4, CHANNELS, mask=live)
    root_capacity = tl.zeros(document.shape, tl.int64)
    for scale in range(SCALES):
        active = live & (scale < admitted)
        exponent = tl.where(scale <= 1, level, level - scale + 1)
        # Inactive scale slots still execute vector arithmetic.  Keep their
        # placeholder shift defined; ``active`` remains the sole admission
        # authority for the stored count and capacity.
        span = 1 << tl.maximum(exponent, 0)
        cells = ((height + span - 1) // span) * ((width + span - 1) // span)
        capacity = (cells + CELLS - 1) // CELLS
        capacity = tl.where(active, capacity, 0)
        tl.store(
            scale_capacities + document * SCALES + scale,
            capacity,
            mask=live,
        )
        scalar_count = cells * tl.where(scale == 0, CHANNELS, 3 * CHANNELS)
        tl.store(
            scale_valid_counts + scale * DOCUMENT_CAPACITY + document,
            tl.where(active, scalar_count, 0),
            mask=live,
        )
        if scale == 0:
            root_capacity = capacity
    root_prefix = tl.cumsum(root_capacity, axis=0) - root_capacity
    root_total = tl.sum(root_capacity, axis=0)
    tl.store(
        scale_document_offsets + document,
        root_prefix,
        mask=live,
    )
    tl.store(
        scale_document_offsets + DOCUMENTS,
        root_total,
        mask=document == 0,
    )
    tl.store(scale_candidate_offsets, 0, mask=document == 0)
    tl.store(scale_candidate_offsets + 1, root_total, mask=document == 0)
    tl.store(candidate_count, root_total, mask=document == 0)
    tl.store(required_rows, root_total, mask=document == 0)
    tl.store(required_work, 0, mask=document == 0)
    tl.store(status, 0, mask=document == 0)


@triton.jit
def _fill_roots_kernel(
    scale_document_offsets,
    scale_capacities,
    candidate_documents,
    candidate_scales,
    candidate_ordinals,
    candidate_parents,
    candidate_parent_slots,
    candidate_masks,
    candidate_keep,
    status,
    DOCUMENTS: tl.constexpr,
    SCALES: tl.constexpr,
    MAXIMUM_ROOT_ROWS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    ordinal = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    capacity = tl.load(scale_capacities + document * SCALES)
    output = tl.load(scale_document_offsets + document) + ordinal
    logical = (document < DOCUMENTS) & (ordinal < capacity)
    live = logical & (output < ROW_CAPACITY)
    tl.atomic_or(status, 1, mask=logical & ~live)
    tl.store(candidate_documents + output, document, mask=live)
    tl.store(candidate_scales + output, 0, mask=live)
    tl.store(candidate_ordinals + output, ordinal, mask=live)
    tl.store(candidate_parents + output, -1, mask=live)
    tl.store(candidate_parent_slots + output, 0, mask=live)
    tl.store(candidate_masks + output, 0, mask=live)
    tl.store(candidate_keep + output, False, mask=live)


@triton.jit
def _prepare_field_range_kernel(
    scale_candidate_offsets,
    row_start,
    row_count,
    SCALE: tl.constexpr,
):
    start = tl.load(scale_candidate_offsets + SCALE)
    stop = tl.load(scale_candidate_offsets + SCALE + 1)
    tl.store(row_start, start)
    tl.store(row_count, stop - start)


@triton.jit
def _count_children_kernel(
    scale_candidate_offsets,
    candidate_documents,
    candidate_ordinals,
    candidate_variation,
    document_rms,
    relative_epsilon,
    scale_capacities,
    scan_counts,
    SCALE: tl.constexpr,
    SCALES: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    local = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(scale_candidate_offsets + SCALE)
    stop = tl.load(scale_candidate_offsets + SCALE + 1)
    count = stop - start
    row = start + local
    live = (local < count) & (row < ROW_CAPACITY)
    document = tl.load(candidate_documents + row, mask=live, other=0)
    ordinal = tl.load(candidate_ordinals + row, mask=live, other=0)
    bound = tl.load(candidate_variation + row, mask=live, other=0.0)
    epsilon = (
        tl.load(document_rms + document, mask=live, other=0.0)
        * tl.load(relative_epsilon + document, mask=live, other=0.0)
    )
    child_capacity = tl.load(
        scale_capacities + document * SCALES + SCALE + 1,
        mask=live,
        other=0,
    )
    expandable = live & (bound > epsilon)
    child_count = tl.where(
        SCALE == 0,
        (ordinal < child_capacity).to(tl.int32),
        tl.minimum(tl.maximum(child_capacity - ordinal * 4, 0), 4).to(
            tl.int32
        ),
    )
    tl.store(scan_counts + local, tl.where(expandable, child_count, 0), mask=local < ROW_CAPACITY)


@triton.jit
def _scan_blocks_kernel(
    counts,
    prefixes,
    block_sums,
    logical_offsets,
    OFFSET_INDEX: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    logical_count = (
        tl.load(logical_offsets + OFFSET_INDEX + 1)
        - tl.load(logical_offsets + OFFSET_INDEX)
    )
    live = (index < CAPACITY) & (index < logical_count)
    value = tl.load(counts + index, mask=live, other=0).to(tl.int64)
    inclusive = tl.cumsum(value, axis=0)
    tl.store(prefixes + index, inclusive - value, mask=index < CAPACITY)
    tl.store(block_sums + tl.program_id(0), tl.sum(value, axis=0))


@triton.jit
def _scan_block_sums_kernel(
    block_sums,
    block_prefixes,
    total,
    BLOCK_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.arange(0, BLOCK)
    live = index < BLOCK_COUNT
    value = tl.load(block_sums + index, mask=live, other=0)
    inclusive = tl.cumsum(value, axis=0)
    tl.store(block_prefixes + index, inclusive - value, mask=live)
    tl.store(total, tl.sum(value, axis=0), mask=index == 0)


@triton.jit
def _emit_children_kernel(
    scale_candidate_offsets,
    scale_document_counts,
    scale_capacities,
    candidate_documents,
    candidate_scales,
    candidate_ordinals,
    candidate_parents,
    candidate_parent_slots,
    candidate_masks,
    candidate_keep,
    scan_counts,
    scan_prefixes,
    block_prefixes,
    candidate_count,
    required_rows,
    status,
    total_children,
    SCALE: tl.constexpr,
    SCALES: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    local = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(scale_candidate_offsets + SCALE)
    stop = tl.load(scale_candidate_offsets + SCALE + 1)
    parent_count = stop - start
    parent = start + local
    live = (local < parent_count) & (parent < ROW_CAPACITY)
    count = tl.load(scan_counts + local, mask=live, other=0)
    prefix = (
        tl.load(scan_prefixes + local, mask=live, other=0)
        + tl.load(block_prefixes + local // BLOCK, mask=live, other=0)
    )
    base = stop
    document = tl.load(candidate_documents + parent, mask=live, other=0)
    parent_ordinal = tl.load(candidate_ordinals + parent, mask=live, other=0)
    for slot in range(4):
        child_live = live & (slot < count)
        output = base + prefix + slot
        store_live = child_live & (output < ROW_CAPACITY)
        tl.atomic_or(status, 1, mask=child_live & ~store_live)
        ordinal = tl.where(SCALE == 0, parent_ordinal, parent_ordinal * 4 + slot)
        tl.store(candidate_documents + output, document, mask=store_live)
        tl.store(candidate_scales + output, SCALE + 1, mask=store_live)
        tl.store(candidate_ordinals + output, ordinal, mask=store_live)
        tl.store(candidate_parents + output, parent, mask=store_live)
        tl.store(candidate_parent_slots + output, slot, mask=store_live)
        tl.store(candidate_masks + output, 0, mask=store_live)
        tl.store(candidate_keep + output, False, mask=store_live)
        tl.atomic_add(
            scale_document_counts + (SCALE + 1) * DOCUMENT_CAPACITY + document,
            1,
            mask=store_live,
        )
    total = tl.load(total_children)
    tl.store(scale_candidate_offsets + SCALE + 2, base + total, mask=local == 0)
    tl.store(candidate_count, base + total, mask=local == 0)
    tl.atomic_max(required_rows, base + total, mask=local == 0)


@triton.jit
def _reset_document_counts_kernel(
    scale_document_counts,
    SCALE: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    tl.store(
        scale_document_counts + SCALE * DOCUMENT_CAPACITY + document,
        0,
        mask=document < DOCUMENT_CAPACITY,
    )


@triton.jit
def _document_offsets_kernel(
    scale_document_counts,
    scale_document_offsets,
    scale_candidate_offsets,
    SCALE: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    count = tl.load(
        scale_document_counts + SCALE * DOCUMENT_CAPACITY + document,
        mask=live,
        other=0,
    )
    prefix = tl.cumsum(count, axis=0) - count
    base = tl.load(scale_candidate_offsets + SCALE)
    tl.store(
        scale_document_offsets + SCALE * (DOCUMENT_CAPACITY + 1) + document,
        base + prefix,
        mask=live,
    )
    tl.store(
        scale_document_offsets + SCALE * (DOCUMENT_CAPACITY + 1) + DOCUMENTS,
        base + tl.sum(count, axis=0),
        mask=document == 0,
    )


@triton.jit
def _child_count(
    ordinal,
    bound,
    rms,
    relative_epsilon,
    child_capacity,
    live,
    SCALE: tl.constexpr,
):
    expandable = live & (bound > rms * relative_epsilon)
    capacity_count = tl.where(
        SCALE == 0,
        (ordinal < child_capacity).to(tl.int32),
        tl.minimum(tl.maximum(child_capacity - ordinal * 4, 0), 4).to(
            tl.int32
        ),
    )
    return tl.where(expandable, capacity_count, 0)


@triton.jit
def _count_children_by_document_kernel(
    scale_document_offsets,
    candidate_ordinals,
    candidate_variation,
    document_rms,
    relative_epsilon,
    scale_capacities,
    scale_document_counts,
    SCALE: tl.constexpr,
    SCALES: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    live_document = document < DOCUMENTS
    offset_base = SCALE * (DOCUMENT_CAPACITY + 1)
    start = tl.load(
        scale_document_offsets + offset_base + document,
        mask=live_document,
        other=0,
    )
    stop = tl.load(
        scale_document_offsets + offset_base + document + 1,
        mask=live_document,
        other=0,
    )
    child_capacity = tl.load(
        scale_capacities + document * SCALES + SCALE + 1,
        mask=live_document,
        other=0,
    )
    rms = tl.load(document_rms + document, mask=live_document, other=0.0)
    epsilon = tl.load(
        relative_epsilon + document, mask=live_document, other=0.0
    )
    cursor = tl.zeros((), tl.int64)
    total = tl.zeros((), tl.int64)
    while cursor < stop - start:
        parent = start + cursor + lane
        live = live_document & (parent < stop)
        ordinal = tl.load(candidate_ordinals + parent, mask=live, other=0)
        bound = tl.load(
            candidate_variation + parent, mask=live, other=0.0
        )
        counts = _child_count(
            ordinal,
            bound,
            rms,
            epsilon,
            child_capacity,
            live,
            SCALE,
        )
        total += tl.sum(counts.to(tl.int64), axis=0)
        cursor += BLOCK
    tl.store(
        scale_document_counts
        + (SCALE + 1) * DOCUMENT_CAPACITY
        + document,
        total,
        mask=live_document,
    )


@triton.jit
def _prefix_child_documents_kernel(
    scale_document_counts,
    scale_document_offsets,
    scale_candidate_offsets,
    candidate_count,
    required_rows,
    status,
    SCALE: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    count = tl.load(
        scale_document_counts
        + (SCALE + 1) * DOCUMENT_CAPACITY
        + document,
        mask=live,
        other=0,
    ).to(tl.int64)
    prefix = tl.cumsum(count, axis=0) - count
    total = tl.sum(count, axis=0)
    base = tl.load(scale_candidate_offsets + SCALE + 1)
    offset_base = (SCALE + 1) * (DOCUMENT_CAPACITY + 1)
    tl.store(
        scale_document_offsets + offset_base + document,
        base + prefix,
        mask=live,
    )
    tl.store(
        scale_document_offsets + offset_base + DOCUMENTS,
        base + total,
        mask=document == 0,
    )
    tl.store(
        scale_candidate_offsets + SCALE + 2,
        base + total,
        mask=document == 0,
    )
    tl.store(candidate_count, base + total, mask=document == 0)
    tl.atomic_max(required_rows, base + total, mask=document == 0)
    tl.atomic_or(
        status,
        1,
        mask=(document == 0) & (base + total > ROW_CAPACITY),
    )


@triton.jit
def _emit_children_by_document_kernel(
    scale_document_offsets,
    scale_capacities,
    candidate_documents,
    candidate_scales,
    candidate_ordinals,
    candidate_parents,
    candidate_parent_slots,
    candidate_masks,
    candidate_keep,
    candidate_variation,
    document_rms,
    relative_epsilon,
    SCALE: tl.constexpr,
    SCALES: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    live_document = document < DOCUMENTS
    parent_offset_base = SCALE * (DOCUMENT_CAPACITY + 1)
    child_offset_base = (SCALE + 1) * (DOCUMENT_CAPACITY + 1)
    start = tl.load(
        scale_document_offsets + parent_offset_base + document,
        mask=live_document,
        other=0,
    )
    stop = tl.load(
        scale_document_offsets + parent_offset_base + document + 1,
        mask=live_document,
        other=0,
    )
    output_base = tl.load(
        scale_document_offsets + child_offset_base + document,
        mask=live_document,
        other=0,
    )
    child_capacity = tl.load(
        scale_capacities + document * SCALES + SCALE + 1,
        mask=live_document,
        other=0,
    )
    rms = tl.load(document_rms + document, mask=live_document, other=0.0)
    epsilon = tl.load(
        relative_epsilon + document, mask=live_document, other=0.0
    )
    cursor = tl.zeros((), tl.int64)
    emitted = tl.zeros((), tl.int64)
    while cursor < stop - start:
        parent = start + cursor + lane
        live = live_document & (parent < stop)
        parent_ordinal = tl.load(
            candidate_ordinals + parent, mask=live, other=0
        )
        bound = tl.load(
            candidate_variation + parent, mask=live, other=0.0
        )
        count = _child_count(
            parent_ordinal,
            bound,
            rms,
            epsilon,
            child_capacity,
            live,
            SCALE,
        )
        prefix = tl.cumsum(count, axis=0) - count
        for slot in range(4):
            child_live = live & (slot < count)
            output = output_base + emitted + prefix + slot
            store_live = child_live & (output < ROW_CAPACITY)
            ordinal = tl.where(
                SCALE == 0,
                parent_ordinal,
                parent_ordinal * 4 + slot,
            )
            tl.store(candidate_documents + output, document, mask=store_live)
            tl.store(candidate_scales + output, SCALE + 1, mask=store_live)
            tl.store(candidate_ordinals + output, ordinal, mask=store_live)
            tl.store(candidate_parents + output, parent, mask=store_live)
            tl.store(candidate_parent_slots + output, slot, mask=store_live)
            tl.store(candidate_masks + output, 0, mask=store_live)
            tl.store(candidate_keep + output, False, mask=store_live)
        emitted += tl.sum(count.to(tl.int64), axis=0)
        cursor += BLOCK


@triton.jit
def _initialize_reverse_kernel(
    candidate_count,
    candidate_masks,
    candidate_keep,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(candidate_count)
    live = (row < count) & (row < ROW_CAPACITY)
    tl.store(candidate_masks + row, 0, mask=live)
    tl.store(candidate_keep + row, False, mask=live)


@triton.jit
def _retain_and_link_kernel(
    scale_candidate_offsets,
    candidate_significant,
    candidate_masks,
    candidate_keep,
    candidate_parents,
    candidate_parent_slots,
    SCALE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    local = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(scale_candidate_offsets + SCALE)
    stop = tl.load(scale_candidate_offsets + SCALE + 1)
    row = start + local
    live = (local < stop - start) & (row < ROW_CAPACITY)
    significant = tl.load(candidate_significant + row, mask=live, other=False)
    mask = tl.load(candidate_masks + row, mask=live, other=0)
    keep = live & ((SCALE == 0) | significant | (mask != 0))
    tl.store(candidate_keep + row, keep, mask=live)
    parent = tl.load(candidate_parents + row, mask=keep, other=-1)
    slot = tl.load(candidate_parent_slots + row, mask=keep, other=0)
    bit = tl.where(SCALE == 1, 1, 1 << slot)
    tl.atomic_or(candidate_masks + parent, bit, mask=keep & (parent >= 0))


@triton.jit
def _retain_and_link_by_document_kernel(
    scale_document_offsets,
    candidate_significant,
    candidate_masks,
    candidate_keep,
    candidate_parents,
    candidate_parent_slots,
    SCALE: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    live_document = document < DOCUMENTS
    offset_base = SCALE * (DOCUMENT_CAPACITY + 1)
    start = tl.load(
        scale_document_offsets + offset_base + document,
        mask=live_document,
        other=0,
    )
    stop = tl.load(
        scale_document_offsets + offset_base + document + 1,
        mask=live_document,
        other=0,
    )
    cursor = tl.zeros((), tl.int64)
    while cursor < stop - start:
        row = start + cursor + lane
        live = live_document & (row < stop)
        significant = tl.load(
            candidate_significant + row, mask=live, other=False
        )
        mask = tl.load(candidate_masks + row, mask=live, other=0)
        keep = live & ((SCALE == 0) | significant | (mask != 0))
        tl.store(candidate_keep + row, keep, mask=live)
        parent = tl.load(candidate_parents + row, mask=keep, other=-1)
        slot = tl.load(candidate_parent_slots + row, mask=keep, other=0)
        bit = tl.where(SCALE == 1, 1, 1 << slot)
        tl.atomic_or(candidate_masks + parent, bit, mask=keep & (parent >= 0))
        cursor += BLOCK


@triton.jit
def _keep_counts_kernel(
    candidate_count,
    candidate_keep,
    scan_counts,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(candidate_count)
    live = (row < count) & (row < ROW_CAPACITY)
    keep = tl.load(candidate_keep + row, mask=live, other=False)
    tl.store(scan_counts + row, keep.to(tl.int32), mask=row < ROW_CAPACITY)


@triton.jit
def _reset_final_metadata_kernel(
    scale_document_counts,
    scale_squared_sums,
    logical_row_count,
    status,
    SCALES: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = SCALES * DOCUMENT_CAPACITY
    live = index < count
    tl.store(scale_document_counts + index, 0, mask=live)
    tl.store(scale_squared_sums + index, 0.0, mask=live)
    tl.store(logical_row_count, 0, mask=index == 0)


@triton.jit
def _compact_kernel(
    candidate_count,
    candidate_values,
    candidate_documents,
    candidate_scales,
    candidate_ordinals,
    candidate_valid_counts,
    candidate_significant,
    candidate_masks,
    candidate_keep,
    scan_prefixes,
    block_prefixes,
    values,
    documents,
    scales,
    ordinals,
    valid_counts,
    significant,
    masks,
    scale_document_counts,
    scale_squared_sums,
    logical_row_count,
    SCALES: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(candidate_count)
    live = (row < count) & (row < ROW_CAPACITY)
    keep = tl.load(candidate_keep + row, mask=live, other=False)
    output = (
        tl.load(scan_prefixes + row, mask=live, other=0)
        + tl.load(block_prefixes + row // BLOCK, mask=live, other=0)
    )
    document = tl.load(candidate_documents + row, mask=keep, other=0)
    scale = tl.load(candidate_scales + row, mask=keep, other=0)
    valid = tl.load(candidate_valid_counts + row, mask=keep, other=0)
    tl.store(documents + output, document, mask=keep)
    tl.store(scales + output, scale, mask=keep)
    tl.store(
        ordinals + output,
        tl.load(candidate_ordinals + row, mask=keep, other=0),
        mask=keep,
    )
    tl.store(valid_counts + output, valid, mask=keep)
    tl.store(
        significant + output,
        tl.load(candidate_significant + row, mask=keep, other=False),
        mask=keep,
    )
    tl.store(
        masks + output,
        tl.load(candidate_masks + row, mask=keep, other=0),
        mask=keep,
    )
    square_sum = tl.zeros(row.shape, tl.float32)
    for column in range(ROW_WIDTH):
        value = tl.load(
            candidate_values + row * ROW_WIDTH + column,
            mask=keep & (column < valid),
            other=0.0,
        )
        tl.store(values + output * ROW_WIDTH + column, value, mask=keep)
        square_sum += value.to(tl.float32) * value.to(tl.float32)
    statistic = scale * DOCUMENT_CAPACITY + document
    tl.atomic_add(scale_document_counts + statistic, 1, mask=keep)
    tl.atomic_add(scale_squared_sums + statistic, square_sum, mask=keep)


@triton.jit
def _final_offsets_kernel(
    scale_document_counts,
    scale_offsets,
    scale_document_offsets,
    logical_row_count,
    SCALES: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    scale_base = tl.zeros(document.shape, tl.int64)
    for scale in range(SCALES):
        live = document < DOCUMENTS
        count = tl.load(
            scale_document_counts + scale * DOCUMENT_CAPACITY + document,
            mask=live,
            other=0,
        )
        prefix = tl.cumsum(count, axis=0) - count
        scale_total = tl.sum(count, axis=0)
        tl.store(scale_offsets + scale, scale_base, mask=document == 0)
        tl.store(
            scale_document_offsets + scale * (DOCUMENT_CAPACITY + 1) + document,
            scale_base + prefix,
            mask=live,
        )
        tl.store(
            scale_document_offsets + scale * (DOCUMENT_CAPACITY + 1) + DOCUMENTS,
            scale_base + scale_total,
            mask=document == 0,
        )
        scale_base += scale_total
    tl.store(scale_offsets + SCALES, scale_base, mask=document == 0)
    tl.store(logical_row_count, scale_base, mask=document == 0)


@triton.jit
def _count_retained_by_scale_document_kernel(
    candidate_scale_document_offsets,
    candidate_keep,
    scale_document_counts,
    SCALES: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    scale = program // DOCUMENTS
    document = program % DOCUMENTS
    live_program = scale < SCALES
    lane = tl.arange(0, BLOCK)
    offset_base = scale * (DOCUMENT_CAPACITY + 1)
    start = tl.load(
        candidate_scale_document_offsets + offset_base + document,
        mask=live_program,
        other=0,
    )
    stop = tl.load(
        candidate_scale_document_offsets + offset_base + document + 1,
        mask=live_program,
        other=0,
    )
    cursor = tl.zeros((), tl.int64)
    total = tl.zeros((), tl.int64)
    while cursor < stop - start:
        row = start + cursor + lane
        live = live_program & (row < stop)
        keep = tl.load(candidate_keep + row, mask=live, other=False)
        total += tl.sum(keep.to(tl.int64), axis=0)
        cursor += BLOCK
    tl.store(
        scale_document_counts + scale * DOCUMENT_CAPACITY + document,
        total,
        mask=live_program,
    )


@triton.jit
def _compact_by_scale_document_kernel(
    candidate_scale_document_offsets,
    output_scale_document_offsets,
    candidate_values,
    candidate_ordinals,
    candidate_valid_counts,
    candidate_significant,
    candidate_masks,
    candidate_keep,
    values,
    documents,
    scales,
    ordinals,
    valid_counts,
    significant,
    masks,
    scale_squared_sums,
    SCALES: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    scale = program // DOCUMENTS
    document = program % DOCUMENTS
    live_program = scale < SCALES
    lane = tl.arange(0, BLOCK)
    offset_base = scale * (DOCUMENT_CAPACITY + 1)
    start = tl.load(
        candidate_scale_document_offsets + offset_base + document,
        mask=live_program,
        other=0,
    )
    stop = tl.load(
        candidate_scale_document_offsets + offset_base + document + 1,
        mask=live_program,
        other=0,
    )
    output_base = tl.load(
        output_scale_document_offsets + offset_base + document,
        mask=live_program,
        other=0,
    )
    cursor = tl.zeros((), tl.int64)
    emitted = tl.zeros((), tl.int64)
    square_total = tl.zeros((), tl.float32)
    while cursor < stop - start:
        row = start + cursor + lane
        live = live_program & (row < stop)
        keep = tl.load(candidate_keep + row, mask=live, other=False)
        prefix = tl.cumsum(keep.to(tl.int32), axis=0) - keep.to(tl.int32)
        output = output_base + emitted + prefix
        valid = tl.load(
            candidate_valid_counts + row, mask=keep, other=0
        )
        tl.store(documents + output, document, mask=keep)
        tl.store(scales + output, scale, mask=keep)
        tl.store(
            ordinals + output,
            tl.load(candidate_ordinals + row, mask=keep, other=0),
            mask=keep,
        )
        tl.store(valid_counts + output, valid, mask=keep)
        tl.store(
            significant + output,
            tl.load(candidate_significant + row, mask=keep, other=False),
            mask=keep,
        )
        tl.store(
            masks + output,
            tl.load(candidate_masks + row, mask=keep, other=0),
            mask=keep,
        )
        lane_square = tl.zeros(lane.shape, tl.float32)
        for column in range(ROW_WIDTH):
            value = tl.load(
                candidate_values + row * ROW_WIDTH + column,
                mask=keep & (column < valid),
                other=0.0,
            )
            tl.store(
                values + output * ROW_WIDTH + column, value, mask=keep
            )
            lane_square += value.to(tl.float32) * value.to(tl.float32)
        square_total += tl.sum(tl.where(keep, lane_square, 0.0), axis=0)
        emitted += tl.sum(keep.to(tl.int64), axis=0)
        cursor += BLOCK
    tl.store(
        scale_squared_sums + scale * DOCUMENT_CAPACITY + document,
        square_total,
        mask=live_program,
    )


def _scan_counts(
    workspace: PackedAnalyticTraversalWorkspace,
    logical_offsets: torch.Tensor,
    offset_index: int,
) -> torch.Tensor:
    block_count = workspace.scan_block_sums.shape[0]
    _scan_blocks_kernel[(block_count,)](
        workspace.scan_counts,
        workspace.scan_prefixes,
        workspace.scan_block_sums,
        logical_offsets,
        OFFSET_INDEX=offset_index,
        CAPACITY=workspace.row_capacity,
        BLOCK=SCAN_BLOCK,
    )
    scan_block = triton.next_power_of_2(block_count)
    _scan_block_sums_kernel[(1,)](
        workspace.scan_block_sums,
        workspace.scan_block_prefixes,
        workspace.field_row_count,
        BLOCK_COUNT=block_count,
        BLOCK=scan_block,
    )
    return workspace.field_row_count


def _field_outputs(
    workspace: PackedAnalyticTraversalWorkspace,
) -> PackedAnalyticFieldOutputs:
    return PackedAnalyticFieldOutputs(
        row_values=workspace.candidate_values,
        row_valid_counts=workspace.candidate_valid_counts,
        row_significant=workspace.candidate_significant,
        row_variation_upper_bounds=workspace.candidate_variation_bounds,
        document_rms=workspace.document_rms,
        document_square_sums=workspace.document_square_sums,
        work_count=workspace.field_work_count,
        required_work_capacity=workspace.required_work_capacity,
        status=workspace.status,
        work_row_indices=workspace.work_row_indices,
        work_cell_indices=workspace.work_cell_indices,
        work_slots=workspace.work_slots,
        work_depths=workspace.work_depths,
        work_tops=workspace.work_tops,
        work_lefts=workspace.work_lefts,
        work_sizes=workspace.work_sizes,
        work_first_children=workspace.work_first_children,
        work_classes=workspace.work_classes,
        work_sums=workspace.work_sums,
        work_square_sums=workspace.work_square_sums,
        root_work_indices=workspace.root_work_indices,
    )


def execute_sparse_haar_traversal(
    geometry: PackedAnalyticFieldGeometry,
    source_program: PackedAnalyticSourceProgram,
    workspace: PackedAnalyticTraversalWorkspace,
) -> None:
    """Launch one fixed counted traversal; no host reads logical queue state."""

    documents = geometry.image_sizes.shape[0]
    scales = geometry.maximum_scale_count
    document_block = triton.next_power_of_2(workspace.document_capacity)
    row_block = 128
    scan_block_count = workspace.scan_block_sums.shape[0]
    _initialize_metadata_kernel[(1,)](
        geometry.image_sizes,
        geometry.levels,
        workspace.candidate_count,
        workspace.required_row_capacity,
        workspace.required_work_capacity,
        workspace.status,
        workspace.scale_candidate_offsets,
        workspace.candidate_scale_document_offsets,
        workspace.scale_capacities,
        workspace.document_scale_counts,
        workspace.ground_truth_scale_valid_counts,
        workspace.field_geometry,
        workspace.coefficient_layout_geometry,
        DOCUMENTS=documents,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        SCALES=scales,
        CELLS=geometry.cells_per_brick,
        CHANNELS=geometry.channels,
        BLOCK=document_block,
    )
    _fill_roots_kernel[
        (documents, triton.cdiv(geometry.maximum_root_row_count, row_block))
    ](
        workspace.candidate_scale_document_offsets,
        workspace.scale_capacities,
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_ordinals,
        workspace.candidate_parent_indices,
        workspace.candidate_parent_slots,
        workspace.candidate_successor_masks,
        workspace.candidate_keep,
        workspace.status,
        DOCUMENTS=documents,
        SCALES=scales,
        MAXIMUM_ROOT_ROWS=geometry.maximum_root_row_count,
        ROW_CAPACITY=workspace.row_capacity,
        BLOCK=row_block,
    )
    outputs = _field_outputs(workspace)
    for scale in range(scales):
        execute_packed_analytic_field(
            source_program,
            PackedAnalyticFieldQueries(
                row_offsets=workspace.scale_candidate_offsets,
                scale_index=scale,
                row_document_ids=workspace.candidate_document_ids,
                row_scale_ids=workspace.candidate_scale_ids,
                row_ordinals=workspace.candidate_ordinals,
                row_bounds=workspace.candidate_parent_indices,
                row_spans=workspace.candidate_parent_indices,
                image_sizes=geometry.image_sizes,
                levels=geometry.levels,
                relative_epsilon=geometry.relative_epsilon,
            ),
            outputs,
            maximum_morton_bit_count=geometry.maximum_morton_bit_count,
            maximum_field_depth=(
                geometry.maximum_field_depth
                if scale == 0
                else max(geometry.maximum_field_depth - scale, 0)
            ),
        )
        if scale + 1 == scales:
            continue
        _count_children_by_document_kernel[(documents,)](
            workspace.candidate_scale_document_offsets,
            workspace.candidate_ordinals,
            workspace.candidate_variation_bounds,
            workspace.document_rms,
            geometry.relative_epsilon,
            workspace.scale_capacities,
            workspace.scale_document_counts,
            SCALE=scale,
            SCALES=scales,
            DOCUMENTS=documents,
            DOCUMENT_CAPACITY=workspace.document_capacity,
            BLOCK=128,
        )
        _prefix_child_documents_kernel[(1,)](
            workspace.scale_document_counts,
            workspace.candidate_scale_document_offsets,
            workspace.scale_candidate_offsets,
            workspace.candidate_count,
            workspace.required_row_capacity,
            workspace.status,
            SCALE=scale,
            DOCUMENTS=documents,
            DOCUMENT_CAPACITY=workspace.document_capacity,
            ROW_CAPACITY=workspace.row_capacity,
            BLOCK=document_block,
        )
        _emit_children_by_document_kernel[(documents,)](
            workspace.candidate_scale_document_offsets,
            workspace.scale_capacities,
            workspace.candidate_document_ids,
            workspace.candidate_scale_ids,
            workspace.candidate_ordinals,
            workspace.candidate_parent_indices,
            workspace.candidate_parent_slots,
            workspace.candidate_successor_masks,
            workspace.candidate_keep,
            workspace.candidate_variation_bounds,
            workspace.document_rms,
            geometry.relative_epsilon,
            SCALE=scale,
            SCALES=scales,
            DOCUMENTS=documents,
            DOCUMENT_CAPACITY=workspace.document_capacity,
            ROW_CAPACITY=workspace.row_capacity,
            BLOCK=128,
        )
    for scale in reversed(range(scales)):
        _retain_and_link_by_document_kernel[(documents,)](
            workspace.candidate_scale_document_offsets,
            workspace.candidate_significant,
            workspace.candidate_successor_masks,
            workspace.candidate_keep,
            workspace.candidate_parent_indices,
            workspace.candidate_parent_slots,
            SCALE=scale,
            DOCUMENTS=documents,
            DOCUMENT_CAPACITY=workspace.document_capacity,
            BLOCK=128,
        )
    _count_retained_by_scale_document_kernel[(scales * documents,)](
        workspace.candidate_scale_document_offsets,
        workspace.candidate_keep,
        workspace.scale_document_counts,
        SCALES=scales,
        DOCUMENTS=documents,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        BLOCK=128,
    )
    _final_offsets_kernel[(1,)](
        workspace.scale_document_counts,
        workspace.scale_offsets,
        workspace.scale_document_offsets,
        workspace.logical_row_count,
        SCALES=scales,
        DOCUMENTS=documents,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        BLOCK=document_block,
    )
    _compact_by_scale_document_kernel[(scales * documents,)](
        workspace.candidate_scale_document_offsets,
        workspace.scale_document_offsets,
        workspace.candidate_values,
        workspace.candidate_ordinals,
        workspace.candidate_valid_counts,
        workspace.candidate_significant,
        workspace.candidate_successor_masks,
        workspace.candidate_keep,
        workspace.values,
        workspace.document_ids,
        workspace.scale_ids,
        workspace.ordinals,
        workspace.valid_counts,
        workspace.significant,
        workspace.successor_masks,
        workspace.ground_truth_scale_squared_sums,
        SCALES=scales,
        DOCUMENTS=documents,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        ROW_WIDTH=workspace.values.shape[1],
        BLOCK=128,
    )
    del scan_block_count


__all__ = ["execute_sparse_haar_traversal"]
