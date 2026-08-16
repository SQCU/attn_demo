"""Address and root primitives for counted route supervision."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _invert_source_to_sequence_kernel(
    source_to_sequence,
    logical_count,
    sequence_to_source,
    CARRIER_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    source = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    terminal = tl.minimum(tl.load(logical_count), CARRIER_CAPACITY)
    live = source < terminal
    sequence = tl.load(source_to_sequence + source, mask=live, other=0)
    tl.store(
        sequence_to_source + sequence,
        source,
        mask=live & (sequence < terminal),
    )

@triton.jit(do_not_specialize=["scale_count"])
def _initialize_kernel(
    scale_count,
    field_geometry,
    current_count,
    current_document_offsets,
    root_capacities,
    scale_offsets,
    scale_document_offsets,
    next_document_counts,
    status,
    required_capacity,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.arange(0, BLOCK)
    document_live = index < DOCUMENTS
    height = tl.load(field_geometry + index * 5, mask=document_live, other=0)
    width = tl.load(field_geometry + index * 5 + 1, mask=document_live, other=0)
    level = tl.load(field_geometry + index * 5 + 2, mask=document_live, other=0)
    cells_per_brick = tl.load(
        field_geometry + index * 5 + 3, mask=document_live, other=1
    )
    span = 1 << tl.maximum(level, 0)
    cells = ((height + span - 1) // span) * ((width + span - 1) // span)
    counts = tl.where(
        document_live,
        (cells + cells_per_brick - 1) // cells_per_brick,
        0,
    )
    prefixes = tl.cumsum(counts, axis=0) - counts
    total = tl.sum(counts, axis=0)
    tl.store(current_document_offsets + index, prefixes, mask=document_live)
    tl.store(root_capacities + index, counts, mask=document_live)
    tl.store(scale_document_offsets + index, prefixes, mask=document_live)
    tl.store(next_document_counts + index, 0, mask=document_live)
    first = index == 0
    tl.store(
        current_document_offsets + DOCUMENTS + index,
        total,
        mask=first,
    )
    tl.store(
        scale_document_offsets + DOCUMENTS + index,
        total,
        mask=first,
    )
    tl.store(scale_offsets + index, 0, mask=index <= scale_count)
    tl.store(current_count, total)
    tl.store(status, 0)
    tl.store(required_capacity, total)


@triton.jit
def _fill_roots_kernel(
    current_document_offsets,
    current_count,
    current_documents,
    current_ordinals,
    status,
    DOCUMENTS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start_row = tl.program_id(0) * BLOCK
    exact = tl.load(current_count)
    terminal = tl.minimum(exact, ROW_CAPACITY)
    row = start_row + tl.arange(0, BLOCK)
    live = row < terminal
    lower = tl.zeros(row.shape, tl.int64)
    upper = DOCUMENTS + tl.zeros(row.shape, tl.int64)
    for _ in range(SEARCH_STEPS):
        middle = (lower + upper) // 2
        stop = tl.load(
            current_document_offsets + middle + 1,
            mask=live & (middle < upper),
            other=0,
        )
        before_stop = row < stop
        upper = tl.where(live & (middle < upper) & before_stop, middle, upper)
        lower = tl.where(
            live & (middle < upper) & ~before_stop,
            middle + 1,
            lower,
        )
    document = lower
    document_start = tl.load(
        current_document_offsets + document, mask=live, other=0
    )
    tl.store(current_documents + row, document, mask=live)
    tl.store(current_ordinals + row, row - document_start, mask=live)
    tl.atomic_or(
        status,
        1,
        mask=(tl.program_id(0) == 0) & (exact > ROW_CAPACITY),
    )


@triton.jit
def _locate_target(
    document,
    scale,
    ordinal,
    target_documents,
    target_scales,
    target_ordinals,
    target_count,
    TARGET_CAPACITY,
    SEARCH_STEPS: tl.constexpr,
):
    lower = tl.zeros(document.shape, tl.int64)
    upper = target_count + tl.zeros(document.shape, tl.int64)
    for _ in range(SEARCH_STEPS):
        middle = (lower + upper) // 2
        probe = middle < upper
        bounded = tl.minimum(middle, TARGET_CAPACITY - 1)
        probe_scale = tl.load(target_scales + bounded, mask=probe, other=0)
        probe_document = tl.load(
            target_documents + bounded, mask=probe, other=0
        )
        probe_ordinal = tl.load(target_ordinals + bounded, mask=probe, other=0)
        before = (probe_scale < scale) | (
            (probe_scale == scale)
            & (
                (probe_document < document)
                | ((probe_document == document) & (probe_ordinal < ordinal))
            )
        )
        lower = tl.where(probe & before, middle + 1, lower)
        upper = tl.where(probe & ~before, middle, upper)
    bounded = tl.minimum(lower, TARGET_CAPACITY - 1)
    probe_scale = tl.load(target_scales + bounded, mask=lower < target_count, other=-1)
    probe_document = tl.load(
        target_documents + bounded, mask=lower < target_count, other=-1
    )
    probe_ordinal = tl.load(
        target_ordinals + bounded, mask=lower < target_count, other=-1
    )
    present = (
        (lower < target_count)
        & (probe_scale == scale)
        & (probe_document == document)
        & (probe_ordinal == ordinal)
    )
    return bounded, present



__all__ = [
    "_fill_roots_kernel",
    "_initialize_kernel",
    "_invert_source_to_sequence_kernel",
    "_locate_target",
]
