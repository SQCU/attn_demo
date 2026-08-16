"""Parallel sequence-layout kernels for finalized counted routes."""

from __future__ import annotations

import triton
import triton.language as tl

@triton.jit
def _final_layout_kernel(
    route_documents,
    route_scales,
    route_ordinals,
    logical_count,
    scale_document_offsets,
    document_scale_prefixes,
    content_document_offsets,
    source_to_sequence,
    sequence_scale_ids,
    sequence_ordinals,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    terminal = tl.minimum(tl.load(logical_count), ROW_CAPACITY)
    row = start + tl.arange(0, BLOCK)
    live = row < terminal
    document = tl.load(route_documents + row, mask=live, other=0)
    scale = tl.load(route_scales + row, mask=live, other=0)
    ordinal = tl.load(route_ordinals + row, mask=live, other=0)
    local = row - tl.load(
        scale_document_offsets
        + scale * (DOCUMENT_CAPACITY + 1)
        + document,
        mask=live,
        other=0,
    )
    preceding = tl.load(
        document_scale_prefixes + scale * DOCUMENT_CAPACITY + document,
        mask=live,
        other=0,
    )
    sequence = tl.load(
        content_document_offsets + document, mask=live, other=0
    ) + preceding + local
    tl.store(source_to_sequence + row, sequence, mask=live)
    tl.store(sequence_scale_ids + sequence, scale, mask=live)
    tl.store(sequence_ordinals + sequence, ordinal, mask=live)


@triton.jit(do_not_specialize=["scale_count"])
def _document_scale_prefixes_kernel(
    scale_count,
    scale_document_offsets,
    document_scale_prefixes,
    document_counts,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    scale = tl.arange(0, SCALE_BLOCK)
    live = (document < DOCUMENTS) & (scale < scale_count)
    start = tl.load(
        scale_document_offsets
        + scale * (DOCUMENT_CAPACITY + 1)
        + document,
        mask=live,
        other=0,
    )
    stop = tl.load(
        scale_document_offsets
        + scale * (DOCUMENT_CAPACITY + 1)
        + document
        + 1,
        mask=live,
        other=0,
    )
    count = stop - start
    prefix = tl.cumsum(count, axis=0) - count
    tl.store(
        document_scale_prefixes + scale * DOCUMENT_CAPACITY + document,
        prefix,
        mask=live,
    )
    tl.store(document_counts + document, tl.sum(count, axis=0), mask=document < DOCUMENTS)


@triton.jit
def _document_offsets_kernel(
    document_counts,
    content_document_offsets,
    DOCUMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    count = tl.load(document_counts + document, mask=live, other=0)
    prefix = tl.cumsum(count, axis=0) - count
    tl.store(content_document_offsets + document, prefix, mask=live)
    tl.store(
        content_document_offsets + DOCUMENTS + document,
        tl.sum(count, axis=0),
        mask=document == 0,
    )



__all__ = [
    "_document_offsets_kernel",
    "_document_scale_prefixes_kernel",
    "_final_layout_kernel",
]
