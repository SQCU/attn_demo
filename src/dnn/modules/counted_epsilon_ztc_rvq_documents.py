"""Counted sparse epsilon-ZTC document indexing."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
    _rvq_program_count,
)

@triton.jit
def _bound_document_offsets_kernel(
    source_offsets,
    logical_row_count,
    destination_offsets,
    DOCUMENTS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    index_start = tl.program_id(0) * BLOCK
    index_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while index_start <= DOCUMENTS:
        indices = index_start + lanes
        live = indices <= DOCUMENTS
        offsets = tl.load(source_offsets + indices, mask=live, other=0)
        offsets = tl.maximum(0, tl.minimum(offsets, terminal))
        tl.store(destination_offsets + indices, offsets, mask=live)
        index_start += index_step


@triton.jit
def _document_ids_kernel(
    document_offsets,
    logical_row_count,
    document_ids,
    DOCUMENTS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        lower = tl.zeros(rows.shape, tl.int64)
        upper = DOCUMENTS + tl.zeros(rows.shape, tl.int64)
        for _ in range(SEARCH_STEPS):
            middle = (lower + upper) // 2
            probe = middle < upper
            stop = tl.load(
                document_offsets + middle + 1,
                mask=live & probe,
                other=terminal,
            )
            before_stop = rows < stop
            upper = tl.where(live & probe & before_stop, middle, upper)
            lower = tl.where(live & probe & ~before_stop, middle + 1, lower)
        tl.store(document_ids + rows, lower, mask=live)
        row_start += row_step


def prepare_counted_epsilon_ztc_documents(
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
    document_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Publish bounded offsets and row document IDs without expansion."""

    document_count = document_offsets.shape[0] - 1
    if document_count > workspace.document_capacity:
        raise ValueError(
            "epsilon-ZTC RVQ document count exceeds workspace capacity"
        )
    _bound_document_offsets_kernel[
        (_rvq_program_count(document_count + 1, 128),)
    ](
        document_offsets,
        logical_row_count,
        workspace.document_offsets,
        DOCUMENTS=document_count,
        ROW_CAPACITY=workspace.row_capacity,
        BLOCK=128,
    )
    _document_ids_kernel[
        (_rvq_program_count(workspace.row_capacity, 128),)
    ](
        workspace.document_offsets,
        logical_row_count,
        workspace.document_ids,
        DOCUMENTS=document_count,
        ROW_CAPACITY=workspace.row_capacity,
        SEARCH_STEPS=max(1, document_count.bit_length()),
        BLOCK=128,
    )
    return (
        workspace.document_offsets[: document_count + 1],
        workspace.document_ids,
    )



__all__ = ["prepare_counted_epsilon_ztc_documents"]
