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
    if torch.compiler.is_compiling():
        # Compile-visible path: the kernels write fresh tensors instead of
        # the caller-owned workspace arenas, so no user-defined kernel
        # mutates a graph input.  The bounded offsets cover exactly
        # ``document_count + 1`` entries (every one written); document IDs
        # cover the full row capacity but only live rows are written, so
        # zeros keep the tail defined.  The arenas are still published
        # below (see the ``copy_`` after the kernels) because downstream
        # readers such as ``counted_epsilon_ztc_document_moments`` and the
        # sparse multi-LoD model read ``workspace.document_offsets`` /
        # ``workspace.document_ids`` directly rather than the returned
        # tensors; without that publication they would observe stale arena
        # contents under compile.
        device = logical_row_count.device
        bounded_offsets = torch.empty(
            document_count + 1, dtype=torch.int64, device=device
        )
        document_ids = torch.zeros(
            workspace.row_capacity, dtype=torch.int64, device=device
        )
    else:
        bounded_offsets = workspace.document_offsets
        document_ids = workspace.document_ids
    _bound_document_offsets_kernel[
        (_rvq_program_count(document_count + 1, 128),)
    ](
        document_offsets,
        logical_row_count,
        bounded_offsets,
        DOCUMENTS=document_count,
        ROW_CAPACITY=workspace.row_capacity,
        BLOCK=128,
    )
    _document_ids_kernel[
        (_rvq_program_count(workspace.row_capacity, 128),)
    ](
        bounded_offsets,
        logical_row_count,
        document_ids,
        DOCUMENTS=document_count,
        ROW_CAPACITY=workspace.row_capacity,
        SEARCH_STEPS=max(1, document_count.bit_length()),
        BLOCK=128,
    )
    if torch.compiler.is_compiling():
        # Publish the fresh results into the caller-owned arenas through
        # plain functionalizable copies (not kernel side effects), so every
        # reader of ``workspace.document_offsets`` / ``workspace.document_ids``
        # inside or after the compiled region sees exactly what the eager
        # path leaves there.  In eager the kernels already wrote the arenas.
        workspace.document_offsets[: document_count + 1].copy_(bounded_offsets)
        workspace.document_ids.copy_(document_ids)
    return (
        bounded_offsets[: document_count + 1],
        document_ids,
    )



__all__ = ["prepare_counted_epsilon_ztc_documents"]
