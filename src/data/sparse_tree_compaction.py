"""Stable CUDA compaction for one exact sparse-tree frontier.

The dispatcher operation returns a fixed-capacity prefix plus a device row
count.  Its storage is therefore CUDA-graph capturable and remains only a
constant factor of the current sparse frontier.  Callers that require an exact
PyTorch shape may synchronize the one-element count and slice the prefix at
the outer sparse-topology boundary.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _successor_counts_kernel(
    masks,
    counts,
    row_count,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = row < row_count
    value = tl.load(masks + row, mask=active, other=0).to(tl.int32)
    count = (
        (value & 1)
        + ((value >> 1) & 1)
        + ((value >> 2) & 1)
        + ((value >> 3) & 1)
    )
    tl.store(counts + row, count.to(tl.int64), mask=active)


@triton.jit
def _scatter_successors_kernel(
    ordinals,
    document_ids,
    masks,
    inclusive_counts,
    next_ordinals,
    next_document_ids,
    row_count,
    ROOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    parent = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = parent < row_count
    value = tl.load(masks + parent, mask=active, other=0).to(tl.int32)
    ordinal = tl.load(ordinals + parent, mask=active, other=0).to(tl.int64)
    document = tl.load(
        document_ids + parent,
        mask=active,
        other=0,
    ).to(tl.int64)
    start = tl.load(
        inclusive_counts + parent - 1,
        mask=active & (parent > 0),
        other=0,
    ).to(tl.int64)
    if ROOT:
        live = active & ((value & 1) != 0)
        tl.store(next_ordinals + start, ordinal, mask=live)
        tl.store(next_document_ids + start, document, mask=live)
    else:
        rank = tl.zeros((BLOCK,), dtype=tl.int64)
        for slot in tl.static_range(0, 4):
            live = active & ((value & (1 << slot)) != 0)
            output = start + rank
            tl.store(next_ordinals + output, ordinal * 4 + slot, mask=live)
            tl.store(next_document_ids + output, document, mask=live)
            rank += live.to(tl.int64)


@torch.library.custom_op(
    "attn_demo::stable_sparse_successor_capacity",
    mutates_args=(),
    device_types="cuda",
)
def stable_sparse_successor_capacity(
    ordinals: torch.Tensor,
    document_ids: torch.Tensor,
    document_row_counts: torch.Tensor,
    successor_masks: torch.Tensor,
    root: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Return stable child prefixes, per-document counts, and device length."""

    row_count = ordinals.shape[0]
    capacity = row_count if root else row_count * 4
    next_ordinals = torch.empty(
        capacity,
        dtype=torch.int64,
        device=ordinals.device,
    )
    next_document_ids = torch.empty_like(next_ordinals)
    if row_count == 0:
        return (
            next_ordinals,
            next_document_ids,
            torch.zeros_like(document_row_counts),
            torch.zeros(1, dtype=torch.int64, device=ordinals.device),
        )
    children_per_parent = torch.empty_like(ordinals, dtype=torch.int64)
    block = 256
    _successor_counts_kernel[(triton.cdiv(row_count, block),)](
        successor_masks,
        children_per_parent,
        row_count,
        BLOCK=block,
        num_warps=4,
    )
    inclusive_counts = children_per_parent.cumsum(0)
    _scatter_successors_kernel[(triton.cdiv(row_count, block),)](
        ordinals,
        document_ids,
        successor_masks,
        inclusive_counts,
        next_ordinals,
        next_document_ids,
        row_count,
        ROOT=root,
        BLOCK=block,
        num_warps=4,
    )
    next_document_counts = torch.zeros_like(document_row_counts).index_add(
        0,
        document_ids,
        children_per_parent,
    )
    return (
        next_ordinals,
        next_document_ids,
        next_document_counts,
        inclusive_counts[-1:].clone(),
    )


@stable_sparse_successor_capacity.register_fake
def _stable_sparse_successor_capacity_fake(
    ordinals: torch.Tensor,
    document_ids: torch.Tensor,
    document_row_counts: torch.Tensor,
    successor_masks: torch.Tensor,
    root: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    del document_ids, successor_masks
    capacity = ordinals.shape[0] if root else ordinals.shape[0] * 4
    return (
        ordinals.new_empty(capacity),
        ordinals.new_empty(capacity),
        document_row_counts.new_empty(document_row_counts.shape),
        ordinals.new_empty(1),
    )


__all__ = ["stable_sparse_successor_capacity"]
