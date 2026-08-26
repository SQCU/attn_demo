"""Counted keyed coefficient arenas and stable segmented reduction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from dc_attention.sparse_keyed_segmented_reduce import (
    sparse_keyed_segmented_reduce,
    sparse_keyed_segmented_reduction_workspace,
)

if TYPE_CHECKING:
    from .analytic_sparse_haar import PackedSparseHaarWorkspace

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
    do_not_specialize=["capacity"],
    do_not_specialize_on_alignment=["capacity"],
)
def _initialize_sparse_keyed_addresses_kernel(
    document_ids,
    scale_ids,
    ordinals,
    logical_count,
    capacity,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = row < capacity
    sentinel = tl.full(row.shape, 0x7FFFFFFFFFFFFFFF, tl.int64)
    tl.store(document_ids + row, sentinel, mask=live)
    tl.store(scale_ids + row, sentinel, mask=live)
    tl.store(ordinals + row, sentinel, mask=live)
    if tl.program_id(0) == 0:
        tl.store(logical_count, 0)


@triton.jit
def _require_reduced_row_capacity_kernel(
    logical_count,
    required_capacity,
    status,
    output_capacity,
):
    required = tl.load(logical_count)
    tl.atomic_max(required_capacity, required)
    tl.atomic_or(status, 16, mask=required > output_capacity)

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


def initialize_sparse_keyed_addresses(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    logical_count: torch.Tensor,
) -> None:
    """Reset counted keys when the producer defines every live value row."""

    capacity = document_ids.shape[0]
    _initialize_sparse_keyed_addresses_kernel[
        (triton.cdiv(capacity, 128),)
    ](
        document_ids,
        scale_ids,
        ordinals,
        logical_count,
        capacity,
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
    required_capacity: torch.Tensor,
    status: torch.Tensor,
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
    _require_reduced_row_capacity_kernel[(1,)](
        output_logical_count,
        required_capacity,
        status,
        output_document_ids.shape[0],
    )


def reduce_sparse_haar_candidate_values_out(
    workspace: PackedSparseHaarWorkspace,
) -> None:
    """Reduce sparse value contributions into the workspace candidate relation."""

    stable_reduce_sparse_keyed_sums(
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_ordinals,
        workspace.candidate_values,
        workspace.candidate_count,
        workspace.radix_workspace,
        workspace.required_row_capacity,
        workspace.status,
    )

__all__ = [
    "initialize_sparse_keyed_addresses",
    "initialize_sparse_keyed_rows",
    "reduce_sparse_haar_candidate_values_out",
    "sparse_keyed_segmented_reduction_workspace",
    "stable_reduce_sparse_keyed_sums",
]

