"""Stable CUDA compaction for one exact sparse-tree frontier.

The dispatcher operation returns a fixed-capacity prefix plus a device row
count.  Its storage is therefore CUDA-graph capturable and remains only a
constant factor of the current sparse frontier.  Callers that require an exact
PyTorch shape may synchronize the one-element count and slice the prefix at
the outer sparse-topology boundary.
"""

from __future__ import annotations

import torch
from dc_attention.sparse_tree_compaction_sm120 import (
    stable_sparse_successor_capacity as _native_successor_capacity,
)


@torch.library.custom_op(
    "attn_demo::stable_sparse_successor_capacity",
    mutates_args=(),
    device_types="cuda",
)
def stable_sparse_successor_capacity(
    ordinals: torch.Tensor,
    document_ids: torch.Tensor,
    document_row_counts: torch.Tensor,
    active_row_count: torch.Tensor,
    successor_masks: torch.Tensor,
    root: bool,
    output_capacity: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Return stable child prefixes, per-document counts, and device length."""

    return _native_successor_capacity(
        ordinals,
        document_ids,
        document_row_counts,
        active_row_count,
        successor_masks,
        root=root,
        output_capacity=output_capacity,
    )


@stable_sparse_successor_capacity.register_fake
def _stable_sparse_successor_capacity_fake(
    ordinals: torch.Tensor,
    document_ids: torch.Tensor,
    document_row_counts: torch.Tensor,
    active_row_count: torch.Tensor,
    successor_masks: torch.Tensor,
    root: bool,
    output_capacity: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    del document_ids, active_row_count, successor_masks, root
    return (
        ordinals.new_empty(output_capacity),
        ordinals.new_empty(output_capacity),
        document_row_counts.new_empty(document_row_counts.shape),
        ordinals.new_empty(1),
        ordinals.new_empty(1),
    )


__all__ = ["stable_sparse_successor_capacity"]
