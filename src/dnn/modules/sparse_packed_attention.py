"""Linear-storage causal attention geometry for packed sparse documents."""

from typing import NamedTuple

import torch
from torch.nn.attention.flex_attention import BlockMask
from dc_attention import (
    create_packed_batch_block_mask,
    lower_block_mask_to_csr,
)


class SparseAttentionBandTensors(NamedTuple):
    """Exact O(K) operands for one packed local-causal BlockMask."""

    document_ids: torch.Tensor
    candidate_counts: torch.Tensor
    candidate_indices: torch.Tensor
    query_counts: torch.Tensor
    query_indices: torch.Tensor


def _sparse_packed_local_causal_block_tensor_program(
    document_offsets: torch.Tensor,
    document_ids: torch.Tensor,
    positions: torch.Tensor,
    local_window: int,
    block_size: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Fuse linear attention-band metadata into a bounded kernel program."""

    row_count = document_ids.shape[0]
    block_count = -(-row_count // block_size)
    query_blocks = torch.arange(
        block_count,
        dtype=torch.int64,
        device=document_ids.device,
    )
    query_starts = query_blocks * block_size
    query_start_positions = positions.index_select(0, query_starts)
    first_key_rows = query_starts - query_start_positions.clamp_max(
        local_window - 1
    )
    first_key_blocks = torch.div(
        first_key_rows,
        block_size,
        rounding_mode="floor",
    )
    candidate_counts = query_blocks - first_key_blocks + 1
    maximum_candidates = -(-(local_window + block_size - 1) // block_size)
    candidate_slots = torch.arange(
        maximum_candidates,
        dtype=torch.int64,
        device=document_ids.device,
    )
    candidate_indices = first_key_blocks[:, None] + candidate_slots[None, :]
    candidate_indices = torch.where(
        candidate_slots[None, :] < candidate_counts[:, None],
        candidate_indices,
        torch.zeros_like(candidate_indices),
    ).to(torch.int32)
    key_end_rows = (
        (query_blocks + 1) * block_size - 1
    ).clamp_max(row_count - 1)
    key_end_documents = document_ids.index_select(0, key_end_rows).to(
        torch.int64
    )
    document_end_rows = document_offsets.to(torch.int64).index_select(
        0,
        key_end_documents + 1,
    ) - 1
    last_query_rows = torch.minimum(
        document_end_rows,
        key_end_rows + local_window - 1,
    )
    last_query_blocks = torch.div(
        last_query_rows,
        block_size,
        rounding_mode="floor",
    )
    query_counts = (last_query_blocks - query_blocks + 1).to(torch.int32)
    query_indices = query_blocks[:, None] + candidate_slots[None, :]
    query_indices = torch.where(
        candidate_slots[None, :] < query_counts[:, None],
        query_indices,
        torch.zeros_like(query_indices),
    ).to(torch.int32)
    return (
        candidate_counts.to(torch.int32),
        candidate_indices,
        query_counts,
        query_indices,
    )


@torch.compile(fullgraph=True, dynamic=True)
def _sparse_packed_local_causal_block_tensors(
    document_offsets: torch.Tensor,
    document_ids: torch.Tensor,
    positions: torch.Tensor,
    local_window: int,
    block_size: int,
) -> SparseAttentionBandTensors:
    band = _sparse_packed_local_causal_block_tensor_program(
        document_offsets,
        document_ids,
        positions,
        local_window,
        block_size,
    )
    return SparseAttentionBandTensors(document_ids, *band)


def build_sparse_packed_local_causal_block_mask_from_tensors(
    *,
    document_offsets: torch.Tensor,
    positions: torch.Tensor,
    logical_row_terminal: torch.Tensor,
    local_window: int,
    block_size: int,
    tensors: SparseAttentionBandTensors,
) -> BlockMask:
    (
        document_ids,
        candidate_counts,
        candidate_indices,
        query_counts,
        query_indices,
    ) = tensors
    row_count = int(document_ids.shape[0])
    block_count = candidate_counts.shape[0]
    maximum_candidates = candidate_indices.shape[1]

    def mask_mod(_batch, _head, query_index, key_index):
        within_terminal = (
            query_index < logical_row_terminal
        ) & (
            key_index < logical_row_terminal
        )
        same_document = (
            document_ids[query_index] == document_ids[key_index]
        )
        distance = positions[query_index] - positions[key_index]
        return (
            within_terminal
            & same_document
            & distance.ge(0)
            & distance.lt(local_window)
        )

    block_mask = BlockMask(
        seq_lengths=(row_count, row_count),
        kv_num_blocks=candidate_counts.view(1, 1, block_count),
        kv_indices=candidate_indices.view(
            1, 1, block_count, maximum_candidates
        ),
        full_kv_num_blocks=None,
        full_kv_indices=None,
        q_num_blocks=query_counts.view(1, 1, block_count),
        q_indices=query_indices.view(
            1, 1, block_count, maximum_candidates
        ),
        full_q_num_blocks=None,
        full_q_indices=None,
        BLOCK_SIZE=(block_size, block_size),
        mask_mod=mask_mod,
    )
    lower_block_mask_to_csr(
        block_mask,
        block_m=block_size,
        block_n=block_size,
    )
    return block_mask


def build_sparse_batched_local_causal_block_mask(
    *,
    document_lengths: torch.Tensor,
    rows_per_document: int,
    local_window: int,
    block_size: int,
) -> BlockMask:
    """Build one fixed-width document batch without a cross-document axis."""

    batch_size = document_lengths.shape[0]
    row_extent = int(rows_per_document)

    def mask_mod(_batch, _head, query_index, key_index):
        document = query_index // row_extent
        query = query_index % row_extent
        key = key_index % row_extent
        length = document_lengths[document]
        valid_query = query < length
        valid_key = key < length
        causal = (key <= query) & ((query - key) < local_window)
        padding_self = (query >= length) & (key == query)
        return (valid_query & valid_key & causal) | padding_self

    block_mask = create_packed_batch_block_mask(
        mask_mod,
        logical_batch_size=batch_size,
        query_tokens_per_owner=row_extent,
        key_tokens_per_owner=row_extent,
        device=document_lengths.device,
        BLOCK_SIZE=block_size,
        causal_candidates=True,
        local_window=local_window,
    )
    lower_block_mask_to_csr(
        block_mask,
        block_m=block_size,
        block_n=block_size,
    )
    return block_mask


def build_sparse_packed_local_causal_block_mask(
    *,
    document_offsets: torch.Tensor,
    document_ids: torch.Tensor,
    positions: torch.Tensor,
    local_window: int,
    block_size: int = 128,
) -> BlockMask:
    """Build only the block band that a local causal program can inspect.

    Each forward row begins at the first query row's same-document window;
    each reverse row ends at the last key row's same-document window. Only
    partial boundary blocks remain supersets for ``mask_mod`` to resolve.
    Metadata storage is linear in physical rows for a fixed local window and
    never contains a square block-presence grid.
    """

    if document_ids.ndim != 1 or positions.shape != document_ids.shape:
        raise ValueError("packed attention rows require aligned 1D operands")
    if local_window <= 0 or block_size <= 0:
        raise ValueError("local window and block size must be positive")
    tensors = _sparse_packed_local_causal_block_tensors(
        document_offsets,
        document_ids,
        positions,
        local_window,
        block_size,
    )
    return build_sparse_packed_local_causal_block_mask_from_tensors(
        document_offsets=document_offsets,
        positions=positions,
        logical_row_terminal=document_offsets[-1],
        local_window=local_window,
        block_size=block_size,
        tensors=tensors,
    )


__all__ = [
    "SparseAttentionBandTensors",
    "build_sparse_batched_local_causal_block_mask",
    "build_sparse_packed_local_causal_block_mask",
    "build_sparse_packed_local_causal_block_mask_from_tensors",
]
