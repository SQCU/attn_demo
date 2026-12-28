"""Linear-storage causal attention geometry for packed sparse documents."""

from typing import NamedTuple

import torch
from dc_attention import ProjectedAttention
from torch.nn.attention.flex_attention import BlockMask

from src.data.header import exclusive_prefix_offsets

ATTENTION_BLOCK_SIZE = 128


def padded_row_capacity(physical_row_capacity: int) -> int:
    """The one compile-stable carrier size for a declared capacity."""

    blocks = -(-physical_row_capacity // ATTENTION_BLOCK_SIZE)
    return blocks * ATTENTION_BLOCK_SIZE


class ProjectedAttentionConfig(NamedTuple):
    """Operands shared by every projected causal-attention application."""

    num_heads: int
    context_length: int
    attention_backend: str
    flex_kernel_backend: str
    attention_native_kernel_target: str | None
    rope_native_kernel_target: str | None
    rope_dims: tuple[int, ...]
    rope_kind: str
    rope_theta: float
    rotary_dims: int


def configured_projected_attention(
    config: ProjectedAttentionConfig,
    hidden_dim: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> ProjectedAttention:
    """Construct the sole attention operation from its intact operand product."""

    operands = config._asdict()
    operands["native_kernel_target"] = operands.pop(
        "attention_native_kernel_target"
    )
    kernel_backend = operands.pop("flex_kernel_backend")
    return ProjectedAttention(
        flex_kernel_options={"BACKEND": kernel_backend},
        head_dim=hidden_dim // config.num_heads,
        **operands,
    ).to(device=device, dtype=dtype)


class SparseAttentionBandTensors(NamedTuple):
    """Exact O(K) operands for one packed local-causal BlockMask."""

    document_ids: torch.Tensor
    candidate_counts: torch.Tensor
    candidate_indices: torch.Tensor
    query_counts: torch.Tensor
    query_indices: torch.Tensor
    full_candidate_counts: torch.Tensor
    full_candidate_indices: torch.Tensor
    full_query_counts: torch.Tensor
    full_query_indices: torch.Tensor


def _sparse_packed_local_causal_block_tensor_program(
    document_count: int,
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
    position_extents = (
        positions.new_zeros(document_count)
        .scatter_reduce(
            0,
            document_ids,
            positions,
            reduce="amax",
            include_self=True,
        )
        .add(1)
    )
    position_bases = exclusive_prefix_offsets(position_extents)
    global_positions = positions + position_bases.index_select(
        0,
        document_ids,
    )
    query_starts = query_blocks * block_size
    query_start_documents = document_ids.index_select(0, query_starts)
    query_start_positions = global_positions.index_select(0, query_starts)
    first_visible_positions = torch.maximum(
        position_bases.index_select(0, query_start_documents),
        query_start_positions - local_window + 1,
    )
    first_key_rows = torch.searchsorted(
        global_positions,
        first_visible_positions,
    )
    first_key_blocks = torch.div(
        first_key_rows,
        block_size,
        rounding_mode="floor",
    )
    candidate_counts = query_blocks - first_key_blocks + 1
    maximum_candidates = min(
        block_count, -(-(local_window + block_size - 1) // block_size),
    )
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
    key_end_positions = global_positions.index_select(0, key_end_rows)
    document_end_positions = (
        position_bases.index_select(0, key_end_documents)
        + position_extents.index_select(0, key_end_documents)
        - 1
    )
    last_visible_positions = torch.minimum(
        document_end_positions,
        key_end_positions + local_window - 1,
    )
    last_query_rows = torch.searchsorted(
        global_positions,
        last_visible_positions,
        right=True,
    ) - 1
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


def partition_sparse_attention_neighbors(
    counts: torch.Tensor,
    indices: torch.Tensor,
    full: torch.Tensor,
    neighbor_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compact proven-full and boundary tiles in bounded neighbour lists."""

    valid = torch.arange(indices.shape[1], device=indices.device)[None, :] < counts[:, None]
    full = valid & full
    partial = valid & ~full
    partial_indices = torch.where(partial, indices, neighbor_count).sort(dim=-1).values
    full_indices = torch.where(full, indices, neighbor_count).sort(dim=-1).values
    return (
        partial.sum(dim=-1).to(torch.int32),
        torch.where(partial_indices < neighbor_count, partial_indices, 0),
        full.sum(dim=-1).to(torch.int32),
        torch.where(full_indices < neighbor_count, full_indices, 0),
    )


def _partition_attention_tiles(
    counts: torch.Tensor,
    indices: torch.Tensor,
    document_ids: torch.Tensor,
    positions: torch.Tensor,
    terminal: torch.Tensor,
    local_window: int,
    block_size: int,
    *,
    transpose: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split sparse neighbours by endpoint proofs, without a dense mask."""

    block_count, width = indices.shape
    owners = torch.arange(block_count, device=indices.device)[:, None]
    query_blocks, key_blocks = (indices, owners) if transpose else (owners, indices)
    query_start = query_blocks.to(torch.int64) * block_size
    key_start = key_blocks.to(torch.int64) * block_size
    query_end = query_start + block_size - 1
    key_end = key_start + block_size - 1
    last_row = document_ids.shape[0] - 1
    q0, q1 = query_start.clamp_max(last_row), query_end.clamp_max(last_row)
    k0, k1 = key_start.clamp_max(last_row), key_end.clamp_max(last_row)
    full = (
        (query_end < terminal)
        & (key_end < terminal)
        & (document_ids[q0] == document_ids[q1])
        & (document_ids[q0] == document_ids[k0])
        & (document_ids[q0] == document_ids[k1])
        & ((positions[q0] - positions[k1]) >= 0)
        & ((positions[q1] - positions[k0]) < local_window)
    )
    return partition_sparse_attention_neighbors(counts, indices, full, block_count)


@torch.compile(fullgraph=True, dynamic=True)
def _sparse_packed_local_causal_block_tensors(
    document_count: int,
    document_ids: torch.Tensor,
    positions: torch.Tensor,
    logical_row_terminal: torch.Tensor,
    local_window: int,
    block_size: int,
) -> SparseAttentionBandTensors:
    kv_counts, kv_indices, q_counts, q_indices = (
        _sparse_packed_local_causal_block_tensor_program(
            document_count, document_ids, positions, local_window, block_size,
        )
    )
    partial_kv_counts, partial_kv_indices, full_kv_counts, full_kv_indices = (
        _partition_attention_tiles(
            kv_counts, kv_indices, document_ids, positions,
            logical_row_terminal, local_window, block_size, transpose=False,
        )
    )
    partial_q_counts, partial_q_indices, full_q_counts, full_q_indices = (
        _partition_attention_tiles(
            q_counts, q_indices, document_ids, positions,
            logical_row_terminal, local_window, block_size, transpose=True,
        )
    )
    return SparseAttentionBandTensors(
        document_ids, partial_kv_counts, partial_kv_indices,
        partial_q_counts, partial_q_indices, full_kv_counts, full_kv_indices,
        full_q_counts, full_q_indices,
    )


def _build_sparse_packed_local_causal_block_mask_from_tensors(
    *,
    positions: torch.Tensor,
    logical_row_terminal: torch.Tensor,
    local_window: torch.Tensor,
    block_size: int,
    tensors: SparseAttentionBandTensors,
) -> BlockMask:
    (
        document_ids,
        candidate_counts,
        candidate_indices,
        query_counts,
        query_indices,
        full_candidate_counts,
        full_candidate_indices,
        full_query_counts,
        full_query_indices,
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
        full_kv_num_blocks=full_candidate_counts.view(1, 1, block_count),
        full_kv_indices=full_candidate_indices.view(1, 1, block_count, maximum_candidates),
        q_num_blocks=query_counts.view(1, 1, block_count),
        q_indices=query_indices.view(
            1, 1, block_count, maximum_candidates
        ),
        full_q_num_blocks=full_query_counts.view(1, 1, block_count),
        full_q_indices=full_query_indices.view(1, 1, block_count, maximum_candidates),
        BLOCK_SIZE=(block_size, block_size),
        mask_mod=mask_mod,
    )
    return block_mask


def build_capacity_padded_local_causal_block_mask(
    *,
    document_count: int,
    document_ids: torch.Tensor,
    positions: torch.Tensor,
    local_window: int,
    window_operand: torch.Tensor,
    row_terminal: torch.Tensor,
    block_size: int = ATTENTION_BLOCK_SIZE,
) -> BlockMask:
    """Mask over one fixed-capacity padded relation, voided past the terminal.

    The relation includes the pad document; ``row_terminal`` is the true row
    count, and ``within_terminal`` in ``mask_mod`` voids every pad row, so
    the kernels see one shape per capacity while the data rides the count.
    """

    tensors = _sparse_packed_local_causal_block_tensors(
        document_count,
        document_ids,
        positions,
        row_terminal,
        local_window,
        block_size,
    )
    return _build_sparse_packed_local_causal_block_mask_from_tensors(
        positions=positions,
        logical_row_terminal=row_terminal,
        local_window=window_operand,
        block_size=block_size,
        tensors=tensors,
    )


__all__ = [
    "ATTENTION_BLOCK_SIZE",
    "ProjectedAttentionConfig",
    "SparseAttentionBandTensors",
    "build_capacity_padded_local_causal_block_mask",
    "configured_projected_attention",
    "padded_row_capacity",
]
