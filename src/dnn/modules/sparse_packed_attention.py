"""Linear-storage causal attention geometry for packed sparse documents."""

import torch
from torch.nn.attention.flex_attention import BlockMask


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
    row_count = int(document_ids.shape[0])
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

    def mask_mod(_batch, _head, query_index, key_index):
        same_document = (
            document_ids[query_index] == document_ids[key_index]
        )
        distance = positions[query_index] - positions[key_index]
        return same_document & distance.ge(0) & distance.lt(local_window)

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
    block_mask = BlockMask(
        seq_lengths=(row_count, row_count),
        kv_num_blocks=candidate_counts.to(torch.int32).view(
            1, 1, block_count
        ),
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
    live_counts = candidate_counts.to(torch.int32)
    live_offsets = torch.cat((
        torch.zeros(
            1, dtype=torch.int32, device=document_ids.device
        ),
        live_counts.cumsum(0, dtype=torch.int32),
    )).contiguous()
    list_capacity = block_count * maximum_candidates
    destinations = (
        live_offsets[:-1].to(torch.int64)[:, None]
        + candidate_slots[None, :]
    )
    occupied = candidate_slots[None, :] < candidate_counts[:, None]
    destinations = torch.where(
        occupied,
        destinations,
        torch.full_like(destinations, list_capacity),
    )
    live_list_with_sentinel = torch.zeros(
        list_capacity + 1,
        dtype=torch.int32,
        device=document_ids.device,
    )
    live_list_with_sentinel.scatter_(
        0,
        destinations.reshape(-1),
        candidate_indices.reshape(-1),
    )
    block_mask._dc_fwd_v3_live_csr_128_v1 = (  # type: ignore[attr-defined]
        live_offsets,
        live_list_with_sentinel[:list_capacity].contiguous(),
    )
    return block_mask


def build_sparse_incremental_local_causal_block_mask(
    *,
    query_document_ids: torch.Tensor,
    query_positions: torch.Tensor,
    key_document_offsets: torch.Tensor,
    key_document_ids: torch.Tensor,
    key_positions: torch.Tensor,
    local_window: int,
    block_size: int = 128,
) -> BlockMask:
    """Build a rectangular block band for append-only document queries.

    Queries and keys are independently document-major.  A query block can
    cross document boundaries, so its conservative key interval begins at the
    first row's local-window boundary and ends at the last row's causal
    position.  The ordinary element predicate removes boundary supersets.
    Metadata is a bounded local-window candidate list per query block; it is
    never a coefficient-address mask or a query-by-key block grid.
    """

    if (
        query_document_ids.ndim != 1
        or query_positions.shape != query_document_ids.shape
        or key_document_ids.ndim != 1
        or key_positions.shape != key_document_ids.shape
    ):
        raise ValueError("incremental attention rows require aligned 1D operands")
    if local_window <= 0 or block_size <= 0:
        raise ValueError("local window and block size must be positive")
    query_count = int(query_positions.shape[0])
    key_count = int(key_positions.shape[0])
    query_block_count = -(-query_count // block_size)
    key_block_count = -(-key_count // block_size)
    query_blocks = torch.arange(
        query_block_count,
        dtype=torch.int64,
        device=query_positions.device,
    )
    query_starts = query_blocks * block_size
    query_ends = ((query_blocks + 1) * block_size - 1).clamp_max(
        query_count - 1
    )
    row_slots = torch.arange(
        block_size,
        dtype=torch.int64,
        device=query_positions.device,
    )
    padded_rows = (query_starts[:, None] + row_slots[None, :]).clamp_max(
        query_count - 1
    )
    row_valid = row_slots[None, :] <= (
        query_ends - query_starts
    )[:, None]
    block_documents = query_document_ids.index_select(
        0, padded_rows.reshape(-1)
    ).reshape(query_block_count, block_size)
    block_positions = query_positions.index_select(
        0, padded_rows.reshape(-1)
    ).reshape(query_block_count, block_size)
    run_starts = row_valid & torch.cat((
        torch.ones(
            (query_block_count, 1),
            dtype=torch.bool,
            device=query_positions.device,
        ),
        block_documents[:, 1:].ne(block_documents[:, :-1]),
    ), dim=1)
    run_capacity = min(block_size, key_document_offsets.shape[0] - 1)
    run_counts = run_starts.sum(dim=1, dtype=torch.int64)
    run_ids = run_starts.cumsum(dim=1, dtype=torch.int64) - 1
    run_destinations = torch.where(
        row_valid,
        run_ids,
        torch.full_like(run_ids, run_capacity),
    )
    run_documents = torch.zeros(
        (query_block_count, run_capacity + 1),
        dtype=torch.int64,
        device=query_positions.device,
    ).scatter_(1, run_destinations, block_documents)
    run_first_positions = torch.full(
        (query_block_count, run_capacity + 1),
        key_count + local_window,
        dtype=torch.int64,
        device=query_positions.device,
    ).scatter_reduce_(
        1,
        run_destinations,
        block_positions,
        reduce="amin",
        include_self=True,
    )
    run_last_positions = torch.full(
        (query_block_count, run_capacity + 1),
        -1,
        dtype=torch.int64,
        device=query_positions.device,
    ).scatter_reduce_(
        1,
        run_destinations,
        block_positions,
        reduce="amax",
        include_self=True,
    )
    run_documents = run_documents[:, :run_capacity]
    run_first_positions = run_first_positions[:, :run_capacity]
    run_last_positions = run_last_positions[:, :run_capacity]
    run_slots = torch.arange(
        run_capacity,
        dtype=torch.int64,
        device=query_positions.device,
    )
    run_live = run_slots[None, :].lt(run_counts[:, None])
    first_key_rows = key_document_offsets.index_select(
        0, run_documents.reshape(-1)
    ).reshape_as(run_documents) + (
        run_first_positions - local_window + 1
    ).clamp_min(0)
    last_key_rows = key_document_offsets.index_select(
        0, run_documents.reshape(-1)
    ).reshape_as(run_documents) + run_last_positions
    first_key_blocks = torch.div(
        first_key_rows, block_size, rounding_mode="floor"
    )
    last_key_blocks = torch.div(
        last_key_rows, block_size, rounding_mode="floor"
    ).clamp_max(key_block_count - 1)
    maximum_run_blocks = -(
        -(local_window + 2 * block_size - 2) // block_size
    )
    candidate_slots = torch.arange(
        maximum_run_blocks,
        dtype=torch.int64,
        device=query_positions.device,
    )
    candidate_indices = (
        first_key_blocks[:, :, None] + candidate_slots[None, None, :]
    )
    candidate_live = (
        run_live[:, :, None]
        & candidate_indices.le(last_key_blocks[:, :, None])
    )
    flat_live = candidate_live.reshape(query_block_count, -1)
    flat_candidates = candidate_indices.reshape(query_block_count, -1)
    live_counts = flat_live.sum(dim=1, dtype=torch.int32)
    candidate_capacity = flat_live.shape[1]
    destinations = flat_live.cumsum(dim=1, dtype=torch.int64) - 1
    destinations = torch.where(
        flat_live,
        destinations,
        torch.full_like(destinations, candidate_capacity),
    )
    key_indices_with_sentinel = torch.zeros(
        (query_block_count, candidate_capacity + 1),
        dtype=torch.int32,
        device=query_positions.device,
    ).scatter_(
        1,
        destinations,
        flat_candidates.to(torch.int32),
    )
    key_indices = key_indices_with_sentinel[:, :candidate_capacity]
    compact_slots = torch.arange(
        candidate_capacity,
        dtype=torch.int64,
        device=query_positions.device,
    )
    compact_live = compact_slots[None, :].lt(live_counts[:, None])
    duplicate_boundary = compact_live & torch.cat((
        torch.zeros(
            (query_block_count, 1),
            dtype=torch.bool,
            device=query_positions.device,
        ),
        key_indices[:, 1:].eq(key_indices[:, :-1]),
    ), dim=1)
    unique_live = compact_live & ~duplicate_boundary
    unique_counts = unique_live.sum(dim=1, dtype=torch.int32)
    unique_destinations = unique_live.cumsum(dim=1, dtype=torch.int64) - 1
    unique_destinations = torch.where(
        unique_live,
        unique_destinations,
        torch.full_like(unique_destinations, candidate_capacity),
    )
    key_indices = torch.zeros(
        (query_block_count, candidate_capacity + 1),
        dtype=torch.int32,
        device=query_positions.device,
    ).scatter_(
        1,
        unique_destinations,
        key_indices,
    )[:, :candidate_capacity]

    def mask_mod(_batch, _head, query_index, key_index):
        same_document = (
            query_document_ids[query_index] == key_document_ids[key_index]
        )
        distance = query_positions[query_index] - key_positions[key_index]
        return same_document & distance.ge(0) & distance.lt(local_window)

    return BlockMask.from_kv_blocks(
        kv_num_blocks=unique_counts.view(1, 1, query_block_count),
        kv_indices=key_indices.view(
            1, 1, query_block_count, candidate_capacity
        ),
        full_kv_num_blocks=None,
        full_kv_indices=None,
        BLOCK_SIZE=(block_size, block_size),
        mask_mod=mask_mod,
        seq_lengths=(query_count, key_count),
        # Avoid PyTorch's generic dense transpose plus argsort.  FlexAttention
        # accepts forward-only KV block metadata and derives no square routing
        # operand for this rectangular append call.
        compute_q_blocks=False,
    )


__all__ = [
    "build_sparse_packed_local_causal_block_mask",
    "build_sparse_incremental_local_causal_block_mask",
]
