"""Linear-storage causal attention geometry for packed sparse documents."""

import torch
from torch.nn.attention.flex_attention import BlockMask


def _sparse_transpose_block_lists(
    counts: torch.Tensor,
    indices: torch.Tensor,
    *,
    column_count: int,
    maximum_column_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transpose compact block adjacency without a row-by-column grid."""

    row_count, row_capacity = indices.shape
    slots = torch.arange(
        row_capacity,
        dtype=torch.int64,
        device=indices.device,
    )
    rows = torch.arange(
        row_count,
        dtype=torch.int64,
        device=indices.device,
    )[:, None].expand(-1, row_capacity)
    live = slots[None, :] < counts.to(torch.int64)[:, None]
    columns = indices.to(torch.int64)
    sentinel_key = column_count * row_count
    keys = torch.where(
        live,
        columns * row_count + rows,
        torch.full_like(columns, sentinel_key),
    )
    order = keys.reshape(-1).argsort()
    sorted_live = live.reshape(-1).index_select(0, order)
    sorted_columns = columns.reshape(-1).index_select(0, order)
    sorted_rows = rows.reshape(-1).index_select(0, order)
    column_counts = torch.bincount(
        sorted_columns[sorted_live],
        minlength=column_count,
    ).to(torch.int32)
    offsets = torch.cat(
        (column_counts.new_zeros(1), column_counts.cumsum(0))
    )
    live_ordinals = torch.arange(
        sorted_live.shape[0],
        dtype=torch.int64,
        device=indices.device,
    )
    local_ordinals = live_ordinals - offsets[:-1].to(
        torch.int64
    ).index_select(0, sorted_columns.clamp_max(column_count - 1))
    destinations = (
        sorted_columns * maximum_column_rows + local_ordinals
    )
    list_capacity = column_count * maximum_column_rows
    destinations = torch.where(
        sorted_live,
        destinations,
        torch.full_like(destinations, list_capacity),
    )
    transposed_with_sentinel = torch.zeros(
        list_capacity + 1,
        dtype=torch.int32,
        device=indices.device,
    )
    transposed_with_sentinel.scatter_(
        0,
        destinations,
        torch.where(
            sorted_live,
            sorted_rows,
            torch.zeros_like(sorted_rows),
        ).to(torch.int32),
    )
    return (
        column_counts,
        transposed_with_sentinel[:list_capacity].view(
            column_count,
            maximum_column_rows,
        ),
    )


def build_sparse_packed_local_causal_block_mask(
    *,
    document_ids: torch.Tensor,
    positions: torch.Tensor,
    local_window: int,
    block_size: int = 128,
) -> BlockMask:
    """Build only the block band that a local causal program can inspect.

    Packed document boundaries can cut through physical blocks, so the compact
    candidate band is deliberately a superset.  ``mask_mod`` removes cross-
    document and pre-causal elements inside partial blocks.  Metadata storage
    is linear in physical rows for a fixed local window and never contains a
    square block-presence grid.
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
    first_key_blocks = torch.div(
        (query_starts - local_window + 1).clamp_min(0),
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

    query_counts, query_indices = _sparse_transpose_block_lists(
        candidate_counts,
        candidate_indices,
        column_count=block_count,
        maximum_column_rows=maximum_candidates,
    )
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


def build_sparse_packed_local_causal_cross_block_mask(
    *,
    query_document_ids: torch.Tensor,
    key_document_ids: torch.Tensor,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    local_window: int,
    block_size: int = 128,
) -> BlockMask:
    """Build a rectangular packed causal mask without a block-square grid.

    Query and key rows are ordered subsequences of the same document-major
    stream.  Searchsorted finds each query row's legal key interval.  The
    intervals are lowered to a unique block list per query block, so storage is
    ``O(query_rows * local_window / block_size)`` even when the two subsequences
    have very different lengths.
    """

    query_count = int(query_document_ids.shape[0])
    key_count = int(key_document_ids.shape[0])
    query_block_count = -(-query_count // block_size)
    key_block_count = -(-key_count // block_size)
    position_stride = max(query_count, key_count) + 1
    key_search_values = (
        key_document_ids.to(torch.int64) * position_stride
        + key_positions.to(torch.int64)
    )
    query_position_values = query_positions.to(torch.int64)
    query_document_values = query_document_ids.to(torch.int64)
    first_keys = torch.searchsorted(
        key_search_values,
        query_document_values * position_stride
        + (query_position_values - local_window + 1).clamp_min(0),
    )
    last_keys = torch.searchsorted(
        key_search_values,
        query_document_values * position_stride + query_position_values,
        right=True,
    )
    first_blocks = torch.div(
        first_keys,
        block_size,
        rounding_mode="floor",
    )
    block_counts = torch.where(
        last_keys.gt(first_keys),
        torch.div(
            last_keys - 1,
            block_size,
            rounding_mode="floor",
        )
        - first_blocks
        + 1,
        torch.zeros_like(first_blocks),
    )
    maximum_blocks_per_query = -(
        -(local_window + block_size - 1) // block_size
    )
    per_query_slots = torch.arange(
        maximum_blocks_per_query,
        dtype=torch.int64,
        device=query_document_ids.device,
    )
    row_candidates = first_blocks[:, None] + per_query_slots[None, :]
    row_candidates = torch.where(
        per_query_slots[None, :] < block_counts[:, None],
        row_candidates,
        torch.full_like(row_candidates, key_block_count),
    )
    padded_query_count = query_block_count * block_size
    if padded_query_count != query_count:
        row_candidates = torch.cat(
            (
                row_candidates,
                torch.full(
                    (
                        padded_query_count - query_count,
                        maximum_blocks_per_query,
                    ),
                    key_block_count,
                    dtype=row_candidates.dtype,
                    device=row_candidates.device,
                ),
            )
        )
    maximum_candidates = block_size * maximum_blocks_per_query
    sorted_candidates = row_candidates.reshape(
        query_block_count,
        maximum_candidates,
    ).sort(dim=1).values
    unique = sorted_candidates.lt(key_block_count)
    unique[:, 1:] &= sorted_candidates[:, 1:].ne(
        sorted_candidates[:, :-1]
    )
    candidate_counts = unique.sum(dim=1, dtype=torch.int32)
    candidate_ranks = unique.cumsum(dim=1, dtype=torch.int64) - 1
    block_ids = torch.arange(
        query_block_count,
        dtype=torch.int64,
        device=query_document_ids.device,
    )[:, None]
    list_capacity = query_block_count * maximum_candidates
    destinations = block_ids * maximum_candidates + candidate_ranks
    destinations = torch.where(
        unique,
        destinations,
        torch.full_like(destinations, list_capacity),
    )
    candidate_list_with_sentinel = torch.zeros(
        list_capacity + 1,
        dtype=torch.int32,
        device=query_document_ids.device,
    )
    candidate_list_with_sentinel.scatter_(
        0,
        destinations.reshape(-1),
        torch.where(
            unique,
            sorted_candidates,
            torch.zeros_like(sorted_candidates),
        ).to(torch.int32).reshape(-1),
    )
    candidate_indices = candidate_list_with_sentinel[:list_capacity].view(
        query_block_count,
        maximum_candidates,
    )

    def mask_mod(_batch, _head, query_index, key_index):
        same_document = (
            query_document_ids[query_index] == key_document_ids[key_index]
        )
        distance = query_positions[query_index] - key_positions[key_index]
        return same_document & distance.ge(0) & distance.lt(local_window)

    maximum_query_candidates = min(
        query_block_count,
        maximum_candidates,
    )
    query_counts, query_indices = _sparse_transpose_block_lists(
        candidate_counts,
        candidate_indices,
        column_count=key_block_count,
        maximum_column_rows=maximum_query_candidates,
    )
    block_mask = BlockMask(
        seq_lengths=(query_count, key_count),
        kv_num_blocks=candidate_counts.view(1, 1, query_block_count),
        kv_indices=candidate_indices.view(
            1,
            1,
            query_block_count,
            maximum_candidates,
        ),
        full_kv_num_blocks=None,
        full_kv_indices=None,
        q_num_blocks=query_counts.view(1, 1, key_block_count),
        q_indices=query_indices.view(
            1,
            1,
            key_block_count,
            maximum_query_candidates,
        ),
        full_q_num_blocks=None,
        full_q_indices=None,
        BLOCK_SIZE=(block_size, block_size),
        mask_mod=mask_mod,
    )
    live_offsets = torch.cat(
        (
            torch.zeros(
                1,
                dtype=torch.int32,
                device=query_document_ids.device,
            ),
            candidate_counts.cumsum(0, dtype=torch.int32),
        )
    ).contiguous()
    candidate_slots = torch.arange(
        maximum_candidates,
        dtype=torch.int64,
        device=query_document_ids.device,
    )
    occupied = candidate_slots[None, :] < candidate_counts.to(
        torch.int64
    )[:, None]
    csr_destinations = (
        live_offsets[:-1].to(torch.int64)[:, None]
        + candidate_slots[None, :]
    )
    csr_destinations = torch.where(
        occupied,
        csr_destinations,
        torch.full_like(csr_destinations, list_capacity),
    )
    live_list_with_sentinel = torch.zeros(
        list_capacity + 1,
        dtype=torch.int32,
        device=query_document_ids.device,
    )
    live_list_with_sentinel.scatter_(
        0,
        csr_destinations.reshape(-1),
        candidate_indices.reshape(-1),
    )
    block_mask._dc_fwd_v3_live_csr_128_v1 = (  # type: ignore[attr-defined]
        live_offsets,
        live_list_with_sentinel[:list_capacity].contiguous(),
    )
    return block_mask


__all__ = [
    "build_sparse_packed_local_causal_block_mask",
    "build_sparse_packed_local_causal_cross_block_mask",
]
