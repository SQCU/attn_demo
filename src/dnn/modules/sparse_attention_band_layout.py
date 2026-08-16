"""Counted local causal attention-band geometry."""

import torch
import triton
import triton.language as tl

from .sparse_layout_common import (
    layout_program_count,
    packed_document_id_from_offsets,
)
from .sparse_packed_attention import SparseAttentionBandTensors


@triton.jit(
    do_not_specialize=[
        "local_window",
    ],
    do_not_specialize_on_alignment=[
        "local_window",
    ],
)
def _sparse_attention_band_kernel(
    document_offsets,
    positions,
    logical_row_terminal,
    document_ids,
    candidate_counts,
    candidate_indices,
    query_counts,
    query_indices,
    local_window,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_BITS: tl.constexpr,
    ATTENTION_BLOCK: tl.constexpr,
    CANDIDATE_CAPACITY: tl.constexpr,
    CANDIDATE_BLOCK: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK_CAPACITY: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    logical_terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_terminal).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    program = tl.program_id(0)
    program_count = tl.num_programs(0)
    lanes = tl.arange(0, BLOCK_ROWS)
    row_start = program * BLOCK_ROWS
    row_step = program_count * BLOCK_ROWS
    while row_start < logical_terminal:
        rows = row_start + lanes
        live = rows < logical_terminal
        row_documents = packed_document_id_from_offsets(
            document_offsets,
            rows,
            DOCUMENTS,
            DOCUMENT_BITS,
        )
        tl.store(document_ids + rows, row_documents, mask=live)
        row_start += row_step

    live_block_terminal = tl.minimum(
        (logical_terminal + ATTENTION_BLOCK - 1) // ATTENTION_BLOCK,
        BLOCK_CAPACITY,
    )
    slots = tl.arange(0, CANDIDATE_BLOCK)
    slot_in_capacity = slots < CANDIDATE_CAPACITY
    block = program
    while block < BLOCK_CAPACITY:
        block_live = block < live_block_terminal
        block_start = block * ATTENTION_BLOCK
        block_position = tl.load(
            positions + block_start,
            mask=block_live,
            other=0,
        ).to(tl.int64)
        first_key_row = block_start - tl.minimum(
            block_position,
            local_window - 1,
        )
        first_key_block = first_key_row // ATTENTION_BLOCK
        candidate_count = tl.where(
            block_live,
            block - first_key_block + 1,
            0,
        )
        tl.store(candidate_counts + block, candidate_count)
        slot_live = block_live & slot_in_capacity & (slots < candidate_count)
        matrix_base = block * CANDIDATE_CAPACITY
        tl.store(
            candidate_indices + matrix_base + slots,
            first_key_block + slots,
            mask=slot_live,
        )

        key_end_row = tl.minimum(
            (block + 1) * ATTENTION_BLOCK - 1,
            logical_terminal - 1,
        )
        key_end_document = packed_document_id_from_offsets(
            document_offsets,
            key_end_row,
            DOCUMENTS,
            DOCUMENT_BITS,
        )
        document_end_row = tl.load(
            document_offsets + key_end_document + 1,
        ).to(tl.int64) - 1
        last_query_row = tl.minimum(
            document_end_row,
            key_end_row + local_window - 1,
        )
        last_query_row = tl.minimum(last_query_row, logical_terminal - 1)
        last_query_block = last_query_row // ATTENTION_BLOCK
        query_count = tl.where(
            block_live,
            last_query_block - block + 1,
            0,
        )
        tl.store(query_counts + block, query_count)
        query_live = block_live & slot_in_capacity & (slots < query_count)
        tl.store(
            query_indices + matrix_base + slots,
            block + slots,
            mask=query_live,
        )
        block += program_count


def allocate_sparse_attention_band_tensors(
    document_offsets: torch.Tensor,
    positions: torch.Tensor,
    *,
    local_window: int,
    block_size: int = 128,
) -> SparseAttentionBandTensors:
    """Allocate one stable counted attention-band carrier."""

    row_count = positions.shape[0]
    document_count = document_offsets.shape[0] - 1
    block_count = triton.cdiv(row_count, block_size)
    candidate_capacity = triton.cdiv(
        local_window + block_size - 1,
        block_size,
    )
    device = positions.device
    document_ids = torch.empty(
        row_count, dtype=torch.int64, device=device
    )
    candidate_counts = torch.zeros(
        block_count, dtype=torch.int32, device=device
    )
    candidate_indices = torch.empty(
        (block_count, candidate_capacity),
        dtype=torch.int32,
        device=device,
    )
    query_counts = torch.zeros_like(candidate_counts)
    query_indices = torch.empty_like(candidate_indices)
    return SparseAttentionBandTensors(
        document_ids,
        candidate_counts,
        candidate_indices,
        query_counts,
        query_indices,
    )


def fill_sparse_attention_band_tensors(
    tensors: SparseAttentionBandTensors,
    document_offsets: torch.Tensor,
    positions: torch.Tensor,
    logical_row_terminal: torch.Tensor,
    *,
    document_count: int,
    local_window: int,
    block_size: int = 128,
) -> None:
    """Fill a preallocated linear BlockMask carrier under a device terminal."""

    (
        document_ids,
        candidate_counts,
        candidate_indices,
        query_counts,
        query_indices,
    ) = tensors
    row_count = positions.shape[0]
    block_count = candidate_counts.shape[0]
    candidate_capacity = candidate_indices.shape[1]
    programs = layout_program_count(
        max(row_count, block_count * block_size),
        256,
    )
    grid = (programs,)
    _sparse_attention_band_kernel[grid](
        document_offsets,
        positions,
        logical_row_terminal,
        document_ids,
        candidate_counts,
        candidate_indices,
        query_counts,
        query_indices,
        local_window,
        DOCUMENTS=document_count,
        DOCUMENT_BITS=max(1, document_count.bit_length()),
        ATTENTION_BLOCK=block_size,
        CANDIDATE_CAPACITY=candidate_capacity,
        CANDIDATE_BLOCK=triton.next_power_of_2(candidate_capacity),
        ROW_CAPACITY=row_count,
        BLOCK_CAPACITY=block_count,
        BLOCK_ROWS=256,
    )


__all__ = [
    "allocate_sparse_attention_band_tensors",
    "fill_sparse_attention_band_tensors",
]
