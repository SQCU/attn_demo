"""Shared counted-position and packed-document layout primitives."""

import torch
import triton
import triton.language as tl

_LAYOUT_MAX_PROGRAMS = 128


def layout_program_count(capacity: int, block: int) -> int:
    return max(
        1,
        min(_LAYOUT_MAX_PROGRAMS, triton.cdiv(capacity, block)),
    )


@triton.jit
def _compose_counted_positions_kernel(
    outer_positions,
    inner_positions,
    logical_count,
    output,
    ROW_CAPACITY: tl.constexpr,
    OUTER_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        middle = tl.load(inner_positions + rows, mask=live, other=0)
        live &= (middle >= 0) & (middle < OUTER_ROWS)
        result = tl.load(outer_positions + middle, mask=live, other=0)
        tl.store(output + rows, result, mask=live)
        row_start += row_step


def compose_counted_positions(
    outer_positions: torch.Tensor,
    inner_positions: torch.Tensor,
    logical_count: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Compose two Kcap index maps into caller-owned storage."""

    _compose_counted_positions_kernel[
        (layout_program_count(output.shape[0], 256),)
    ](
        outer_positions,
        inner_positions,
        logical_count,
        output,
        ROW_CAPACITY=output.shape[0],
        OUTER_ROWS=outer_positions.shape[0],
        BLOCK=256,
    )
    return output


@triton.jit
def packed_document_id_from_offsets(
    document_offsets,
    row,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_BITS: tl.constexpr,
):
    lower = tl.zeros(row.shape, dtype=tl.int64)
    upper = tl.full(row.shape, DOCUMENTS, dtype=tl.int64)
    for _ in tl.static_range(0, DOCUMENT_BITS):
        midpoint = (lower + upper + 1) // 2
        boundary = tl.load(document_offsets + midpoint).to(tl.int64)
        at_or_after = row >= boundary
        lower = tl.where(at_or_after, midpoint, lower)
        upper = tl.where(at_or_after, upper, midpoint - 1)
    return lower

__all__ = [
    "compose_counted_positions",
    "layout_program_count",
    "packed_document_id_from_offsets",
]
