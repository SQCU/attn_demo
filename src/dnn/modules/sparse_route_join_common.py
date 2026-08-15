"""Shared device primitives for counted sparse address joins."""

from __future__ import annotations

import triton
import triton.language as tl

_JOIN_MAX_PROGRAMS = 128

def _row_program_count(row_capacity: int) -> int:
    return max(1, row_capacity)



@triton.jit
def _locate_address(
    query_scale,
    query_document,
    query_ordinal,
    source_scales,
    source_documents,
    source_ordinals,
    source_count,
    SOURCE_CAPACITY,
    SEARCH_STEPS: tl.constexpr,
):
    """Locate a tree address without materializing packed key tensors."""

    lower = tl.zeros(query_document.shape, tl.int64)
    upper = source_count + tl.zeros(query_document.shape, tl.int64)
    for _ in range(SEARCH_STEPS):
        middle = (lower + upper) // 2
        probe_live = middle < upper
        bounded = tl.minimum(middle, SOURCE_CAPACITY - 1)
        scale = tl.load(source_scales + bounded, mask=probe_live, other=0)
        document = tl.load(
            source_documents + bounded, mask=probe_live, other=0
        )
        ordinal = tl.load(source_ordinals + bounded, mask=probe_live, other=0)
        before = (scale < query_scale) | (
            (scale == query_scale)
            & (
                (document < query_document)
                | (
                    (document == query_document)
                    & (ordinal < query_ordinal)
                )
            )
        )
        lower = tl.where(probe_live & before, middle + 1, lower)
        upper = tl.where(probe_live & ~before, middle, upper)
    bounded = tl.minimum(lower, SOURCE_CAPACITY - 1)
    scale = tl.load(source_scales + bounded, mask=lower < source_count, other=-1)
    document = tl.load(
        source_documents + bounded, mask=lower < source_count, other=-1
    )
    ordinal = tl.load(
        source_ordinals + bounded, mask=lower < source_count, other=-1
    )
    present = (
        (lower < source_count)
        & (scale == query_scale)
        & (document == query_document)
        & (ordinal == query_ordinal)
    )
    return bounded, present


@triton.jit
def _zero_matrix_kernel(
    values,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    tl.store(
        values + row * WIDTH + columns,
        0.0,
        mask=(row < ROWS) & (columns < WIDTH),
    )


@triton.jit
def _zero_scalar_kernel(value):
    tl.store(value, 0)



__all__ = [
    "_JOIN_MAX_PROGRAMS",
    "_locate_address",
    "_row_program_count",
    "_zero_matrix_kernel",
    "_zero_scalar_kernel",
]
