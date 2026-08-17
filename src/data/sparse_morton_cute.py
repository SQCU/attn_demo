"""Shared CuTe arithmetic for compact rectangular Morton coordinates."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int64


MORTON_BITS = 31


@cute.jit
def compact_rectangular_morton_rank(
    row: Int64,
    column: Int64,
    height: Int64,
    width: Int64,
):
    """Map one rectangular coordinate to its compact Morton rank."""

    rank = Int64(0)
    local_row = row
    local_column = column
    local_height = height
    local_width = width
    for step in cutlass.range(MORTON_BITS, unroll_full=True):
        bit = Int64(MORTON_BITS - 1 - step)
        half = Int64(1) << bit
        upper = cutlass.min(cutlass.max(local_height, Int64(0)), half)
        lower = cutlass.min(
            cutlass.max(local_height - half, Int64(0)), half
        )
        left = cutlass.min(cutlass.max(local_width, Int64(0)), half)
        right = cutlass.min(
            cutlass.max(local_width - half, Int64(0)), half
        )
        down = local_row >= half
        rightward = local_column >= half
        child = Int64(0)
        if rightward:
            child = child + Int64(1)
        if down:
            child = child + Int64(2)
        if child >= 1:
            rank = rank + upper * left
        if child >= 2:
            rank = rank + upper * right
        if child >= 3:
            rank = rank + lower * left
        if down:
            local_row = local_row - half
            local_height = lower
        else:
            local_height = upper
        if rightward:
            local_column = local_column - half
            local_width = right
        else:
            local_width = left
    return rank


@cute.jit
def inverse_compact_rectangular_morton(
    rank: Int64,
    height: Int64,
    width: Int64,
):
    """Map one compact Morton rank to its rectangular coordinate."""

    row = Int64(0)
    column = Int64(0)
    local_height = height
    local_width = width
    remaining = rank
    for step in cutlass.range(MORTON_BITS, unroll_full=True):
        bit = Int64(MORTON_BITS - 1 - step)
        half = Int64(1) << bit
        upper = cutlass.min(cutlass.max(local_height, Int64(0)), half)
        lower = cutlass.min(
            cutlass.max(local_height - half, Int64(0)), half
        )
        left = cutlass.min(cutlass.max(local_width, Int64(0)), half)
        right = cutlass.min(
            cutlass.max(local_width - half, Int64(0)), half
        )
        upper_left = upper * left
        upper_right = upper * right
        lower_left = lower * left
        choose_right = remaining >= upper_left
        after_left = remaining - upper_left
        choose_lower_left = choose_right and after_left >= upper_right
        after_upper = after_left - upper_right
        choose_lower_right = (
            choose_lower_left and after_upper >= lower_left
        )
        down = choose_lower_left
        rightward = choose_right and not choose_lower_left
        rightward = rightward or choose_lower_right
        remaining = (
            remaining
            if not choose_right
            else (
                after_left
                if not choose_lower_left
                else (
                    after_upper
                    if not choose_lower_right
                    else after_upper - lower_left
                )
            )
        )
        row = row + (half if down else Int64(0))
        column = column + (half if rightward else Int64(0))
        local_height = lower if down else upper
        local_width = right if rightward else left
    return row, column


__all__ = [
    "MORTON_BITS",
    "compact_rectangular_morton_rank",
    "inverse_compact_rectangular_morton",
]
