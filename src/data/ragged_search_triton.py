"""Shared device functions for binary search in packed ragged relations."""

import triton
import triton.language as tl


@triton.jit
def binary_search_bounds(begin, limit, active):
    """Initialize int64 half-open search bounds and active lane mask."""

    low = tl.zeros(active.shape, tl.int64) + begin
    high = tl.zeros(active.shape, tl.int64) + limit
    return low, high, active & (low < high)


@triton.jit
def binary_search_midpoint(low, high):
    """Compute the overflow-safe midpoint of a half-open int64 interval."""

    return low + ((high - low) // 2)


@triton.jit
def binary_search_advance(low, high, middle, searching, advance, active):
    """Narrow [low, high) according to a lane-wise monotonicity predicate."""

    next_low = tl.where(searching & advance, middle + 1, low)
    next_high = tl.where(searching & ~advance, middle, high)
    return next_low, next_high, active & (next_low < next_high)


@triton.jit
def find_lower_bound(
    values,
    begin,
    limit,
    target,
    active,
    stride=1,
    index_offset=0,
    baseline=0,
    HAS_BASELINE: tl.constexpr = False,
    INCLUSIVE: tl.constexpr = False,
):
    """Find the first index in [begin, limit) failing the monotone predicate.

    When ``INCLUSIVE`` is False (lower bound), advances while
    ``probe < target``. When ``INCLUSIVE`` is True (upper bound), advances
    while ``probe <= target``. When ``HAS_BASELINE`` is True, subtracts
    ``baseline`` from each loaded value before comparing to ``target`` to
    preserve int64 overflow safety.
    """

    low, high, searching = binary_search_bounds(begin, limit, active)
    while tl.sum(searching.to(tl.int32)) > 0:
        middle = binary_search_midpoint(low, high)
        probe = tl.load(
            values + middle * stride + index_offset,
            mask=searching,
            other=0,
        )
        if HAS_BASELINE:
            probe = probe - baseline
        if INCLUSIVE:
            advance = probe <= target
        else:
            advance = probe < target
        low, high, searching = binary_search_advance(
            low, high, middle, searching, advance, active,
        )
    return low


@triton.jit
def find_ragged_segment(offsets, segment_count, index, active):
    """Find the half-open offset segment containing each active index."""

    return find_lower_bound(
        offsets,
        0,
        segment_count,
        index,
        active,
        index_offset=1,
        INCLUSIVE=True,
    )


@triton.jit
def find_inclusive_prefix(prefix, segment_count, index, active):
    """Find the first packed inclusive-prefix entry exceeding each index."""

    return find_lower_bound(
        prefix,
        0,
        segment_count,
        index,
        active,
        INCLUSIVE=True,
    )


__all__ = [
    "binary_search_advance",
    "binary_search_bounds",
    "binary_search_midpoint",
    "find_inclusive_prefix",
    "find_lower_bound",
    "find_ragged_segment",
]
