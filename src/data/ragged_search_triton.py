"""Shared device functions for binary search in packed ragged relations."""

import triton
import triton.language as tl


@triton.jit
def find_ragged_segment(offsets, segment_count, index, active):
    """Find the half-open offset segment containing each active index."""

    low = tl.zeros(index.shape, tl.int64)
    high = segment_count.to(tl.int64) + tl.zeros(index.shape, tl.int64)
    searching = active & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        stop = tl.load(offsets + middle + 1, mask=searching, other=0)
        before_stop = index < stop
        low = tl.where(searching & ~before_stop, middle + 1, low)
        high = tl.where(searching & before_stop, middle, high)
        searching = active & (low < high)
    return low


@triton.jit
def find_inclusive_prefix(prefix, segment_count, index, active):
    """Find the first packed inclusive-prefix entry exceeding each index."""

    low = tl.zeros(index.shape, tl.int64)
    high = segment_count.to(tl.int64) + tl.zeros(index.shape, tl.int64)
    searching = active & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        stop = tl.load(prefix + middle, mask=searching, other=0)
        before_stop = index < stop
        low = tl.where(searching & ~before_stop, middle + 1, low)
        high = tl.where(searching & before_stop, middle, high)
        searching = active & (low < high)
    return low


__all__ = ["find_inclusive_prefix", "find_ragged_segment"]
