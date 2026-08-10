"""Triton lexicographic joins over stable-capacity sparse row slabs."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


_LOOKUP_BLOCK = 128
_LOOKUP_MAX_PROGRAMS = 128


@dataclass(slots=True)
class SparseOrderedLookupWorkspace:
    """Caller-owned output storage for one capacity-sized ordered join.

    Only the device-terminal prefix is rewritten by each invocation. Consumers
    must carry the same terminal; the physical suffix deliberately remains
    uninitialized or stale.
    """

    source_positions: torch.Tensor
    matched: torch.Tensor


def allocate_sparse_ordered_lookup_workspace(
    reference: torch.Tensor,
    *,
    query_capacity: int,
) -> SparseOrderedLookupWorkspace:
    """Allocate ordered-join carriers once at the outer capacity boundary."""

    return SparseOrderedLookupWorkspace(
        source_positions=torch.empty(
            query_capacity,
            dtype=torch.int64,
            device=reference.device,
        ),
        matched=torch.empty(
            query_capacity,
            dtype=torch.bool,
            device=reference.device,
        ),
    )


@triton.jit(
    do_not_specialize=["QUERY_CAPACITY", "SOURCE_CAPACITY"],
    do_not_specialize_on_alignment=["QUERY_CAPACITY", "SOURCE_CAPACITY"],
)
def _sparse_scale_ordered_lookup_kernel(
    query_scale_ids,
    query_document_ids,
    query_ordinals,
    source_scale_ids,
    source_document_ids,
    source_ordinals,
    logical_query_count,
    logical_source_count,
    source_positions,
    matched_output,
    QUERY_CAPACITY,
    SOURCE_CAPACITY,
    BLOCK: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    query_count = tl.minimum(
        tl.maximum(tl.load(logical_query_count).to(tl.int64), 0),
        QUERY_CAPACITY,
    )
    source_count = tl.minimum(
        tl.maximum(tl.load(logical_source_count).to(tl.int64), 0),
        SOURCE_CAPACITY,
    )
    query_start = tl.program_id(0) * BLOCK
    query_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while query_start < query_count:
        query = query_start + lanes
        active = query < query_count
        source_live = source_count > 0
        query_scale = tl.load(
            query_scale_ids + query, mask=active, other=0
        ).to(tl.int64)
        query_document = tl.load(
            query_document_ids + query, mask=active, other=0
        ).to(tl.int64)
        query_ordinal = tl.load(
            query_ordinals + query, mask=active, other=0
        ).to(tl.int64)
        lower = tl.zeros((BLOCK,), dtype=tl.int64)
        upper = source_count + tl.zeros((BLOCK,), dtype=tl.int64)
        for _ in tl.static_range(0, SEARCH_STEPS):
            middle = (lower + upper) >> 1
            candidate = tl.maximum(0, tl.minimum(middle, source_count - 1))
            load = active & source_live
            candidate_scale = tl.load(
                source_scale_ids + candidate, mask=load, other=0
            ).to(tl.int64)
            candidate_document = tl.load(
                source_document_ids + candidate, mask=load, other=0
            ).to(tl.int64)
            candidate_ordinal = tl.load(
                source_ordinals + candidate, mask=load, other=0
            ).to(tl.int64)
            precedes = (candidate_scale < query_scale) | (
                (candidate_scale == query_scale)
                & (
                    (candidate_document < query_document)
                    | (
                        (candidate_document == query_document)
                        & (candidate_ordinal < query_ordinal)
                    )
                )
            )
            lower = tl.where(active & precedes, middle + 1, lower)
            upper = tl.where(active & ~precedes, middle, upper)
        candidate = tl.maximum(0, tl.minimum(lower, source_count - 1))
        load = active & source_live
        candidate_scale = tl.load(
            source_scale_ids + candidate, mask=load, other=0
        ).to(tl.int64)
        candidate_document = tl.load(
            source_document_ids + candidate, mask=load, other=0
        ).to(tl.int64)
        candidate_ordinal = tl.load(
            source_ordinals + candidate, mask=load, other=0
        ).to(tl.int64)
        matched = (
            load
            & (lower < source_count)
            & (candidate_scale == query_scale)
            & (candidate_document == query_document)
            & (candidate_ordinal == query_ordinal)
        )
        tl.store(source_positions + query, candidate, mask=active)
        tl.store(matched_output + query, matched, mask=active)
        query_start += query_step


def sparse_scale_ordered_lookup(
    query_scale_ids: torch.Tensor,
    query_document_ids: torch.Tensor,
    query_ordinals: torch.Tensor,
    source_scale_ids: torch.Tensor,
    source_document_ids: torch.Tensor,
    source_ordinals: torch.Tensor,
    *,
    logical_query_count: torch.Tensor,
    logical_source_count: torch.Tensor,
    source_positions: torch.Tensor,
    matched: torch.Tensor,
) -> None:
    """Fill only the live prefix of a caller-owned ordered-join carrier."""

    query_capacity = query_ordinals.shape[0]
    source_capacity = source_ordinals.shape[0]
    program_count = max(
        1,
        min(
            _LOOKUP_MAX_PROGRAMS,
            triton.cdiv(query_capacity, _LOOKUP_BLOCK),
        ),
    )
    _sparse_scale_ordered_lookup_kernel[(program_count,)](
        query_scale_ids,
        query_document_ids,
        query_ordinals,
        source_scale_ids,
        source_document_ids,
        source_ordinals,
        logical_query_count,
        logical_source_count,
        source_positions,
        matched,
        QUERY_CAPACITY=query_capacity,
        SOURCE_CAPACITY=source_capacity,
        BLOCK=_LOOKUP_BLOCK,
        SEARCH_STEPS=32,
        num_warps=4,
    )


__all__ = [
    "SparseOrderedLookupWorkspace",
    "allocate_sparse_ordered_lookup_workspace",
    "sparse_scale_ordered_lookup",
]
