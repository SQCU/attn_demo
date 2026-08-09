"""Triton lexicographic joins over stable-capacity sparse row slabs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sparse_ordered_lookup_kernel(
    query_document_ids,
    query_ordinals,
    source_document_ids,
    source_ordinals,
    logical_query_count,
    logical_source_count,
    source_positions,
    matched_output,
    QUERY_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    query = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = query < QUERY_CAPACITY
    query_count = tl.load(logical_query_count).to(tl.int64)
    source_count = tl.load(logical_source_count).to(tl.int64)
    active = in_bounds & (query < query_count)
    source_live = source_count > 0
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
        candidate_document = tl.load(
            source_document_ids + candidate, mask=load, other=0
        ).to(tl.int64)
        candidate_ordinal = tl.load(
            source_ordinals + candidate, mask=load, other=0
        ).to(tl.int64)
        precedes = (candidate_document < query_document) | (
            (candidate_document == query_document)
            & (candidate_ordinal < query_ordinal)
        )
        lower = tl.where(active & precedes, middle + 1, lower)
        upper = tl.where(active & ~precedes, middle, upper)
    candidate = tl.maximum(0, tl.minimum(lower, source_count - 1))
    load = active & source_live
    candidate_document = tl.load(
        source_document_ids + candidate, mask=load, other=0
    ).to(tl.int64)
    candidate_ordinal = tl.load(
        source_ordinals + candidate, mask=load, other=0
    ).to(tl.int64)
    matched = (
        load
        & (lower < source_count)
        & (candidate_document == query_document)
        & (candidate_ordinal == query_ordinal)
    )
    tl.store(source_positions + query, tl.where(active, candidate, 0), mask=in_bounds)
    tl.store(matched_output + query, matched, mask=in_bounds)


@triton.jit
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
    QUERY_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    query = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = query < QUERY_CAPACITY
    query_count = tl.load(logical_query_count).to(tl.int64)
    source_count = tl.load(logical_source_count).to(tl.int64)
    active = in_bounds & (query < query_count)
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
    tl.store(source_positions + query, tl.where(active, candidate, 0), mask=in_bounds)
    tl.store(matched_output + query, matched, mask=in_bounds)


def sparse_ordered_lookup(
    query_document_ids: torch.Tensor,
    query_ordinals: torch.Tensor,
    source_document_ids: torch.Tensor,
    source_ordinals: torch.Tensor,
    *,
    logical_query_count: torch.Tensor,
    logical_source_count: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Join ordered `(document, ordinal)` slabs up to device row counts."""

    source_positions = torch.empty_like(query_ordinals, dtype=torch.int64)
    matched = torch.empty_like(query_ordinals, dtype=torch.bool)
    block = 128
    _sparse_ordered_lookup_kernel[(triton.cdiv(query_ordinals.shape[0], block),)](
        query_document_ids,
        query_ordinals,
        source_document_ids,
        source_ordinals,
        logical_query_count,
        logical_source_count,
        source_positions,
        matched,
        QUERY_CAPACITY=query_ordinals.shape[0],
        BLOCK=block,
        SEARCH_STEPS=32,
        num_warps=4,
    )
    return source_positions, matched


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Join ordered `(scale, document, ordinal)` device-counted slabs."""

    source_positions = torch.empty_like(query_ordinals, dtype=torch.int64)
    matched = torch.empty_like(query_ordinals, dtype=torch.bool)
    block = 128
    _sparse_scale_ordered_lookup_kernel[(
        triton.cdiv(query_ordinals.shape[0], block),
    )](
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
        QUERY_CAPACITY=query_ordinals.shape[0],
        BLOCK=block,
        SEARCH_STEPS=32,
        num_warps=4,
    )
    return source_positions, matched


__all__ = ["sparse_ordered_lookup", "sparse_scale_ordered_lookup"]
