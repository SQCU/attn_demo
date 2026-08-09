"""Fixed-Q lexicographic lookup for packed sparse document rows."""

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _sparse_ordered_lookup_kernel(
        query_document_ids,
        query_ordinals,
        source_document_ids,
        source_ordinals,
        source_positions,
        matched_output,
        query_count,
        source_count,
        BLOCK: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
    ):
        query = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = query < query_count
        query_document = tl.load(
            query_document_ids + query,
            mask=active,
            other=0,
        ).to(tl.int64)
        query_ordinal = tl.load(
            query_ordinals + query,
            mask=active,
            other=0,
        ).to(tl.int64)
        lower = tl.zeros((BLOCK,), dtype=tl.int64)
        upper = source_count + tl.zeros((BLOCK,), dtype=tl.int64)
        for _ in tl.static_range(0, SEARCH_STEPS):
            middle = (lower + upper) >> 1
            candidate = tl.minimum(middle, source_count - 1)
            candidate_document = tl.load(
                source_document_ids + candidate,
                mask=active,
                other=0,
            ).to(tl.int64)
            candidate_ordinal = tl.load(
                source_ordinals + candidate,
                mask=active,
                other=0,
            ).to(tl.int64)
            precedes = (candidate_document < query_document) | (
                (candidate_document == query_document)
                & (candidate_ordinal < query_ordinal)
            )
            lower = tl.where(precedes, middle + 1, lower)
            upper = tl.where(precedes, upper, middle)
        candidate = tl.minimum(lower, source_count - 1)
        candidate_document = tl.load(
            source_document_ids + candidate,
            mask=active,
            other=0,
        ).to(tl.int64)
        candidate_ordinal = tl.load(
            source_ordinals + candidate,
            mask=active,
            other=0,
        ).to(tl.int64)
        matched = (
            (lower < source_count)
            & (candidate_document == query_document)
            & (candidate_ordinal == query_ordinal)
        )
        tl.store(source_positions + query, candidate, mask=active)
        tl.store(matched_output + query, matched, mask=active)

    @triton.jit
    def _sparse_scale_ordered_lookup_kernel(
        query_scale_ids,
        query_document_ids,
        query_ordinals,
        source_scale_ids,
        source_document_ids,
        source_ordinals,
        source_positions,
        matched_output,
        query_count,
        source_count,
        BLOCK: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
    ):
        query = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = query < query_count
        query_scale = tl.load(query_scale_ids + query, mask=active, other=0).to(tl.int64)
        query_document = tl.load(query_document_ids + query, mask=active, other=0).to(tl.int64)
        query_ordinal = tl.load(query_ordinals + query, mask=active, other=0).to(tl.int64)
        lower = tl.zeros((BLOCK,), dtype=tl.int64)
        upper = source_count + tl.zeros((BLOCK,), dtype=tl.int64)
        for _ in tl.static_range(0, SEARCH_STEPS):
            middle = (lower + upper) >> 1
            candidate = tl.minimum(middle, source_count - 1)
            candidate_scale = tl.load(source_scale_ids + candidate, mask=active, other=0).to(tl.int64)
            candidate_document = tl.load(source_document_ids + candidate, mask=active, other=0).to(tl.int64)
            candidate_ordinal = tl.load(source_ordinals + candidate, mask=active, other=0).to(tl.int64)
            precedes = (candidate_scale < query_scale) | (
                (candidate_scale == query_scale)
                & ((candidate_document < query_document) | (
                    (candidate_document == query_document)
                    & (candidate_ordinal < query_ordinal)
                ))
            )
            lower = tl.where(precedes, middle + 1, lower)
            upper = tl.where(precedes, upper, middle)
        candidate = tl.minimum(lower, source_count - 1)
        candidate_scale = tl.load(source_scale_ids + candidate, mask=active, other=0).to(tl.int64)
        candidate_document = tl.load(source_document_ids + candidate, mask=active, other=0).to(tl.int64)
        candidate_ordinal = tl.load(source_ordinals + candidate, mask=active, other=0).to(tl.int64)
        matched = (
            (lower < source_count)
            & (candidate_scale == query_scale)
            & (candidate_document == query_document)
            & (candidate_ordinal == query_ordinal)
        )
        tl.store(source_positions + query, candidate, mask=active)
        tl.store(matched_output + query, matched, mask=active)


def _torch_sparse_ordered_lookup(
    query_document_ids: torch.Tensor,
    query_ordinals: torch.Tensor,
    source_document_ids: torch.Tensor,
    source_ordinals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized lower-bound search without sorting or densifying."""

    query_count = query_ordinals.shape[0]
    source_count = source_ordinals.shape[0]
    if source_count == 0:
        return (
            torch.zeros(
                query_count,
                dtype=torch.int64,
                device=query_ordinals.device,
            ),
            torch.zeros(
                query_count,
                dtype=torch.bool,
                device=query_ordinals.device,
            ),
        )
    lower = torch.zeros(
        query_count,
        dtype=torch.int64,
        device=query_ordinals.device,
    )
    upper = torch.full_like(lower, source_count)
    for _ in range(source_count.bit_length()):
        middle = (lower + upper).bitwise_right_shift(1)
        candidate_indices = middle.clamp_max(source_count - 1)
        candidate_documents = source_document_ids.index_select(
            0,
            candidate_indices,
        )
        candidate_ordinals = source_ordinals.index_select(
            0,
            candidate_indices,
        )
        candidate_precedes_query = candidate_documents.lt(
            query_document_ids
        ) | (
            candidate_documents.eq(query_document_ids)
            & candidate_ordinals.lt(query_ordinals)
        )
        lower = torch.where(candidate_precedes_query, middle + 1, lower)
        upper = torch.where(candidate_precedes_query, upper, middle)
    candidate_indices = lower.clamp_max(source_count - 1)
    matched = lower.lt(source_count) & source_document_ids.index_select(
        0,
        candidate_indices,
    ).eq(query_document_ids) & source_ordinals.index_select(
        0,
        candidate_indices,
    ).eq(query_ordinals)
    return candidate_indices, matched


def sparse_ordered_lookup(
    query_document_ids: torch.Tensor,
    query_ordinals: torch.Tensor,
    source_document_ids: torch.Tensor,
    source_ordinals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lookup ordered `(document, ordinal)` keys with fixed-Q outputs."""

    query_count = query_ordinals.shape[0]
    source_count = source_ordinals.shape[0]
    if source_count == 0 or query_count == 0:
        return _torch_sparse_ordered_lookup(
            query_document_ids,
            query_ordinals,
            source_document_ids,
            source_ordinals,
        )
    if query_ordinals.is_cuda:
        if not _HAS_TRITON:
            raise RuntimeError("CUDA sparse lookup requires its Triton kernel")
        if source_count > 1 << 32:
            raise ValueError("CUDA sparse lookup exceeds its 32-bit search")
        if not all(tensor.is_contiguous() for tensor in (
            query_document_ids,
            query_ordinals,
            source_document_ids,
            source_ordinals,
        )):
            raise ValueError("CUDA sparse lookup requires contiguous rows")
        source_positions = torch.empty_like(
            query_ordinals,
            dtype=torch.int64,
        )
        matched = torch.empty_like(query_ordinals, dtype=torch.bool)
        block = 128
        _sparse_ordered_lookup_kernel[
            (triton.cdiv(query_count, block),)
        ](
            query_document_ids,
            query_ordinals,
            source_document_ids,
            source_ordinals,
            source_positions,
            matched,
            query_count,
            source_count,
            BLOCK=block,
            SEARCH_STEPS=32,
            num_warps=4,
        )
        return source_positions, matched
    # CPU lookup supports source-owned preparation and analysis only.  CUDA
    # training never dispatches through this alternate implementation.
    return _torch_sparse_ordered_lookup(
        query_document_ids,
        query_ordinals,
        source_document_ids,
        source_ordinals,
    )


def sparse_scale_ordered_lookup(
    query_scale_ids: torch.Tensor,
    query_document_ids: torch.Tensor,
    query_ordinals: torch.Tensor,
    source_scale_ids: torch.Tensor,
    source_document_ids: torch.Tensor,
    source_ordinals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lookup flat `(scale, document, ordinal)` keys without scale views."""

    query_count = query_ordinals.shape[0]
    source_count = source_ordinals.shape[0]
    if source_count == 0:
        return (
            torch.zeros_like(query_ordinals, dtype=torch.int64),
            torch.zeros_like(query_ordinals, dtype=torch.bool),
        )
    if query_ordinals.is_cuda:
        if not _HAS_TRITON:
            raise RuntimeError("CUDA sparse lookup requires its Triton kernel")
        source_positions = torch.empty_like(query_ordinals, dtype=torch.int64)
        matched = torch.empty_like(query_ordinals, dtype=torch.bool)
        block = 128
        _sparse_scale_ordered_lookup_kernel[(triton.cdiv(query_count, block),)](
            query_scale_ids,
            query_document_ids,
            query_ordinals,
            source_scale_ids,
            source_document_ids,
            source_ordinals,
            source_positions,
            matched,
            query_count,
            source_count,
            BLOCK=block,
            SEARCH_STEPS=64,
            num_warps=4,
        )
        return source_positions, matched
    lower = torch.zeros_like(query_ordinals, dtype=torch.int64)
    upper = torch.full_like(lower, source_count)
    for _ in range(source_count.bit_length()):
        middle = (lower + upper).bitwise_right_shift(1)
        candidate = middle.clamp_max(source_count - 1)
        candidate_scale = source_scale_ids.index_select(0, candidate)
        candidate_document = source_document_ids.index_select(0, candidate)
        candidate_ordinal = source_ordinals.index_select(0, candidate)
        precedes = candidate_scale.lt(query_scale_ids) | (
            candidate_scale.eq(query_scale_ids)
            & (
                candidate_document.lt(query_document_ids)
                | (
                    candidate_document.eq(query_document_ids)
                    & candidate_ordinal.lt(query_ordinals)
                )
            )
        )
        lower = torch.where(precedes, middle + 1, lower)
        upper = torch.where(precedes, upper, middle)
    candidate = lower.clamp_max(source_count - 1)
    matched = (
        lower.lt(source_count)
        & source_scale_ids.index_select(0, candidate).eq(query_scale_ids)
        & source_document_ids.index_select(0, candidate).eq(query_document_ids)
        & source_ordinals.index_select(0, candidate).eq(query_ordinals)
    )
    return candidate, matched


__all__ = ["sparse_ordered_lookup", "sparse_scale_ordered_lookup"]
