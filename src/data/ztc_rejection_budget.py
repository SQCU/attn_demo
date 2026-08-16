"""Counted scatter/gather kernels for sampled rejection budgets."""

import torch
import triton
import triton.language as tl

from .ztc_rejection import REJECTION_TIEBREAK_STREAM, _UNIFORM24_SCALE

@triton.jit
def _triton_mix_u64(value):
    value ^= value >> 30
    value *= tl.full(value.shape, 0xBF58476D1CE4E5B9, tl.uint64)
    value ^= value >> 27
    value *= tl.full(value.shape, 0x94D049BB133111EB, tl.uint64)
    value ^= value >> 31
    return value


@triton.jit
def _count_rejection_candidates_kernel(
    selected_masks,
    document_ids,
    scale_ids,
    row_base,
    logical_row_count,
    candidate_counts,
    document_capacity,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    terminal = tl.minimum(tl.load(logical_row_count), ROW_CAPACITY)
    live = row < terminal
    base = tl.load(row_base)
    document = tl.load(document_ids + base + row, mask=live, other=0)
    scale = tl.load(scale_ids + base + row, mask=live, other=0)
    selected = tl.load(selected_masks + row, mask=live, other=0).to(tl.int32)
    count = (
        (selected & 1)
        + ((selected >> 1) & 1)
        + ((selected >> 2) & 1)
        + ((selected >> 3) & 1)
    )
    tl.atomic_add(
        candidate_counts + scale * document_capacity + document,
        count,
        mask=live,
    )


@triton.jit
def _sample_rejection_budget_kernel(
    selected_masks,
    document_ids,
    scale_ids,
    ordinals,
    row_base,
    logical_row_count,
    budgets,
    tiebreak_seeds,
    candidate_counts,
    document_capacity,
    budget_minimum_scale,
    tiebreak_stream,
    uniform_scale,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    terminal = tl.minimum(tl.load(logical_row_count), ROW_CAPACITY)
    live = row < terminal
    base = tl.load(row_base)
    document = tl.load(document_ids + base + row, mask=live, other=0)
    scale = tl.load(scale_ids + base + row, mask=live, other=0)
    ordinal = tl.load(ordinals + base + row, mask=live, other=0)
    selected = tl.load(selected_masks + row, mask=live, other=0).to(tl.int32)
    budget = tl.load(budgets + document, mask=live, other=-1).to(tl.int64)
    candidates = tl.load(
        candidate_counts + scale * document_capacity + document,
        mask=live,
        other=1,
    ).to(tl.float32)
    probability = tl.minimum(
        1.0,
        tl.maximum(budget.to(tl.float32), 0.0) / tl.maximum(candidates, 1.0),
    )
    unconstrained = (budget < 0) | (scale + 1 < budget_minimum_scale)
    seed = tl.load(tiebreak_seeds + document, mask=live, other=0).to(tl.uint64)
    output = tl.zeros(row.shape, tl.int32)
    for slot in range(4):
        child = tl.where(scale == 0, ordinal, ordinal * 4 + slot).to(tl.uint64)
        counter = (
            seed
            ^ child
            ^ (scale + 1).to(tl.uint64)
            ^ tiebreak_stream.to(tl.uint64)
        )
        draw = ((_triton_mix_u64(counter) >> 40) & 0xFFFFFF).to(tl.float32)
        draw *= uniform_scale
        keep = unconstrained | (draw < probability)
        bit_live = (((selected >> slot) & 1) != 0) & keep
        output |= bit_live.to(tl.int32) << slot
    tl.store(selected_masks + row, output, mask=live)


def apply_counted_rejection_budget(
    *,
    selected_masks: torch.Tensor,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    row_base: torch.Tensor,
    logical_row_count: torch.Tensor,
    budgets: torch.Tensor,
    tiebreak_seeds: torch.Tensor,
    candidate_counts: torch.Tensor,
    budget_minimum_scale: int,
) -> None:
    """Sample one expected per-scale row budget without sorting or host work."""

    candidate_counts.zero_()
    row_capacity = selected_masks.shape[0]
    document_capacity = budgets.shape[0]
    grid = (triton.cdiv(row_capacity, 128),)
    _count_rejection_candidates_kernel[grid](
        selected_masks,
        document_ids,
        scale_ids,
        row_base,
        logical_row_count,
        candidate_counts,
        document_capacity,
        ROW_CAPACITY=row_capacity,
        BLOCK=128,
    )
    _sample_rejection_budget_kernel[grid](
        selected_masks,
        document_ids,
        scale_ids,
        ordinals,
        row_base,
        logical_row_count,
        budgets,
        tiebreak_seeds,
        candidate_counts,
        document_capacity,
        budget_minimum_scale,
        REJECTION_TIEBREAK_STREAM,
        _UNIFORM24_SCALE,
        ROW_CAPACITY=row_capacity,
        BLOCK=128,
    )



__all__ = ["apply_counted_rejection_budget"]

