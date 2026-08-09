"""Counted frontier cross-entropy and metrics without a Kcap mask."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class CountedFrontierStatistics(NamedTuple):
    nll: torch.Tensor
    nll_by_scale: torch.Tensor
    accuracy: torch.Tensor
    predicted_live_fraction: torch.Tensor
    target_live_fraction: torch.Tensor
    estimator_selection_fraction: torch.Tensor
    predicted_mask_counts: torch.Tensor
    target_mask_counts: torch.Tensor


@triton.jit
def _frontier_statistics_kernel(
    logits,
    targets,
    selections,
    scale_offsets,
    logical_row_count,
    statistics,
    scale_nll,
    scale_counts,
    predicted_counts,
    target_counts,
    CATEGORY_COUNT: tl.constexpr,
    CATEGORY_BLOCK: tl.constexpr,
    SCALE_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    logical_rows = tl.load(logical_row_count).to(tl.int64)
    live = row < logical_rows
    categories = tl.arange(0, CATEGORY_BLOCK)
    category_live = categories < CATEGORY_COUNT
    row_logits = tl.load(
        logits + row * CATEGORY_COUNT + categories,
        mask=live & category_live,
        other=-float("inf"),
    ).to(tl.float32)
    target = tl.load(targets + row, mask=live, other=0).to(tl.int64)
    maximum = tl.max(row_logits, axis=0)
    log_normalizer = maximum + tl.log(
        tl.sum(tl.exp(row_logits - maximum), axis=0)
    )
    target_logit = tl.sum(
        tl.where(categories == target, row_logits, 0.0), axis=0
    )
    nll = log_normalizer - target_logit
    predicted = tl.argmax(row_logits, axis=0)
    selected = tl.load(selections + row, mask=live, other=0).to(tl.int32)
    scale = tl.zeros((), dtype=tl.int32)
    for candidate in tl.static_range(1, SCALE_COUNT):
        scale += (row >= tl.load(scale_offsets + candidate)).to(tl.int32)
    tl.atomic_add(statistics + 0, nll, mask=live)
    tl.atomic_add(statistics + 1, (predicted == target).to(tl.float32), mask=live)
    tl.atomic_add(statistics + 2, (predicted != 0).to(tl.float32), mask=live)
    tl.atomic_add(statistics + 3, (target != 0).to(tl.float32), mask=live)
    tl.atomic_add(statistics + 4, selected.to(tl.float32), mask=live)
    tl.atomic_add(scale_nll + scale, nll, mask=live)
    tl.atomic_add(scale_counts + scale, 1.0, mask=live)
    tl.atomic_add(predicted_counts + predicted, 1.0, mask=live)
    tl.atomic_add(target_counts + target, 1.0, mask=live)


@triton.jit
def _frontier_nll_backward_kernel(
    logits,
    targets,
    logical_row_count,
    nll_gradient,
    logits_gradient,
    ROW_CAPACITY: tl.constexpr,
    CATEGORY_COUNT: tl.constexpr,
    CATEGORY_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    categories = tl.arange(0, CATEGORY_BLOCK)
    logical_rows = tl.load(logical_row_count).to(tl.int64)
    row_live = row < ROW_CAPACITY
    live = row_live & (row < logical_rows)
    category_live = categories < CATEGORY_COUNT
    row_logits = tl.load(
        logits + row * CATEGORY_COUNT + categories,
        mask=live & category_live,
        other=-float("inf"),
    ).to(tl.float32)
    maximum = tl.max(row_logits, axis=0)
    probability = tl.exp(row_logits - maximum)
    probability /= tl.sum(probability, axis=0)
    target = tl.load(targets + row, mask=live, other=0).to(tl.int64)
    upstream = tl.load(nll_gradient).to(tl.float32)
    denominator = tl.maximum(logical_rows, 1).to(tl.float32)
    gradient = (
        probability - (categories == target).to(tl.float32)
    ) * upstream / denominator
    tl.store(
        logits_gradient + row * CATEGORY_COUNT + categories,
        tl.where(live, gradient, 0.0),
        mask=row_live & category_live,
    )


class _CountedFrontier(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        targets: torch.Tensor,
        selections: torch.Tensor,
        scale_offsets: torch.Tensor,
        logical_row_count: torch.Tensor,
    ):
        row_capacity, category_count = logits.shape
        scale_count = scale_offsets.shape[0] - 1
        statistics = torch.zeros(5, dtype=torch.float32, device=logits.device)
        scale_nll = torch.zeros(
            scale_count, dtype=torch.float32, device=logits.device
        )
        scale_counts = torch.zeros_like(scale_nll)
        predicted_counts = torch.zeros(
            category_count, dtype=torch.float32, device=logits.device
        )
        target_counts = torch.zeros_like(predicted_counts)
        _frontier_statistics_kernel[(row_capacity,)](
            logits,
            targets,
            selections,
            scale_offsets,
            logical_row_count,
            statistics,
            scale_nll,
            scale_counts,
            predicted_counts,
            target_counts,
            CATEGORY_COUNT=category_count,
            CATEGORY_BLOCK=triton.next_power_of_2(category_count),
            SCALE_COUNT=scale_count,
            num_warps=1,
        )
        denominator = logical_row_count.to(torch.float32).clamp_min(1.0)
        ctx.save_for_backward(logits, targets, logical_row_count)
        ctx.category_count = category_count
        return (
            statistics[0] / denominator,
            scale_nll / scale_counts.clamp_min(1.0),
            statistics[1:5] / denominator,
            predicted_counts,
            target_counts,
        )

    @staticmethod
    def backward(
        ctx,
        nll_gradient,
        _scale_nll_gradient,
        _fraction_gradient,
        _predicted_counts_gradient,
        _target_counts_gradient,
    ):
        logits, targets, logical_row_count = ctx.saved_tensors
        logits_gradient = torch.empty_like(logits)
        _frontier_nll_backward_kernel[(logits.shape[0],)](
            logits,
            targets,
            logical_row_count,
            nll_gradient,
            logits_gradient,
            ROW_CAPACITY=logits.shape[0],
            CATEGORY_COUNT=ctx.category_count,
            CATEGORY_BLOCK=triton.next_power_of_2(ctx.category_count),
            num_warps=1,
        )
        return logits_gradient, None, None, None, None


def counted_frontier_statistics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    selections: torch.Tensor,
    scale_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
) -> CountedFrontierStatistics:
    """Reduce one flat frontier trace in work proportional to logical rows."""

    nll, scale_nll, fractions, predicted_counts, target_counts = (
        _CountedFrontier.apply(
            logits,
            targets,
            selections,
            scale_offsets,
            logical_row_count,
        )
    )
    return CountedFrontierStatistics(
        nll=nll,
        nll_by_scale=scale_nll,
        accuracy=fractions[0],
        predicted_live_fraction=fractions[1],
        target_live_fraction=fractions[2],
        estimator_selection_fraction=fractions[3],
        predicted_mask_counts=predicted_counts,
        target_mask_counts=target_counts,
    )


__all__ = ["CountedFrontierStatistics", "counted_frontier_statistics"]
