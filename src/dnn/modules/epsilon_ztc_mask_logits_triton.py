"""Counted epsilon-ZTC policy-mask publication and gradient carriers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@triton.jit
def _forward_kernel(
    locations,
    precisions,
    document_ids,
    row_base,
    logical_row_count,
    document_log_epsilon,
    selected_masks,
    ROW_CAPACITY: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    base = tl.load(row_base)
    terminal = tl.minimum(tl.load(logical_row_count), ROW_CAPACITY)
    while start < terminal:
        row = start + tl.arange(0, BLOCK)
        live = row < terminal
        document = tl.load(document_ids + base + row, mask=live, other=0)
        epsilon = tl.load(document_log_epsilon + document, mask=live, other=0.0)
        selected = tl.zeros(row.shape, tl.int32)
        for edge in range(4):
            location = tl.load(locations + row * 4 + edge, mask=live, other=0.0)
            precision = tl.load(precisions + row * 4 + edge, mask=live, other=0.0)
            edge_logit = (location - epsilon) * precision
            selected |= (edge_logit > 0).to(tl.int32) << edge
        tl.store(selected_masks + row, selected, mask=live)
        start += ROW_PROGRAMS * BLOCK


@dataclass(slots=True)
class CountedEpsilonZTCMaskWorkspace:
    """One selected-mask carrier and stable per-scale supervision slots."""

    selected_masks: torch.Tensor
    location_gradient: torch.Tensor
    precision_gradient: torch.Tensor
    nll_sum: torch.Tensor
    correct_count: torch.Tensor
    supervised_count: torch.Tensor


def allocate_counted_epsilon_ztc_mask_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    scale_capacity: int,
    feature_dtype: torch.dtype,
) -> CountedEpsilonZTCMaskWorkspace:
    device = reference.device
    return CountedEpsilonZTCMaskWorkspace(
        selected_masks=torch.empty(
            row_capacity, dtype=torch.uint8, device=device
        ),
        location_gradient=torch.empty(
            row_capacity, 4, dtype=feature_dtype, device=device
        ),
        precision_gradient=torch.empty(
            row_capacity, 4, dtype=feature_dtype, device=device
        ),
        nll_sum=torch.zeros(
            scale_capacity, dtype=torch.float32, device=device
        ),
        correct_count=torch.zeros(
            scale_capacity, dtype=torch.int64, device=device
        ),
        supervised_count=torch.zeros(
            scale_capacity, dtype=torch.int64, device=device
        ),
    )


def fill_counted_epsilon_ztc_argmax_masks(
    locations: torch.Tensor,
    precisions: torch.Tensor,
    document_ids: torch.Tensor,
    row_base: torch.Tensor,
    logical_row_count: torch.Tensor,
    document_log_epsilon: torch.Tensor,
    selected_masks: torch.Tensor,
) -> None:
    """Publish deterministic estimator masks into the counted carrier."""

    row_capacity = locations.shape[0]
    row_programs = min(triton.cdiv(row_capacity, 128), 128)
    _forward_kernel[(row_programs,)](
        locations,
        precisions,
        document_ids,
        row_base,
        logical_row_count,
        document_log_epsilon,
        selected_masks,
        ROW_CAPACITY=row_capacity,
        ROW_PROGRAMS=row_programs,
        BLOCK=128,
    )


__all__ = [
    "CountedEpsilonZTCMaskWorkspace",
    "allocate_counted_epsilon_ztc_mask_workspace",
    "fill_counted_epsilon_ztc_argmax_masks",
]
