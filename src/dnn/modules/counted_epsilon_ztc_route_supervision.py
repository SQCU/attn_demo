"""Differentiable counted epsilon-ZTC route supervision operation."""

from __future__ import annotations

import torch
import triton

from .epsilon_ztc_mask_logits_triton import CountedEpsilonZTCMaskWorkspace
from .counted_epsilon_ztc_route_supervision_forward import _route_supervision_forward_kernel
from .counted_epsilon_ztc_route_supervision_backward import _route_supervision_backward_kernel

class _CountedRouteSupervision(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        locations,
        precisions,
        scales,
        documents,
        ordinals,
        row_base,
        logical_count,
        document_log_epsilon,
        target_documents,
        target_scales,
        target_ordinals,
        target_log_critical_epsilon,
        target_logical_count,
        workspace,
    ):
        location_gradient = workspace.location_gradient
        precision_gradient = workspace.precision_gradient
        nll_sum = torch.zeros((), dtype=torch.float32, device=locations.device)
        correct_count = torch.zeros(
            (), dtype=torch.int64, device=locations.device
        )
        supervised_count = torch.zeros_like(correct_count)
        ctx.mark_non_differentiable(correct_count, supervised_count)
        row_programs = triton.cdiv(location_gradient.shape[0], 128)
        _route_supervision_forward_kernel[(row_programs,)](
            locations,
            precisions,
            scales,
            documents,
            ordinals,
            row_base,
            logical_count,
            document_log_epsilon,
            target_documents,
            target_scales,
            target_ordinals,
            target_log_critical_epsilon,
            target_logical_count,
            nll_sum,
            correct_count,
            supervised_count,
            ROW_CAPACITY=location_gradient.shape[0],
            TARGET_CAPACITY=target_ordinals.shape[0],
            SEARCH_STEPS=32,
            BLOCK=128,
        )
        ctx.save_for_backward(
            locations,
            precisions,
            scales,
            documents,
            ordinals,
            row_base,
            logical_count,
            document_log_epsilon,
            target_documents,
            target_scales,
            target_ordinals,
            target_log_critical_epsilon,
            target_logical_count,
        )
        ctx.row_capacity = location_gradient.shape[0]
        ctx.location_gradient = location_gradient
        ctx.precision_gradient = precision_gradient
        return nll_sum, correct_count, supervised_count

    @staticmethod
    def backward(
        ctx,
        nll_gradient,
        _correct_gradient,
        _count_gradient,
    ):
        operands = ctx.saved_tensors
        locations, precisions = operands[:2]
        scales, documents, ordinals, row_base, logical_count = operands[2:7]
        document_log_epsilon = operands[7]
        target_operands = operands[8:]
        target_ordinals = target_operands[2]
        row_programs = triton.cdiv(ctx.row_capacity, 128)
        _route_supervision_backward_kernel[(row_programs,)](
            locations,
            precisions,
            scales,
            documents,
            ordinals,
            row_base,
            logical_count,
            document_log_epsilon,
            *target_operands,
            nll_gradient,
            ctx.location_gradient,
            ctx.precision_gradient,
            ROW_CAPACITY=ctx.row_capacity,
            TARGET_CAPACITY=target_ordinals.shape[0],
            SEARCH_STEPS=32,
            BLOCK=128,
        )
        return (
            ctx.location_gradient,
            ctx.precision_gradient,
        ) + (None,) * 12


def counted_route_supervision(
    locations: torch.Tensor,
    precisions: torch.Tensor,
    scales: torch.Tensor,
    documents: torch.Tensor,
    ordinals: torch.Tensor,
    row_base: torch.Tensor,
    logical_count: torch.Tensor,
    document_log_epsilon: torch.Tensor,
    target_documents: torch.Tensor,
    target_scales: torch.Tensor,
    target_ordinals: torch.Tensor,
    target_log_critical_epsilon: torch.Tensor,
    target_logical_count: torch.Tensor,
    workspace: CountedEpsilonZTCMaskWorkspace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Direct GT categorical objective over one counted address slab."""

    return _CountedRouteSupervision.apply(
        locations,
        precisions,
        scales,
        documents,
        ordinals,
        row_base,
        logical_count,
        document_log_epsilon,
        target_documents,
        target_scales,
        target_ordinals,
        target_log_critical_epsilon,
        target_logical_count,
        workspace,
    )



__all__ = ["counted_route_supervision"]
