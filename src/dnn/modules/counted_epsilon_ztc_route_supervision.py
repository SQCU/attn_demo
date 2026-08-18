"""Differentiable counted epsilon-ZTC route supervision operation."""

from __future__ import annotations

import torch
import triton

from .epsilon_ztc_mask_logits_triton import CountedEpsilonZTCMaskWorkspace
from .counted_epsilon_ztc_route_supervision_forward import _route_supervision_forward_kernel
from .counted_epsilon_ztc_route_supervision_backward import _route_supervision_backward_kernel
from .counted_epsilon_ztc_route_supervision_primitives import (
    _invert_source_to_sequence_kernel,
)

class _CountedRouteSupervision(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        locations,
        precisions,
        source_to_sequence,
        document_log_epsilon,
        target_documents,
        target_log_critical_epsilon,
        target_logical_count,
        workspace,
    ):
        location_gradient = workspace.location_gradient
        precision_gradient = workspace.precision_gradient
        compiling = torch.compiler.is_compiling()
        # Compile-visible path: the inverted map and the gradient carriers are
        # fresh tensors instead of arena aliases (Inductor cannot functionalize
        # kernels that write caller-owned arena storage).
        sequence_to_source = (
            torch.zeros_like(workspace.sequence_to_source)
            if compiling
            else workspace.sequence_to_source
        )
        nll_sum = torch.zeros((), dtype=torch.float32, device=locations.device)
        correct_count = torch.zeros(
            (), dtype=torch.int64, device=locations.device
        )
        supervised_count = torch.zeros_like(correct_count)
        ctx.mark_non_differentiable(correct_count, supervised_count)
        row_programs = triton.cdiv(location_gradient.shape[0], 128)
        _invert_source_to_sequence_kernel[(row_programs,)](
            source_to_sequence,
            target_logical_count,
            sequence_to_source,
            CARRIER_CAPACITY=location_gradient.shape[0],
            BLOCK=128,
        )
        _route_supervision_forward_kernel[(row_programs,)](
            locations,
            precisions,
            sequence_to_source,
            document_log_epsilon,
            target_documents,
            target_log_critical_epsilon,
            target_logical_count,
            nll_sum,
            correct_count,
            supervised_count,
            CARRIER_CAPACITY=location_gradient.shape[0],
            BLOCK=128,
        )
        ctx.save_for_backward(
            locations,
            precisions,
            sequence_to_source,
            document_log_epsilon,
            target_documents,
            target_log_critical_epsilon,
            target_logical_count,
        )
        ctx.row_capacity = location_gradient.shape[0]
        ctx.location_gradient = None if compiling else location_gradient
        ctx.precision_gradient = None if compiling else precision_gradient
        ctx.gradient_geometry = (
            (tuple(location_gradient.shape), location_gradient.dtype),
            (tuple(precision_gradient.shape), precision_gradient.dtype),
        )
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
        source_to_sequence = operands[2]
        target_operands = operands[3:]
        row_programs = triton.cdiv(ctx.row_capacity, 128)
        if torch.compiler.is_compiling() or ctx.location_gradient is None:
            (location_shape, location_dtype), (precision_shape, precision_dtype) = (
                ctx.gradient_geometry
            )
            location_gradient = torch.zeros(
                location_shape, dtype=location_dtype, device=locations.device
            )
            precision_gradient = torch.zeros(
                precision_shape, dtype=precision_dtype, device=locations.device
            )
        else:
            location_gradient = ctx.location_gradient
            precision_gradient = ctx.precision_gradient
        _route_supervision_backward_kernel[(row_programs,)](
            locations,
            precisions,
            source_to_sequence,
            *target_operands,
            nll_gradient,
            location_gradient,
            precision_gradient,
            CARRIER_CAPACITY=ctx.row_capacity,
            BLOCK=128,
        )
        return (
            location_gradient,
            precision_gradient,
        ) + (None,) * 6


def counted_route_supervision(
    locations: torch.Tensor,
    precisions: torch.Tensor,
    source_to_sequence: torch.Tensor,
    document_log_epsilon: torch.Tensor,
    target_documents: torch.Tensor,
    target_log_critical_epsilon: torch.Tensor,
    target_logical_count: torch.Tensor,
    workspace: CountedEpsilonZTCMaskWorkspace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Direct GT categorical objective over one counted address slab."""

    return _CountedRouteSupervision.apply(
        locations,
        precisions,
        source_to_sequence,
        document_log_epsilon,
        target_documents,
        target_log_critical_epsilon,
        target_logical_count,
        workspace,
    )



__all__ = ["counted_route_supervision"]
