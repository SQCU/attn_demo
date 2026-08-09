"""Counted differentiable 16-way epsilon-ZTC mask likelihoods."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _log_sigmoid(value):
    return -tl.maximum(-value, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(value)))


@triton.jit
def _forward_kernel(
    locations,
    precisions,
    document_ids,
    row_base,
    logical_row_count,
    document_log_epsilon,
    output,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    category = tl.program_id(1)
    live = (row < ROW_CAPACITY) & (row < tl.load(logical_row_count))
    base = tl.load(row_base)
    document = tl.load(document_ids + base + row, mask=live, other=0)
    epsilon = tl.load(document_log_epsilon + document, mask=live, other=0.0)
    value = tl.zeros(row.shape, tl.float32)
    for edge in range(4):
        location = tl.load(locations + row * 4 + edge, mask=live, other=0.0)
        precision = tl.load(precisions + row * 4 + edge, mask=live, other=0.0)
        edge_logit = (location - epsilon) * precision
        bit = (category >> edge) & 1
        value += tl.where(
            bit != 0,
            _log_sigmoid(edge_logit),
            _log_sigmoid(-edge_logit),
        )
    tl.store(
        output + row * 16 + category,
        value,
        mask=live,
    )


@triton.jit
def _backward_kernel(
    output_gradient,
    locations,
    precisions,
    document_ids,
    row_base,
    logical_row_count,
    document_log_epsilon,
    location_gradient,
    precision_gradient,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    edge = tl.program_id(1)
    live = (row < ROW_CAPACITY) & (row < tl.load(logical_row_count))
    base = tl.load(row_base)
    document = tl.load(document_ids + base + row, mask=live, other=0)
    epsilon = tl.load(document_log_epsilon + document, mask=live, other=0.0)
    location = tl.load(locations + row * 4 + edge, mask=live, other=0.0)
    precision = tl.load(precisions + row * 4 + edge, mask=live, other=0.0)
    edge_logit = (location - epsilon) * precision
    positive_probability = 1.0 / (1.0 + tl.exp(-edge_logit))
    edge_gradient = tl.zeros(row.shape, tl.float32)
    for category in range(16):
        output_value_gradient = tl.load(
            output_gradient + row * 16 + category,
            mask=live,
            other=0.0,
        ).to(tl.float32)
        bit = (category >> edge) & 1
        derivative = tl.where(
            bit != 0,
            1.0 - positive_probability,
            -positive_probability,
        )
        edge_gradient += output_value_gradient * derivative
    tl.store(
        location_gradient + row * 4 + edge,
        edge_gradient * precision,
        mask=live,
    )
    tl.store(
        precision_gradient + row * 4 + edge,
        edge_gradient * (location - epsilon),
        mask=live,
    )


class _CountedMaskLogits(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        locations: torch.Tensor,
        precisions: torch.Tensor,
        document_ids: torch.Tensor,
        row_base: torch.Tensor,
        logical_row_count: torch.Tensor,
        document_log_epsilon: torch.Tensor,
    ) -> torch.Tensor:
        row_capacity = locations.shape[0]
        output = torch.empty(
            row_capacity, 16, dtype=torch.float32, device=locations.device
        )
        _forward_kernel[(triton.cdiv(row_capacity, 128), 16)](
            locations,
            precisions,
            document_ids,
            row_base,
            logical_row_count,
            document_log_epsilon,
            output,
            ROW_CAPACITY=row_capacity,
            BLOCK=128,
        )
        ctx.save_for_backward(
            locations,
            precisions,
            document_ids,
            row_base,
            logical_row_count,
            document_log_epsilon,
        )
        return output

    @staticmethod
    def backward(ctx, output_gradient: torch.Tensor):
        (
            locations,
            precisions,
            document_ids,
            row_base,
            logical_row_count,
            document_log_epsilon,
        ) = ctx.saved_tensors
        location_gradient = torch.empty_like(locations)
        precision_gradient = torch.empty_like(precisions)
        _backward_kernel[(triton.cdiv(locations.shape[0], 128), 4)](
            output_gradient.contiguous(),
            locations,
            precisions,
            document_ids,
            row_base,
            logical_row_count,
            document_log_epsilon,
            location_gradient,
            precision_gradient,
            ROW_CAPACITY=locations.shape[0],
            BLOCK=128,
        )
        return location_gradient, precision_gradient, None, None, None, None


def counted_epsilon_ztc_mask_logits(
    locations: torch.Tensor,
    precisions: torch.Tensor,
    document_ids: torch.Tensor,
    row_base: torch.Tensor,
    logical_row_count: torch.Tensor,
    document_log_epsilon: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the exact mask law over only the counted route rows."""

    return _CountedMaskLogits.apply(
        locations,
        precisions,
        document_ids,
        row_base,
        logical_row_count,
        document_log_epsilon,
    )


__all__ = ["counted_epsilon_ztc_mask_logits"]
