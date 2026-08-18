"""Counted public precision projection for epsilon-ZTC fields."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
    _rvq_program_count,
)

@triton.jit
def _public_precision_forward_kernel(
    vectors,
    logical_row_count,
    output,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        for coordinate in range(4):
            value = tl.load(
                vectors + rows * 8 + 4 + coordinate,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            tl.store(
                output + rows * 4 + coordinate,
                tl.exp(tl.maximum(-8.0, tl.minimum(value, 8.0))),
                mask=live,
            )
        row_start += row_step


@triton.jit
def _public_precision_backward_kernel(
    vectors,
    output,
    output_gradient,
    logical_row_count,
    vectors_gradient,
    ROW_CAPACITY: tl.constexpr,
    GRADIENT_ROW_STRIDE: tl.constexpr,
    GRADIENT_COLUMN_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        for coordinate in range(4):
            value = tl.load(
                vectors + rows * 8 + 4 + coordinate,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            precision = tl.load(
                output + rows * 4 + coordinate,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            gradient = tl.load(
                output_gradient
                + rows * GRADIENT_ROW_STRIDE
                + coordinate * GRADIENT_COLUMN_STRIDE,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            in_range = (value >= -8.0) & (value <= 8.0)
            tl.store(
                vectors_gradient + rows * 8 + coordinate,
                0.0,
                mask=live,
            )
            tl.store(
                vectors_gradient + rows * 8 + 4 + coordinate,
                tl.where(in_range, gradient * precision, 0.0),
                mask=live,
            )
        row_start += row_step


class _CountedPublicPrecision(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vectors, logical_row_count, workspace):
        compiling = torch.compiler.is_compiling()
        if compiling:
            # Compile-visible ABI: the forward kernel writes only live rows, so
            # a fresh zero tensor keeps the tail defined without aliasing the
            # caller-owned arena (returning a graph-input alias leaks autograd
            # identity across steps under torch.compile).
            output = torch.zeros_like(workspace.public_precision)
        else:
            output = workspace.public_precision
            vectors_gradient = workspace.public_vector_gradient
        _public_precision_forward_kernel[
            (_rvq_program_count(vectors.shape[0], 128),)
        ](
            vectors,
            logical_row_count,
            output,
            ROW_CAPACITY=vectors.shape[0],
            BLOCK=128,
        )
        ctx.save_for_backward(
            vectors,
            output,
            logical_row_count,
        )
        ctx.workspace = None if compiling else workspace
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        vectors, output, logical_row_count = ctx.saved_tensors
        if torch.compiler.is_compiling():
            # Compile-visible ABI: the backward kernel writes only live rows of
            # the (row_capacity, 8) public-vector gradient, so allocate a fresh
            # zero buffer instead of zeroing the arena gradient in place.
            vectors_gradient = torch.zeros(
                (vectors.shape[0], 8),
                dtype=vectors.dtype,
                device=vectors.device,
            )
        else:
            vectors_gradient = ctx.workspace.public_vector_gradient
            vectors_gradient.zero_()
        _public_precision_backward_kernel[
            (_rvq_program_count(vectors.shape[0], 128),)
        ](
            vectors,
            output,
            output_gradient,
            logical_row_count,
            vectors_gradient,
            ROW_CAPACITY=vectors.shape[0],
            GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            BLOCK=128,
        )
        # The location half receives its independent gradient through the
        # public-vector view; this operation owns only the log-precision half.
        return vectors_gradient, None, None


def counted_epsilon_ztc_public_precision(
    vectors: torch.Tensor,
    logical_row_count: torch.Tensor,
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
) -> torch.Tensor:
    """Exponentiate only live public log-precision coordinates."""

    return _CountedPublicPrecision.apply(
        vectors,
        logical_row_count,
        workspace,
    )



__all__ = ["counted_epsilon_ztc_public_precision"]
