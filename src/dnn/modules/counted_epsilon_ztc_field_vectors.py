"""Counted continuous epsilon-ZTC field vector packing."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
    _rvq_program_count,
)

@triton.jit
def _field_vectors_forward_kernel(
    location,
    precision,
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
                location + rows * 4 + coordinate, mask=live, other=0.0
            ).to(tl.float32)
            tl.store(output + rows * 8 + coordinate, value, mask=live)
            positive = tl.load(
                precision + rows * 4 + coordinate, mask=live, other=1.0
            ).to(tl.float32)
            tl.store(
                output + rows * 8 + 4 + coordinate,
                tl.log(positive),
                mask=live,
            )
        row_start += row_step


@triton.jit
def _field_vectors_backward_kernel(
    output_gradient,
    precision,
    logical_row_count,
    location_gradient,
    precision_gradient,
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
            location_value = tl.load(
                output_gradient
                + rows * GRADIENT_ROW_STRIDE
                + coordinate * GRADIENT_COLUMN_STRIDE,
                mask=live,
                other=0.0,
            )
            precision_value = tl.load(
                precision + rows * 4 + coordinate,
                mask=live,
                other=1.0,
            ).to(tl.float32)
            precision_value_gradient = tl.load(
                output_gradient
                + rows * GRADIENT_ROW_STRIDE
                + (4 + coordinate) * GRADIENT_COLUMN_STRIDE,
                mask=live,
                other=0.0,
            ).to(tl.float32) / precision_value
            tl.store(
                location_gradient + rows * 4 + coordinate,
                location_value,
                mask=live,
            )
            tl.store(
                precision_gradient + rows * 4 + coordinate,
                precision_value_gradient,
                mask=live,
            )
        row_start += row_step


class _CountedFieldVectors(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        location,
        precision,
        logical_row_count,
        workspace,
    ):
        if torch.compiler.is_compiling():
            # Compile-visible path: publish a fresh output instead of the
            # caller-owned arena (returning a graph-input alias leaks
            # autograd identity across steps).  The kernel writes only live
            # rows, so the tail must be defined: zeros_like.
            output = torch.zeros_like(workspace.source_vectors)
            ctx.workspace = None
            ctx.location_gradient_shape = (
                workspace.field_location_gradient.shape
            )
            ctx.location_gradient_dtype = (
                workspace.field_location_gradient.dtype
            )
            ctx.precision_gradient_shape = (
                workspace.field_precision_gradient.shape
            )
            ctx.precision_gradient_dtype = (
                workspace.field_precision_gradient.dtype
            )
        else:
            output = workspace.source_vectors
            ctx.workspace = workspace
        _field_vectors_forward_kernel[
            (_rvq_program_count(output.shape[0], 128),)
        ](
            location,
            precision,
            logical_row_count,
            output,
            ROW_CAPACITY=output.shape[0],
            BLOCK=128,
        )
        ctx.save_for_backward(
            precision,
            logical_row_count,
        )
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        precision, logical_row_count = ctx.saved_tensors
        if torch.compiler.is_compiling():
            # Compile-visible path: fresh gradient tensors of the arena
            # buffers' shape/dtype instead of zeroing graph inputs in place.
            location_gradient = torch.zeros(
                ctx.location_gradient_shape,
                dtype=ctx.location_gradient_dtype,
                device=precision.device,
            )
            precision_gradient = torch.zeros(
                ctx.precision_gradient_shape,
                dtype=ctx.precision_gradient_dtype,
                device=precision.device,
            )
        else:
            location_gradient = ctx.workspace.field_location_gradient
            precision_gradient = ctx.workspace.field_precision_gradient
            location_gradient.zero_()
            precision_gradient.zero_()
        _field_vectors_backward_kernel[
            (_rvq_program_count(precision.shape[0], 128),)
        ](
            output_gradient,
            precision,
            logical_row_count,
            location_gradient,
            precision_gradient,
            ROW_CAPACITY=precision.shape[0],
            GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            BLOCK=128,
        )
        return (
            location_gradient,
            precision_gradient,
            None,
            None,
        )


def counted_epsilon_ztc_field_vectors(
    location: torch.Tensor,
    precision: torch.Tensor,
    logical_row_count: torch.Tensor,
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
) -> torch.Tensor:
    """Form the eight codec coordinates for only device-published rows."""

    return _CountedFieldVectors.apply(
        location,
        precision,
        logical_row_count,
        workspace,
    )



__all__ = ["counted_epsilon_ztc_field_vectors"]
