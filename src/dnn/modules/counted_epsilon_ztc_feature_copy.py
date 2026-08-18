"""Counted differentiable feature copies for epsilon-ZTC fields."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
    _rvq_program_count,
)

@triton.jit
def _copy_counted_forward_kernel(
    source,
    logical_row_count,
    destination,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK_ROWS
    row_step = tl.num_programs(0) * BLOCK_ROWS
    columns = (
        tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    )
    while row_start < terminal:
        rows = row_start + tl.arange(0, BLOCK_ROWS)
        live = rows < terminal
        value = tl.load(
            source + rows[:, None] * WIDTH + columns[None, :],
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        )
        tl.store(
            destination + rows[:, None] * WIDTH + columns[None, :],
            value,
            mask=live[:, None] & (columns[None, :] < WIDTH),
        )
        row_start += row_step


@triton.jit
def _copy_counted_backward_kernel(
    output_gradient,
    logical_row_count,
    input_gradient,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    GRADIENT_ROW_STRIDE: tl.constexpr,
    GRADIENT_COLUMN_STRIDE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK_ROWS
    row_step = tl.num_programs(0) * BLOCK_ROWS
    columns = (
        tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    )
    while row_start < ROW_CAPACITY:
        rows = row_start + tl.arange(0, BLOCK_ROWS)
        resident = rows < ROW_CAPACITY
        live = resident & (rows < terminal)
        value = tl.load(
            output_gradient
            + rows[:, None] * GRADIENT_ROW_STRIDE
            + columns[None, :] * GRADIENT_COLUMN_STRIDE,
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        )
        tl.store(
            input_gradient + rows[:, None] * WIDTH + columns[None, :],
            tl.where(live[:, None], value, 0.0),
            mask=resident[:, None] & (columns[None, :] < WIDTH),
        )
        row_start += row_step


class _CopyCounted(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        source,
        logical_row_count,
        destination,
        input_gradient,
    ):
        grid = (
            _rvq_program_count(source.shape[0], 16),
            triton.cdiv(source.shape[1], 64),
        )
        _copy_counted_forward_kernel[grid](
            source,
            logical_row_count,
            destination,
            ROW_CAPACITY=source.shape[0],
            WIDTH=source.shape[1],
            BLOCK_ROWS=16,
            BLOCK_COLUMNS=64,
        )
        ctx.mark_dirty(destination)
        ctx.save_for_backward(logical_row_count, input_gradient)
        ctx.shape = source.shape
        return destination

    @staticmethod
    def backward(ctx, output_gradient):
        logical_row_count, input_gradient = ctx.saved_tensors
        input_gradient.zero_()
        _copy_counted_backward_kernel[(
            _rvq_program_count(ctx.shape[0], 16),
            triton.cdiv(ctx.shape[1], 64),
        )](
            output_gradient,
            logical_row_count,
            input_gradient,
            ROW_CAPACITY=ctx.shape[0],
            WIDTH=ctx.shape[1],
            GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            BLOCK_ROWS=16,
            BLOCK_COLUMNS=64,
        )
        return input_gradient, None, None, None


def copy_counted_epsilon_ztc_features(
    source: torch.Tensor,
    logical_row_count: torch.Tensor,
    destination: torch.Tensor,
    input_gradient: torch.Tensor,
) -> torch.Tensor:
    """Publish a differentiable counted result in caller-owned storage.

    Under ``torch.compile`` the caller-owned storage contract (``mark_dirty``
    on ``destination`` and ``detach_``) is not traceable; the compiled path
    publishes the same live rows as a fresh masked tensor whose autograd is
    the same live-row mask, leaving rows past the terminal at zero.
    """

    if torch.compiler.is_compiling() or destination._is_view():
        # A view destination cannot take the detach_/mark_dirty arena
        # contract (detach_ is illegal on views); the de-aliased export
        # wrapper hands arena views, and the functional masked publication
        # is the same program.
        live = (
            torch.arange(source.shape[0], device=source.device)
            < logical_row_count.to(torch.int64)
        )
        return torch.where(live[:, None], source, torch.zeros((), dtype=source.dtype, device=source.device))
    destination.detach_()
    return _CopyCounted.apply(
        source,
        logical_row_count,
        destination,
        input_gradient,
    )



__all__ = ["copy_counted_epsilon_ztc_features"]
