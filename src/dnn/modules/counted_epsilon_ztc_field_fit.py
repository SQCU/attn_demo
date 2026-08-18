"""Counted differentiable epsilon-ZTC field fit objective."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
    _rvq_program_count,
)

@triton.jit
def _fit_statistics_kernel(
    source,
    reconstructed,
    logical_row_count,
    statistics,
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
    source_total = 0.0
    error_total = 0.0
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        source_square = tl.zeros(rows.shape, tl.float32)
        error_square = tl.zeros(rows.shape, tl.float32)
        for coordinate in range(8):
            source_value = tl.load(
                source + rows * 8 + coordinate, mask=live, other=0.0
            ).to(tl.float32)
            reconstructed_value = tl.load(
                reconstructed + rows * 8 + coordinate,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            source_square += source_value * source_value
            difference = reconstructed_value - source_value
            error_square += difference * difference
        source_total += tl.sum(source_square, axis=0)
        error_total += tl.sum(error_square, axis=0)
        row_start += row_step
    block = tl.program_id(0)
    tl.store(statistics + block * 2, source_total)
    tl.store(statistics + block * 2 + 1, error_total)



@triton.jit
def _finalize_fit_kernel(
    logical_row_count,
    statistics,
    output,
    ROW_CAPACITY: tl.constexpr,
    STATISTIC_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    blocks = tl.arange(0, BLOCK)
    live = blocks < STATISTIC_BLOCKS
    source_square = tl.sum(tl.load(
        statistics + blocks * 2, mask=live, other=0.0
    ), axis=0)
    error_square = tl.sum(tl.load(
        statistics + blocks * 2 + 1, mask=live, other=0.0
    ), axis=0)
    rows = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    elements = tl.maximum(rows * 8, 1).to(tl.float32)
    scale = tl.maximum(source_square / elements, 1.0)
    tl.store(statistics, source_square)
    tl.store(statistics + 1, error_square)
    tl.store(output, 1.25 * error_square / elements / scale)


@triton.jit
def _fit_backward_kernel(
    source,
    reconstructed,
    logical_row_count,
    statistics,
    output_gradient,
    source_gradient,
    reconstructed_gradient,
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
    elements = tl.maximum(terminal * 8, 1).to(tl.float32)
    scale = tl.maximum(tl.load(statistics) / elements, 1.0)
    outer = tl.load(output_gradient).to(tl.float32) / elements / scale
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        for coordinate in range(8):
            source_value = tl.load(
                source + rows * 8 + coordinate, mask=live, other=0.0
            ).to(tl.float32)
            reconstructed_value = tl.load(
                reconstructed + rows * 8 + coordinate,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            difference = reconstructed_value - source_value
            tl.store(
                reconstructed_gradient + rows * 8 + coordinate,
                2.0 * difference * outer,
                mask=live,
            )
            tl.store(
                source_gradient + rows * 8 + coordinate,
                -0.5 * difference * outer,
                mask=live,
            )
        row_start += row_step


class _CountedFieldFitLoss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        source,
        reconstructed,
        logical_row_count,
        workspace,
    ):
        compiling = torch.compiler.is_compiling()
        if compiling:
            # Compile-visible ABI: fresh outputs instead of arena aliases.
            # The statistics kernel writes only the live program rows, so
            # the tail must be defined; the finalize kernel writes the
            # scalar output fully.
            statistics = torch.zeros_like(workspace.fit_statistics)
            output = torch.empty_like(workspace.fit_loss)
            ctx.gradient_shape = tuple(workspace.fit_source_gradient.shape)
            ctx.gradient_dtype = workspace.fit_source_gradient.dtype
            ctx.gradient_device = workspace.fit_source_gradient.device
        else:
            statistics = workspace.fit_statistics
            output = workspace.fit_loss
        source_gradient = workspace.fit_source_gradient
        reconstructed_gradient = workspace.fit_reconstructed_gradient
        statistic_blocks = _rvq_program_count(source.shape[0], 128)
        _fit_statistics_kernel[(statistic_blocks,)](
            source,
            reconstructed,
            logical_row_count,
            statistics,
            ROW_CAPACITY=source.shape[0],
            BLOCK=128,
        )
        _finalize_fit_kernel[(1,)](
            logical_row_count,
            statistics,
            output,
            ROW_CAPACITY=source.shape[0],
            STATISTIC_BLOCKS=statistic_blocks,
            BLOCK=triton.next_power_of_2(statistic_blocks),
        )
        ctx.save_for_backward(
            source,
            reconstructed,
            logical_row_count,
            statistics,
        )
        ctx.workspace = None if compiling else workspace
        return output, statistics

    @staticmethod
    def backward(ctx, output_gradient, _statistics_gradient):
        (
            source,
            reconstructed,
            logical_row_count,
            statistics,
        ) = ctx.saved_tensors
        if torch.compiler.is_compiling():
            # Fresh gradient buffers matching the arena gradient shape and
            # dtype; the backward kernel writes only live rows.
            source_gradient = torch.zeros(
                ctx.gradient_shape,
                dtype=ctx.gradient_dtype,
                device=ctx.gradient_device,
            )
            reconstructed_gradient = torch.zeros(
                ctx.gradient_shape,
                dtype=ctx.gradient_dtype,
                device=ctx.gradient_device,
            )
        else:
            source_gradient = ctx.workspace.fit_source_gradient
            reconstructed_gradient = ctx.workspace.fit_reconstructed_gradient
            source_gradient.zero_()
            reconstructed_gradient.zero_()
        _fit_backward_kernel[
            (_rvq_program_count(source.shape[0], 128),)
        ](
            source,
            reconstructed,
            logical_row_count,
            statistics,
            output_gradient,
            source_gradient,
            reconstructed_gradient,
            ROW_CAPACITY=source.shape[0],
            BLOCK=128,
        )
        return (
            source_gradient,
            reconstructed_gradient,
            None,
            None,
        )


def counted_epsilon_ztc_field_fit_loss(
    source: torch.Tensor,
    reconstructed: torch.Tensor,
    logical_row_count: torch.Tensor,
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
) -> torch.Tensor:
    """Score only live field rows with the original codec/commit gradients."""

    fit_loss, _statistics = _CountedFieldFitLoss.apply(
        source,
        reconstructed,
        logical_row_count,
        workspace,
    )
    return fit_loss



__all__ = ["counted_epsilon_ztc_field_fit_loss"]
