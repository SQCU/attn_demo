"""Counted epsilon-ZTC RVQ field reconstruction."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
    _rvq_program_count,
)

@triton.jit
def _reconstruction_forward_kernel(
    contributions,
    base_field,
    logical_row_count,
    reconstructed,
    public_rows,
    ROW_CAPACITY: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    # ``public_rows``: AOT-Inductor emits Triton parameter names as C++
    # identifiers, so no parameter may be a C++ keyword (``public``).
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK_ROWS
    row_step = tl.num_programs(0) * BLOCK_ROWS
    coordinates = tl.arange(0, 8)
    while row_start < terminal:
        rows = row_start + tl.arange(0, BLOCK_ROWS)
        live = rows < terminal
        value = tl.load(
            contributions + rows[:, None] * 8 + coordinates[None, :],
            mask=live[:, None],
            other=0.0,
        ).to(tl.float32) + tl.load(base_field + coordinates)[None, :]
        tl.store(
            reconstructed + rows[:, None] * 8 + coordinates[None, :],
            value,
            mask=live[:, None],
        )
        tl.store(
            public_rows + rows[:, None] * 8 + coordinates[None, :],
            value,
            mask=live[:, None],
        )
        row_start += row_step


@triton.jit
def _reconstruction_backward_kernel(
    reconstructed_gradient,
    public_gradient,
    logical_row_count,
    contribution_gradient,
    source_gradient,
    base_gradient,
    ROW_CAPACITY: tl.constexpr,
    RECONSTRUCTED_ROW_STRIDE: tl.constexpr,
    RECONSTRUCTED_COLUMN_STRIDE: tl.constexpr,
    PUBLIC_ROW_STRIDE: tl.constexpr,
    PUBLIC_COLUMN_STRIDE: tl.constexpr,
    HAS_RECONSTRUCTED_GRADIENT: tl.constexpr,
    HAS_PUBLIC_GRADIENT: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK_ROWS
    row_step = tl.num_programs(0) * BLOCK_ROWS
    coordinates = tl.arange(0, 8)
    while row_start < terminal:
        rows = row_start + tl.arange(0, BLOCK_ROWS)
        live = rows < terminal
        codec_gradient = tl.zeros((BLOCK_ROWS, 8), tl.float32)
        if HAS_RECONSTRUCTED_GRADIENT:
            codec_gradient += tl.load(
                reconstructed_gradient
                + rows[:, None] * RECONSTRUCTED_ROW_STRIDE
                + coordinates[None, :] * RECONSTRUCTED_COLUMN_STRIDE,
                mask=live[:, None],
                other=0.0,
            ).to(tl.float32)
        if HAS_PUBLIC_GRADIENT:
            policy_gradient = tl.load(
                public_gradient
                + rows[:, None] * PUBLIC_ROW_STRIDE
                + coordinates[None, :] * PUBLIC_COLUMN_STRIDE,
                mask=live[:, None],
                other=0.0,
            ).to(tl.float32)
            # The public view IS the codec's output (contributions + base):
            # the GPT-task NLL scored on it trains the program decode.  The
            # straight-through copy into ``source`` is retained so the
            # policy head keeps its distillation signal.
            codec_gradient += policy_gradient
            tl.store(
                source_gradient + rows[:, None] * 8 + coordinates[None, :],
                policy_gradient,
                mask=live[:, None],
            )
        tl.store(
            contribution_gradient
            + rows[:, None] * 8
            + coordinates[None, :],
            codec_gradient,
            mask=live[:, None],
        )
        tl.atomic_add(
            base_gradient + coordinates,
            tl.sum(tl.where(live[:, None], codec_gradient, 0.0), axis=0),
        )
        row_start += row_step


class _CountedReconstruction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        contributions,
        base_field,
        source,
        logical_row_count,
        workspace,
    ):
        contribution_gradient = workspace.reconstruction_contribution_gradient
        source_gradient = workspace.reconstruction_source_gradient
        base_gradient = workspace.reconstruction_base_gradient
        if torch.compiler.is_compiling():
            # Compile-visible path: the kernel writes only live rows, so
            # fresh zero-filled outputs keep the tail defined; nothing from
            # the caller-owned workspace is returned or kept on ctx.
            reconstructed = torch.zeros_like(workspace.reconstructed_vectors)
            public = torch.zeros_like(workspace.public_vectors)
            ctx.workspace = None
            ctx.gradient_layouts = (
                (tuple(contribution_gradient.shape), contribution_gradient.dtype),
                (tuple(source_gradient.shape), source_gradient.dtype),
                (tuple(base_gradient.shape), base_gradient.dtype),
            )
        else:
            reconstructed = workspace.reconstructed_vectors
            public = workspace.public_vectors
            ctx.workspace = workspace
        _reconstruction_forward_kernel[
            (_rvq_program_count(contributions.shape[0], 32),)
        ](
            contributions,
            base_field,
            logical_row_count,
            reconstructed,
            public,
            ROW_CAPACITY=contributions.shape[0],
            BLOCK_ROWS=32,
        )
        ctx.save_for_backward(
            logical_row_count,
        )
        ctx.shape = contributions.shape
        return reconstructed, public

    @staticmethod
    def backward(ctx, reconstructed_gradient, public_gradient):
        (logical_row_count,) = ctx.saved_tensors
        if reconstructed_gradient is None and public_gradient is None:
            return (None,) * 5
        if torch.compiler.is_compiling():
            # Compile-visible path: fresh zeroed gradient tensors stand in
            # for the workspace arena buffers (same shape and dtype).
            device = logical_row_count.device
            (
                (contribution_shape, contribution_dtype),
                (source_shape, source_dtype),
                (base_shape, base_dtype),
            ) = ctx.gradient_layouts
            contribution_gradient = torch.zeros(
                contribution_shape, dtype=contribution_dtype, device=device
            )
            source_gradient = torch.zeros(
                source_shape, dtype=source_dtype, device=device
            )
            base_gradient = torch.zeros(
                base_shape, dtype=base_dtype, device=device
            )
        else:
            workspace = ctx.workspace
            contribution_gradient = workspace.reconstruction_contribution_gradient
            source_gradient = workspace.reconstruction_source_gradient
            base_gradient = workspace.reconstruction_base_gradient
            base_gradient.zero_()
            contribution_gradient.zero_()
            source_gradient.zero_()
        reconstructed_operand = (
            reconstructed_gradient
            if reconstructed_gradient is not None
            else contribution_gradient
        )
        public_operand = (
            public_gradient if public_gradient is not None else source_gradient
        )
        _reconstruction_backward_kernel[
            (_rvq_program_count(ctx.shape[0], 32),)
        ](
            reconstructed_operand,
            public_operand,
            logical_row_count,
            contribution_gradient,
            source_gradient,
            base_gradient,
            ROW_CAPACITY=ctx.shape[0],
            RECONSTRUCTED_ROW_STRIDE=(
                reconstructed_gradient.stride(0)
                if reconstructed_gradient is not None
                else 0
            ),
            RECONSTRUCTED_COLUMN_STRIDE=(
                reconstructed_gradient.stride(1)
                if reconstructed_gradient is not None
                else 0
            ),
            PUBLIC_ROW_STRIDE=(
                public_gradient.stride(0)
                if public_gradient is not None
                else 0
            ),
            PUBLIC_COLUMN_STRIDE=(
                public_gradient.stride(1)
                if public_gradient is not None
                else 0
            ),
            HAS_RECONSTRUCTED_GRADIENT=reconstructed_gradient is not None,
            HAS_PUBLIC_GRADIENT=public_gradient is not None,
            BLOCK_ROWS=32,
        )
        any_gradient = (
            reconstructed_gradient is not None or public_gradient is not None
        )
        return (
            contribution_gradient if any_gradient else None,
            base_gradient if any_gradient else None,
            source_gradient if public_gradient is not None else None,
            None,
            None,
        )


def counted_epsilon_ztc_reconstruction(
    contributions: torch.Tensor,
    base_field: torch.Tensor,
    source: torch.Tensor,
    logical_row_count: torch.Tensor,
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Publish codec fit and direct-policy views with distinct gradients."""

    return _CountedReconstruction.apply(
        contributions,
        base_field,
        source,
        logical_row_count,
        workspace,
    )



__all__ = ["counted_epsilon_ztc_reconstruction"]
