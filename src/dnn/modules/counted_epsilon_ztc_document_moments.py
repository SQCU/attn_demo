"""Counted document reductions for epsilon-ZTC RVQ."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
)


@triton.jit
def _document_moments_forward_kernel(
    source,
    features,
    document_offsets,
    logical_row_count,
    output,
    ROW_CAPACITY: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    document = tl.program_id(0)
    start = tl.minimum(tl.load(document_offsets + document), terminal)
    stop = tl.minimum(tl.load(document_offsets + document + 1), terminal)
    columns = (
        tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    )
    total = tl.zeros((BLOCK_COLUMNS,), tl.float32)
    for row_start in tl.range(start, stop, BLOCK_ROWS):
        rows = row_start + tl.arange(0, BLOCK_ROWS)
        live = rows < stop
        source_value = tl.load(
            source + rows[:, None] * WIDTH + columns[None, :],
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        ).to(tl.float32)
        feature_value = tl.load(
            features + rows[:, None] * WIDTH + columns[None, :],
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        ).to(tl.float32)
        total += tl.sum(source_value * feature_value, axis=0)
    tl.store(
        output + document * WIDTH + columns,
        total,
        mask=(document < DOCUMENTS) & (columns < WIDTH),
    )


@triton.jit
def _document_moments_backward_kernel(
    output_gradient,
    source,
    features,
    document_ids,
    logical_row_count,
    source_gradient,
    feature_gradient,
    ROW_CAPACITY: tl.constexpr,
    DOCUMENTS: tl.constexpr,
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
    columns = (
        tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    )
    rows = row_start + tl.arange(0, BLOCK_ROWS)
    live = rows < terminal
    document = tl.load(document_ids + rows, mask=live, other=0)
    gradient = tl.load(
        output_gradient
        + document[:, None] * GRADIENT_ROW_STRIDE
        + columns[None, :] * GRADIENT_COLUMN_STRIDE,
        mask=(
            live[:, None]
            & (document[:, None] < DOCUMENTS)
            & (columns[None, :] < WIDTH)
        ),
        other=0.0,
    ).to(tl.float32)
    source_value = tl.load(
        source + rows[:, None] * WIDTH + columns[None, :],
        mask=live[:, None] & (columns[None, :] < WIDTH),
        other=0.0,
    ).to(tl.float32)
    feature_value = tl.load(
        features + rows[:, None] * WIDTH + columns[None, :],
        mask=live[:, None] & (columns[None, :] < WIDTH),
        other=0.0,
    ).to(tl.float32)
    tl.store(
        source_gradient + rows[:, None] * WIDTH + columns[None, :],
        gradient * feature_value,
        mask=live[:, None] & (columns[None, :] < WIDTH),
    )
    tl.store(
        feature_gradient + rows[:, None] * WIDTH + columns[None, :],
        gradient * source_value,
        mask=live[:, None] & (columns[None, :] < WIDTH),
    )


class _CountedDocumentMoments(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        source,
        features,
        document_ids,
        logical_row_count,
        workspace,
        document_count,
    ):
        output = workspace.document_moment_sums
        source_gradient = workspace.document_source_gradient
        feature_gradient = workspace.document_feature_gradient
        width = source.shape[1]
        _document_moments_forward_kernel[
            (
                document_count,
                triton.cdiv(width, 32),
            )
        ](
            source,
            features,
            workspace.document_offsets,
            logical_row_count,
            output,
            ROW_CAPACITY=source.shape[0],
            DOCUMENTS=document_count,
            WIDTH=width,
            BLOCK_ROWS=8,
            BLOCK_COLUMNS=32,
        )
        ctx.save_for_backward(
            source,
            features,
            document_ids,
            logical_row_count,
        )
        ctx.workspace = workspace
        ctx.document_count = document_count
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        (
            source,
            features,
            document_ids,
            logical_row_count,
        ) = ctx.saved_tensors
        source_gradient = ctx.workspace.document_source_gradient
        feature_gradient = ctx.workspace.document_feature_gradient
        width = source.shape[1]
        _document_moments_backward_kernel[
            (
                triton.cdiv(source.shape[0], 8),
                triton.cdiv(width, 32),
            )
        ](
            output_gradient,
            source,
            features,
            document_ids,
            logical_row_count,
            source_gradient,
            feature_gradient,
            ROW_CAPACITY=source.shape[0],
            DOCUMENTS=ctx.document_count,
            WIDTH=width,
            GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            BLOCK_ROWS=8,
            BLOCK_COLUMNS=32,
        )
        return (
            source_gradient,
            feature_gradient,
            None,
            None,
            None,
            None,
        )


def counted_epsilon_ztc_document_moments(
    source: torch.Tensor,
    features: torch.Tensor,
    document_ids: torch.Tensor,
    logical_row_count: torch.Tensor,
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
    *,
    document_count: int,
) -> torch.Tensor:
    """Reduce live row moments while preserving both operand gradients."""

    moments = _CountedDocumentMoments.apply(
        source,
        features,
        document_ids,
        logical_row_count,
        workspace,
        document_count,
    )
    return moments[:document_count]



__all__ = ["counted_epsilon_ztc_document_moments"]
