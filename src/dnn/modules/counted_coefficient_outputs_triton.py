"""Counted decoder projection operands preserving route row order."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(slots=True)
class CountedCoefficientOutputWorkspace:
    row_capacity: int
    coarse_hidden: torch.Tensor
    detail_hidden: torch.Tensor
    detail_count: torch.Tensor
    values: torch.Tensor
    hidden_gradient: torch.Tensor
    coarse_gradient: torch.Tensor
    detail_gradient: torch.Tensor


def allocate_counted_coefficient_output_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    hidden_dim: int,
    coarse_width: int,
    detail_width: int,
    dtype: torch.dtype,
) -> CountedCoefficientOutputWorkspace:
    return CountedCoefficientOutputWorkspace(
        row_capacity=row_capacity,
        coarse_hidden=torch.empty(
            row_capacity, hidden_dim, dtype=dtype, device=reference.device
        ),
        detail_hidden=torch.empty(
            row_capacity, hidden_dim, dtype=dtype, device=reference.device
        ),
        detail_count=torch.empty((), dtype=torch.int64, device=reference.device),
        values=torch.empty(
            row_capacity,
            max(coarse_width, detail_width),
            dtype=dtype,
            device=reference.device,
        ),
        hidden_gradient=torch.empty(
            row_capacity, hidden_dim, dtype=dtype, device=reference.device
        ),
        coarse_gradient=torch.empty(
            row_capacity, coarse_width, dtype=dtype, device=reference.device
        ),
        detail_gradient=torch.empty(
            row_capacity, detail_width, dtype=dtype, device=reference.device
        ),
    )


@triton.jit
def _gather_hidden_kernel(
    hidden,
    source_to_sequence,
    split,
    terminal,
    destination,
    detail_count,
    DETAIL: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK_ROWS
    columns = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    coarse = tl.minimum(tl.load(split), ROWS)
    total = tl.minimum(tl.load(terminal), ROWS)
    count = total - coarse if DETAIL else coarse
    while start < count:
        rows = start + tl.arange(0, BLOCK_ROWS)
        route_row = coarse + rows if DETAIL else rows
        live = rows < count
        sequence = tl.load(source_to_sequence + route_row, mask=live, other=0)
        item = tl.load(
            hidden + sequence[:, None] * WIDTH + columns[None, :],
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        )
        tl.store(
            destination + rows[:, None] * WIDTH + columns[None, :],
            item,
            mask=live[:, None] & (columns[None, :] < WIDTH),
        )
        start += ROW_PROGRAMS * BLOCK_ROWS
    if DETAIL:
        tl.store(
            detail_count,
            count,
            mask=(tl.program_id(0) == 0) & (tl.program_id(1) == 0),
        )


@triton.jit
def _scatter_hidden_gradient_kernel(
    gradient,
    source_to_sequence,
    split,
    count,
    destination,
    GRADIENT_ROW_STRIDE: tl.constexpr,
    GRADIENT_COLUMN_STRIDE: tl.constexpr,
    DETAIL: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK_ROWS
    columns = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    coarse = tl.minimum(tl.load(split), ROWS)
    terminal = tl.minimum(tl.load(count), ROWS)
    while start < terminal:
        rows = start + tl.arange(0, BLOCK_ROWS)
        live = rows < terminal
        route_row = coarse + rows if DETAIL else rows
        sequence = tl.load(source_to_sequence + route_row, mask=live, other=0)
        item = tl.load(
            gradient
            + rows[:, None] * GRADIENT_ROW_STRIDE
            + columns[None, :] * GRADIENT_COLUMN_STRIDE,
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        )
        tl.store(
            destination + sequence[:, None] * WIDTH + columns[None, :],
            item,
            mask=live[:, None] & (columns[None, :] < WIDTH),
        )
        start += ROW_PROGRAMS * BLOCK_ROWS


class _CountedHiddenOperands(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden,
        source_to_sequence,
        split,
        terminal,
        workspace,
    ):
        coarse_hidden = workspace.coarse_hidden
        detail_hidden = workspace.detail_hidden
        detail_count = workspace.detail_count
        row_programs = min(128, triton.cdiv(workspace.row_capacity, 16))
        grid = (
            row_programs,
            triton.cdiv(hidden.shape[1], 64),
        )
        for detail, destination in (
            (False, coarse_hidden),
            (True, detail_hidden),
        ):
            _gather_hidden_kernel[grid](
                hidden,
                source_to_sequence,
                split,
                terminal,
                destination,
                detail_count,
                DETAIL=detail,
                ROWS=workspace.row_capacity,
                WIDTH=hidden.shape[1],
                ROW_PROGRAMS=row_programs,
                BLOCK_ROWS=16,
                BLOCK_COLUMNS=64,
            )
        ctx.save_for_backward(
            source_to_sequence,
            split,
            terminal,
            detail_count,
        )
        ctx.hidden_shape = hidden.shape
        ctx.workspace = workspace
        return coarse_hidden, detail_hidden, detail_count

    @staticmethod
    def backward(ctx, coarse_gradient, detail_gradient, _detail_count_gradient):
        source_to_sequence, split, terminal, detail_count = ctx.saved_tensors
        hidden_gradient = ctx.workspace.hidden_gradient
        hidden_gradient.zero_()
        row_programs = min(128, triton.cdiv(ctx.hidden_shape[0], 16))
        grid = (
            row_programs,
            triton.cdiv(ctx.hidden_shape[1], 64),
        )
        for detail, gradient, count in (
            (False, coarse_gradient, split),
            (True, detail_gradient, detail_count),
        ):
            _scatter_hidden_gradient_kernel[grid](
                gradient,
                source_to_sequence,
                split,
                count,
                hidden_gradient,
                GRADIENT_ROW_STRIDE=gradient.stride(0),
                GRADIENT_COLUMN_STRIDE=gradient.stride(1),
                DETAIL=detail,
                ROWS=ctx.hidden_shape[0],
                WIDTH=ctx.hidden_shape[1],
                ROW_PROGRAMS=row_programs,
                BLOCK_ROWS=16,
                BLOCK_COLUMNS=64,
            )
        return (hidden_gradient,) + (None,) * 4


@triton.jit
def _publish_values_kernel(
    coarse,
    detail,
    split,
    terminal,
    document_ids,
    scale_ids,
    document_scale_input_scales,
    output,
    SCALE_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
    COARSE_WIDTH: tl.constexpr,
    DETAIL_WIDTH: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK_ROWS
    columns = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    total = tl.minimum(tl.load(terminal), ROWS)
    coarse_count = tl.minimum(tl.load(split), total)
    while start < total:
        rows = start + tl.arange(0, BLOCK_ROWS)
        live = rows < total
        is_coarse = rows < coarse_count
        detail_row = rows - coarse_count
        coarse_item = tl.load(
            coarse + rows[:, None] * COARSE_WIDTH + columns[None, :],
            mask=(live[:, None] & is_coarse[:, None]
                  & (columns[None, :] < COARSE_WIDTH)),
            other=0.0,
        )
        detail_item = tl.load(
            detail + detail_row[:, None] * DETAIL_WIDTH + columns[None, :],
            mask=(live[:, None] & ~is_coarse[:, None]
                  & (columns[None, :] < DETAIL_WIDTH)),
            other=0.0,
        )
        item = tl.where(is_coarse[:, None], coarse_item, detail_item)
        document = tl.load(document_ids + rows, mask=live, other=0)
        scale = tl.load(scale_ids + rows, mask=live, other=0)
        input_scale = tl.load(
            document_scale_input_scales + document * SCALE_STRIDE + scale,
            mask=live,
            other=1.0,
        )
        item /= input_scale[:, None]
        tl.store(
            output + rows[:, None] * OUTPUT_WIDTH + columns[None, :],
            item,
            mask=live[:, None] & (columns[None, :] < OUTPUT_WIDTH),
        )
        start += ROW_PROGRAMS * BLOCK_ROWS


@triton.jit
def _publish_values_backward_kernel(
    output_gradient,
    split,
    terminal,
    document_ids,
    scale_ids,
    document_scale_input_scales,
    coarse_gradient,
    detail_gradient,
    DETAIL: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
    COARSE_WIDTH: tl.constexpr,
    DETAIL_WIDTH: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    OUTPUT_GRADIENT_ROW_STRIDE: tl.constexpr,
    OUTPUT_GRADIENT_COLUMN_STRIDE: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    total = tl.minimum(tl.load(terminal), ROWS)
    coarse_count = tl.minimum(tl.load(split), total)
    count = total - coarse_count if DETAIL else coarse_count
    while row < count:
        route_row = coarse_count + row if DETAIL else row
        width = DETAIL_WIDTH if DETAIL else COARSE_WIDTH
        gradient = tl.load(
            output_gradient
            + route_row * OUTPUT_GRADIENT_ROW_STRIDE
            + columns * OUTPUT_GRADIENT_COLUMN_STRIDE,
            mask=columns < OUTPUT_WIDTH,
            other=0.0,
        ).to(tl.float32)
        document = tl.load(document_ids + route_row, mask=route_row < total, other=0)
        scale = tl.load(scale_ids + route_row, mask=route_row < total, other=0)
        input_scale = tl.load(
            document_scale_input_scales + document * SCALE_STRIDE + scale,
            mask=route_row < total,
            other=1.0,
        )
        gradient /= input_scale
        destination = detail_gradient if DETAIL else coarse_gradient
        tl.store(
            destination + row * width + columns,
            gradient,
            mask=columns < width,
        )
        row += ROW_PROGRAMS


class _PublishCountedDecoderValues(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        coarse,
        detail,
        split,
        logical_row_count,
        document_ids,
        scale_ids,
        document_scale_input_scales,
        workspace,
    ):
        output = workspace.values
        rows = output.shape[0]
        width = max(coarse.shape[1], detail.shape[1])
        if output.shape != (rows, width):
            raise ValueError("decoder output workspace has the wrong geometry")
        row_programs = min(128, triton.cdiv(rows, 16))
        _publish_values_kernel[(
            row_programs,
            triton.cdiv(width, 64),
        )](
            coarse,
            detail,
            split,
            logical_row_count,
            document_ids,
            scale_ids,
            document_scale_input_scales,
            output,
            SCALE_STRIDE=document_scale_input_scales.stride(0),
            ROWS=rows,
            COARSE_WIDTH=coarse.shape[1],
            DETAIL_WIDTH=detail.shape[1],
            OUTPUT_WIDTH=width,
            ROW_PROGRAMS=row_programs,
            BLOCK_ROWS=16,
            BLOCK_COLUMNS=64,
        )
        ctx.save_for_backward(
            split,
            logical_row_count,
            document_ids,
            scale_ids,
            document_scale_input_scales,
        )
        ctx.output_width = width
        ctx.workspace = workspace
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        (
            split,
            logical_row_count,
            document_ids,
            scale_ids,
            document_scale_input_scales,
        ) = ctx.saved_tensors
        coarse_gradient = ctx.workspace.coarse_gradient
        detail_gradient = ctx.workspace.detail_gradient
        coarse_gradient.zero_()
        detail_gradient.zero_()
        block = triton.next_power_of_2(ctx.output_width)
        row_programs = min(128, ctx.workspace.row_capacity)
        for detail_path in (False, True):
            _publish_values_backward_kernel[(row_programs,)](
                output_gradient,
                split,
                logical_row_count,
                document_ids,
                scale_ids,
                document_scale_input_scales,
                coarse_gradient,
                detail_gradient,
                DETAIL=detail_path,
                SCALE_STRIDE=document_scale_input_scales.stride(0),
                ROWS=ctx.workspace.row_capacity,
                COARSE_WIDTH=coarse_gradient.shape[1],
                DETAIL_WIDTH=detail_gradient.shape[1],
                OUTPUT_WIDTH=ctx.output_width,
                OUTPUT_GRADIENT_ROW_STRIDE=output_gradient.stride(0),
                OUTPUT_GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
                ROW_PROGRAMS=row_programs,
                BLOCK=block,
            )
        return (
            coarse_gradient,
            detail_gradient,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def prepare_counted_decoder_hidden_operands(
    workspace: CountedCoefficientOutputWorkspace,
    *,
    hidden: torch.Tensor,
    source_to_sequence: torch.Tensor,
    scale_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
):
    coarse, detail, detail_count = _CountedHiddenOperands.apply(
        hidden,
        source_to_sequence,
        scale_offsets[1],
        logical_row_count,
        workspace,
    )
    return (coarse, detail), (scale_offsets[1], detail_count)


def publish_counted_decoder_values(
    coarse: torch.Tensor,
    detail: torch.Tensor,
    *,
    scale_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    document_scale_input_scales: torch.Tensor,
    workspace: CountedCoefficientOutputWorkspace,
) -> torch.Tensor:
    return _PublishCountedDecoderValues.apply(
        coarse,
        detail,
        scale_offsets[1],
        logical_row_count,
        document_ids,
        scale_ids,
        document_scale_input_scales,
        workspace,
    )


__all__ = [
    "CountedCoefficientOutputWorkspace",
    "allocate_counted_coefficient_output_workspace",
    "prepare_counted_decoder_hidden_operands",
    "publish_counted_decoder_values",
]
