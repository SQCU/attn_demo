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
    row_scales: torch.Tensor
    hidden_gradient: torch.Tensor
    coarse_gradient: torch.Tensor
    detail_gradient: torch.Tensor
    scale_gradient: torch.Tensor


def allocate_counted_coefficient_output_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    hidden_dim: int,
    coarse_width: int,
    detail_width: int,
    document_capacity: int,
    scale_capacity: int,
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
        row_scales=torch.empty(
            row_capacity, 1, dtype=torch.float32, device=reference.device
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
        scale_gradient=torch.empty(
            document_capacity,
            scale_capacity,
            dtype=torch.float32,
            device=reference.device,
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
        coarse_hidden,
        detail_hidden,
        detail_count,
        workspace,
    ):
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
        ctx.mark_dirty(coarse_hidden, detail_hidden, detail_count)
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
        return (hidden_gradient,) + (None,) * 7


@triton.jit
def _publish_values_kernel(
    coarse,
    detail,
    documents,
    scales,
    split,
    terminal,
    document_scale_input_scales,
    output,
    row_scales,
    SCALE_COUNT: tl.constexpr,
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
        document = tl.load(documents + rows, mask=live, other=0)
        scale_id = tl.load(scales + rows, mask=live, other=0)
        input_scale = tl.load(
            document_scale_input_scales + document * SCALE_COUNT + scale_id,
            mask=live,
            other=1.0,
        )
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
        tl.store(
            output + rows[:, None] * OUTPUT_WIDTH + columns[None, :],
            item / input_scale[:, None],
            mask=live[:, None] & (columns[None, :] < OUTPUT_WIDTH),
        )
        tl.store(
            row_scales + rows,
            input_scale,
            mask=live & (tl.program_id(1) == 0),
        )
        start += ROW_PROGRAMS * BLOCK_ROWS


@triton.jit
def _publish_values_backward_kernel(
    output_gradient,
    row_scale_gradient,
    coarse,
    detail,
    documents,
    scales,
    split,
    terminal,
    document_scale_input_scales,
    coarse_gradient,
    detail_gradient,
    scale_gradient,
    DETAIL: tl.constexpr,
    HAS_ROW_SCALE_GRADIENT: tl.constexpr,
    SCALE_COUNT: tl.constexpr,
    ROWS: tl.constexpr,
    COARSE_WIDTH: tl.constexpr,
    DETAIL_WIDTH: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    OUTPUT_GRADIENT_ROW_STRIDE: tl.constexpr,
    OUTPUT_GRADIENT_COLUMN_STRIDE: tl.constexpr,
    ROW_SCALE_GRADIENT_ROW_STRIDE: tl.constexpr,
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
        document = tl.load(documents + route_row)
        scale_id = tl.load(scales + route_row)
        scale_offset = document * SCALE_COUNT + scale_id
        input_scale = tl.load(
            document_scale_input_scales + scale_offset
        ).to(tl.float32)
        gradient = tl.load(
            output_gradient
            + route_row * OUTPUT_GRADIENT_ROW_STRIDE
            + columns * OUTPUT_GRADIENT_COLUMN_STRIDE,
            mask=columns < OUTPUT_WIDTH,
            other=0.0,
        ).to(tl.float32)
        source = detail if DETAIL else coarse
        item = tl.load(
            source + row * width + columns,
            mask=columns < width,
            other=0.0,
        ).to(tl.float32)
        destination = detail_gradient if DETAIL else coarse_gradient
        tl.store(
            destination + row * width + columns,
            gradient / input_scale,
            mask=columns < width,
        )
        scale_value_gradient = tl.sum(
            tl.where(
                columns < width,
                -gradient * item / (input_scale * input_scale),
                0.0,
            ),
            axis=0,
        )
        if HAS_ROW_SCALE_GRADIENT:
            scale_value_gradient += tl.load(
                row_scale_gradient + route_row * ROW_SCALE_GRADIENT_ROW_STRIDE
            ).to(tl.float32)
        tl.atomic_add(scale_gradient + scale_offset, scale_value_gradient)
        row += ROW_PROGRAMS


class _PublishCountedDecoderValues(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        coarse,
        detail,
        document_ids,
        scale_ids,
        split,
        logical_row_count,
        document_scale_input_scales,
        output,
        row_scales,
        workspace,
    ):
        rows = document_ids.shape[0]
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
            document_ids,
            scale_ids,
            split,
            logical_row_count,
            document_scale_input_scales,
            output,
            row_scales,
            SCALE_COUNT=document_scale_input_scales.shape[1],
            ROWS=rows,
            COARSE_WIDTH=coarse.shape[1],
            DETAIL_WIDTH=detail.shape[1],
            OUTPUT_WIDTH=width,
            ROW_PROGRAMS=row_programs,
            BLOCK_ROWS=16,
            BLOCK_COLUMNS=64,
        )
        ctx.save_for_backward(
            coarse,
            detail,
            document_ids,
            scale_ids,
            split,
            logical_row_count,
            document_scale_input_scales,
        )
        ctx.output_width = width
        ctx.workspace = workspace
        ctx.mark_dirty(output, row_scales)
        return output, row_scales

    @staticmethod
    def backward(ctx, output_gradient, row_scale_gradient):
        (
            coarse,
            detail,
            document_ids,
            scale_ids,
            split,
            logical_row_count,
            document_scale_input_scales,
        ) = ctx.saved_tensors
        coarse_gradient = ctx.workspace.coarse_gradient
        detail_gradient = ctx.workspace.detail_gradient
        coarse_gradient.zero_()
        detail_gradient.zero_()
        scale_gradient = ctx.workspace.scale_gradient[
            : document_scale_input_scales.shape[0],
            : document_scale_input_scales.shape[1],
        ]
        scale_gradient.zero_()
        has_row_scale_gradient = row_scale_gradient is not None
        if row_scale_gradient is None:
            # Compile-time disabled below; this is only a valid device pointer.
            row_scale_gradient = document_scale_input_scales
        block = triton.next_power_of_2(ctx.output_width)
        row_programs = min(128, document_ids.shape[0])
        for detail_path in (False, True):
            _publish_values_backward_kernel[(row_programs,)](
                output_gradient,
                row_scale_gradient,
                coarse,
                detail,
                document_ids,
                scale_ids,
                split,
                logical_row_count,
                document_scale_input_scales,
                coarse_gradient,
                detail_gradient,
                scale_gradient,
                DETAIL=detail_path,
                HAS_ROW_SCALE_GRADIENT=has_row_scale_gradient,
                SCALE_COUNT=document_scale_input_scales.shape[1],
                ROWS=document_ids.shape[0],
                COARSE_WIDTH=coarse.shape[1],
                DETAIL_WIDTH=detail.shape[1],
                OUTPUT_WIDTH=ctx.output_width,
                OUTPUT_GRADIENT_ROW_STRIDE=output_gradient.stride(0),
                OUTPUT_GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
                ROW_SCALE_GRADIENT_ROW_STRIDE=row_scale_gradient.stride(0),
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
            scale_gradient,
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
        workspace.coarse_hidden,
        workspace.detail_hidden,
        workspace.detail_count,
        workspace,
    )
    return (coarse, detail), (scale_offsets[1], detail_count)


def publish_counted_decoder_values(
    coarse: torch.Tensor,
    detail: torch.Tensor,
    *,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    scale_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
    document_scale_input_scales: torch.Tensor,
    workspace: CountedCoefficientOutputWorkspace,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _PublishCountedDecoderValues.apply(
        coarse,
        detail,
        document_ids,
        scale_ids,
        scale_offsets[1],
        logical_row_count,
        document_scale_input_scales,
        workspace.values,
        workspace.row_scales,
        workspace,
    )


__all__ = [
    "CountedCoefficientOutputWorkspace",
    "allocate_counted_coefficient_output_workspace",
    "prepare_counted_decoder_hidden_operands",
    "publish_counted_decoder_values",
]
