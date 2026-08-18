"""Stable coarse/detail coefficient operands for configured projections."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class CountedCoefficientProjectionWorkspace(NamedTuple):
    """Two semantic scale-class arenas and their device terminals."""

    row_capacity: int
    coarse_values: torch.Tensor
    detail_values: torch.Tensor
    detail_count: torch.Tensor
    projected_output: torch.Tensor
    coarse_gradient: torch.Tensor
    detail_gradient: torch.Tensor


def allocate_counted_coefficient_projection_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    coarse_width: int,
    detail_width: int,
    projected_width: int,
    dtype: torch.dtype,
) -> CountedCoefficientProjectionWorkspace:
    """Allocate reusable operands from an outer source-owned capacity."""

    return CountedCoefficientProjectionWorkspace(
        row_capacity=row_capacity,
        coarse_values=torch.empty(
            row_capacity,
            coarse_width,
            dtype=dtype,
            device=reference.device,
        ),
        detail_values=torch.empty(
            row_capacity,
            detail_width,
            dtype=dtype,
            device=reference.device,
        ),
        detail_count=torch.empty((), dtype=torch.int64, device=reference.device),
        projected_output=torch.empty(
            row_capacity, projected_width, dtype=dtype, device=reference.device
        ),
        coarse_gradient=torch.empty(
            row_capacity, projected_width, dtype=dtype, device=reference.device
        ),
        detail_gradient=torch.empty(
            row_capacity, projected_width, dtype=dtype, device=reference.device
        ),
    )


@triton.jit
def _prepare_interval_body(
    source_values,
    value_source_positions,
    value_source_present,
    valid_counts,
    document_ids,
    scale_ids,
    document_scale_input_scales,
    split_terminal,
    logical_terminal,
    destination,
    detail_count,
    row_program,
    column_program,
    DETAIL: tl.constexpr,
    INDEXED: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    SOURCE_WIDTH: tl.constexpr,
    DESTINATION_WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    """One scale class of the interval pack for one (row, column) program."""

    start = row_program * BLOCK_ROWS
    columns = column_program * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    split = tl.minimum(tl.load(split_terminal), ROW_CAPACITY)
    terminal = tl.minimum(tl.load(logical_terminal), ROW_CAPACITY)
    count = terminal - split if DETAIL else split
    while start < count:
        rows = start + tl.arange(0, BLOCK_ROWS)
        source_rows = split + rows if DETAIL else rows
        live = rows < count
        value_rows = tl.load(
            value_source_positions + source_rows,
            mask=live & INDEXED,
            other=source_rows,
        )
        value_present = tl.load(
            value_source_present + source_rows,
            mask=live & INDEXED,
            other=True,
        ) != 0
        valid = tl.load(valid_counts + source_rows, mask=live, other=0)
        document = tl.load(document_ids + source_rows, mask=live, other=0)
        scale = tl.load(scale_ids + source_rows, mask=live, other=0)
        input_scale = tl.load(
            document_scale_input_scales + document * SCALE_STRIDE + scale,
            mask=live,
            other=1.0,
        )
        values = tl.load(
            source_values
            + value_rows[:, None] * SOURCE_WIDTH
            + columns[None, :],
            mask=(
                live[:, None]
                & value_present[:, None]
                & (columns[None, :] < DESTINATION_WIDTH)
                & (columns[None, :] < valid[:, None])
            ),
            other=0.0,
        ) * input_scale[:, None]
        tl.store(
            destination + rows[:, None] * DESTINATION_WIDTH + columns[None, :],
            values,
            mask=live[:, None] & (columns[None, :] < DESTINATION_WIDTH),
        )
        start += ROW_PROGRAMS * BLOCK_ROWS
    if DETAIL:
        tl.store(
            detail_count,
            count,
            mask=(row_program == 0) & (column_program == 0),
        )


@triton.jit
def _prepare_interval_kernel(
    source_values,
    value_source_positions,
    value_source_present,
    valid_counts,
    document_ids,
    scale_ids,
    document_scale_input_scales,
    split_terminal,
    logical_terminal,
    destination,
    detail_count,
    DETAIL: tl.constexpr,
    INDEXED: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    SOURCE_WIDTH: tl.constexpr,
    DESTINATION_WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    _prepare_interval_body(
        source_values,
        value_source_positions,
        value_source_present,
        valid_counts,
        document_ids,
        scale_ids,
        document_scale_input_scales,
        split_terminal,
        logical_terminal,
        destination,
        detail_count,
        tl.program_id(0),
        tl.program_id(1),
        DETAIL=DETAIL,
        INDEXED=INDEXED,
        SCALE_STRIDE=SCALE_STRIDE,
        ROW_CAPACITY=ROW_CAPACITY,
        SOURCE_WIDTH=SOURCE_WIDTH,
        DESTINATION_WIDTH=DESTINATION_WIDTH,
        ROW_PROGRAMS=ROW_PROGRAMS,
        BLOCK_ROWS=BLOCK_ROWS,
        BLOCK_COLUMNS=BLOCK_COLUMNS,
    )


@triton.jit
def _prepare_interval_merged_kernel(
    source_values,
    value_source_positions,
    value_source_present,
    valid_counts,
    document_ids,
    scale_ids,
    document_scale_input_scales,
    split_terminal,
    logical_terminal,
    coarse_destination,
    detail_destination,
    detail_count,
    INDEXED: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    SOURCE_WIDTH: tl.constexpr,
    COARSE_WIDTH: tl.constexpr,
    DETAIL_WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    COARSE_COLUMN_PROGRAMS: tl.constexpr,
    DETAIL_COLUMN_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    """Both scale classes in one launch over a flattened program grid.

    Fusion atomic ``static_tuple_constexpr_launch_merge``: the two-iteration
    Python loop that launched ``_prepare_interval_kernel`` with
    ``DETAIL=False`` then ``DETAIL=True`` becomes one launch whose flat
    program id selects the constexpr-specialized body.
    """

    program = tl.program_id(0)
    coarse_programs = ROW_PROGRAMS * COARSE_COLUMN_PROGRAMS
    if program < coarse_programs:
        _prepare_interval_body(
            source_values,
            value_source_positions,
            value_source_present,
            valid_counts,
            document_ids,
            scale_ids,
            document_scale_input_scales,
            split_terminal,
            logical_terminal,
            coarse_destination,
            detail_count,
            program // COARSE_COLUMN_PROGRAMS,
            program % COARSE_COLUMN_PROGRAMS,
            DETAIL=False,
            INDEXED=INDEXED,
            SCALE_STRIDE=SCALE_STRIDE,
            ROW_CAPACITY=ROW_CAPACITY,
            SOURCE_WIDTH=SOURCE_WIDTH,
            DESTINATION_WIDTH=COARSE_WIDTH,
            ROW_PROGRAMS=ROW_PROGRAMS,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLUMNS=BLOCK_COLUMNS,
        )
    else:
        detail_program = program - coarse_programs
        _prepare_interval_body(
            source_values,
            value_source_positions,
            value_source_present,
            valid_counts,
            document_ids,
            scale_ids,
            document_scale_input_scales,
            split_terminal,
            logical_terminal,
            detail_destination,
            detail_count,
            detail_program // DETAIL_COLUMN_PROGRAMS,
            detail_program % DETAIL_COLUMN_PROGRAMS,
            DETAIL=True,
            INDEXED=INDEXED,
            SCALE_STRIDE=SCALE_STRIDE,
            ROW_CAPACITY=ROW_CAPACITY,
            SOURCE_WIDTH=SOURCE_WIDTH,
            DESTINATION_WIDTH=DETAIL_WIDTH,
            ROW_PROGRAMS=ROW_PROGRAMS,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLUMNS=BLOCK_COLUMNS,
        )


def prepare_counted_coefficient_projection_operands(
    workspace: CountedCoefficientProjectionWorkspace,
    *,
    values: torch.Tensor,
    value_source_positions: torch.Tensor | None,
    value_source_present: torch.Tensor | None,
    valid_counts: torch.Tensor,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    document_scale_input_scales: torch.Tensor,
    scale_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Pack the two contiguous scale classes into stable projection arenas."""

    split_terminal = scale_offsets[1]
    indexed = value_source_positions is not None
    if value_source_positions is None:
        value_source_positions = valid_counts
        value_source_present = valid_counts
    for detail, destination in (
        (False, workspace.coarse_values),
        (True, workspace.detail_values),
    ):
        _prepare_interval_kernel[(
            min(triton.cdiv(workspace.row_capacity, 16), 128),
            triton.cdiv(destination.shape[1], 64),
        )](
            values,
            value_source_positions,
            value_source_present,
            valid_counts,
            document_ids,
            scale_ids,
            document_scale_input_scales,
            split_terminal,
            logical_row_count,
            destination,
            workspace.detail_count,
            DETAIL=detail,
            INDEXED=indexed,
            SCALE_STRIDE=document_scale_input_scales.stride(0),
            ROW_CAPACITY=workspace.row_capacity,
            SOURCE_WIDTH=values.shape[1],
            DESTINATION_WIDTH=destination.shape[1],
            ROW_PROGRAMS=min(triton.cdiv(workspace.row_capacity, 16), 128),
            BLOCK_ROWS=16,
            BLOCK_COLUMNS=64,
        )
    return (
        (workspace.coarse_values, workspace.detail_values),
        (split_terminal, workspace.detail_count),
    )


def prepare_counted_coefficient_projection_operands_merged(
    workspace: CountedCoefficientProjectionWorkspace,
    *,
    values: torch.Tensor,
    value_source_positions: torch.Tensor | None,
    value_source_present: torch.Tensor | None,
    valid_counts: torch.Tensor,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    document_scale_input_scales: torch.Tensor,
    scale_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Same contract as the paired launch, as one merged launch.

    This is the rewrite of fusion atomic ``static_tuple_constexpr_launch_merge``
    found by ``tools/annotate_fusion_atomics.py`` on the Vine lowering of the
    encoder call graph; ``tools/benchmark_prepare_interval_fusion.py`` measures
    it against ``prepare_counted_coefficient_projection_operands``.
    """

    split_terminal = scale_offsets[1]
    indexed = value_source_positions is not None
    if value_source_positions is None:
        value_source_positions = valid_counts
        value_source_present = valid_counts
    row_programs = min(triton.cdiv(workspace.row_capacity, 16), 128)
    coarse_column_programs = triton.cdiv(workspace.coarse_values.shape[1], 64)
    detail_column_programs = triton.cdiv(workspace.detail_values.shape[1], 64)
    _prepare_interval_merged_kernel[(
        row_programs * (coarse_column_programs + detail_column_programs),
    )](
        values,
        value_source_positions,
        value_source_present,
        valid_counts,
        document_ids,
        scale_ids,
        document_scale_input_scales,
        split_terminal,
        logical_row_count,
        workspace.coarse_values,
        workspace.detail_values,
        workspace.detail_count,
        INDEXED=indexed,
        SCALE_STRIDE=document_scale_input_scales.stride(0),
        ROW_CAPACITY=workspace.row_capacity,
        SOURCE_WIDTH=values.shape[1],
        COARSE_WIDTH=workspace.coarse_values.shape[1],
        DETAIL_WIDTH=workspace.detail_values.shape[1],
        ROW_PROGRAMS=row_programs,
        COARSE_COLUMN_PROGRAMS=coarse_column_programs,
        DETAIL_COLUMN_PROGRAMS=detail_column_programs,
        BLOCK_ROWS=16,
        BLOCK_COLUMNS=64,
    )
    return (
        (workspace.coarse_values, workspace.detail_values),
        (split_terminal, workspace.detail_count),
    )


@triton.jit
def _scatter_projected_kernel(
    coarse,
    detail,
    source_to_sequence,
    coarse_count,
    detail_count,
    output,
    DETAIL: tl.constexpr,
    SOURCE_INDEX_BASE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK_ROWS
    columns = (
        tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    )
    coarse_rows = tl.minimum(tl.load(coarse_count), ROW_CAPACITY)
    count = tl.minimum(tl.load(detail_count), ROW_CAPACITY) if DETAIL else coarse_rows
    while start < count:
        rows = start + tl.arange(0, BLOCK_ROWS)
        live = rows < count
        source_rows = coarse_rows + rows if DETAIL else rows
        sequence = tl.load(
            source_to_sequence + source_rows,
            mask=live,
            other=SOURCE_INDEX_BASE,
        ) - SOURCE_INDEX_BASE
        source = detail if DETAIL else coarse
        value = tl.load(
            source + rows[:, None] * WIDTH + columns[None, :],
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        )
        tl.store(
            output + sequence[:, None] * WIDTH + columns[None, :],
            value,
            mask=live[:, None] & (columns[None, :] < WIDTH),
        )
        start += ROW_PROGRAMS * BLOCK_ROWS


@triton.jit
def _gather_projected_gradient_kernel(
    output_gradient,
    source_to_sequence,
    coarse_count,
    detail_count,
    destination,
    DETAIL: tl.constexpr,
    SOURCE_INDEX_BASE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK_ROWS
    columns = (
        tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    )
    coarse_rows = tl.minimum(tl.load(coarse_count), ROW_CAPACITY)
    count = tl.minimum(tl.load(detail_count), ROW_CAPACITY) if DETAIL else coarse_rows
    while start < ROW_CAPACITY:
        rows = start + tl.arange(0, BLOCK_ROWS)
        resident = rows < ROW_CAPACITY
        live = resident & (rows < count)
        source_rows = coarse_rows + rows if DETAIL else rows
        sequence = tl.load(
            source_to_sequence + source_rows,
            mask=live,
            other=SOURCE_INDEX_BASE,
        ) - SOURCE_INDEX_BASE
        value = tl.load(
            output_gradient + sequence[:, None] * WIDTH + columns[None, :],
            mask=live[:, None] & (columns[None, :] < WIDTH),
            other=0.0,
        )
        tl.store(
            destination + rows[:, None] * WIDTH + columns[None, :],
            value,
            mask=resident[:, None] & (columns[None, :] < WIDTH),
        )
        start += ROW_PROGRAMS * BLOCK_ROWS


class _CountedProjectionScatter(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        coarse,
        detail,
        source_to_sequence,
        coarse_count,
        detail_count,
        logical_count,
        source_index_base,
        workspace,
    ):
        output = workspace.projected_output
        coarse_gradient = workspace.coarse_gradient
        detail_gradient = workspace.detail_gradient
        if output.shape != coarse.shape:
            raise ValueError("projection output workspace has the wrong shape")
        if coarse_gradient.shape != coarse.shape or detail_gradient.shape != coarse.shape:
            raise ValueError("projection gradient workspace has the wrong shape")
        row_programs = min(triton.cdiv(output.shape[0], 16), 128)
        grid = (
            row_programs,
            triton.cdiv(output.shape[1], 64),
        )
        for is_detail in (False, True):
            _scatter_projected_kernel[grid](
                coarse,
                detail,
                source_to_sequence,
                coarse_count,
                detail_count,
                output,
                DETAIL=is_detail,
                SOURCE_INDEX_BASE=source_index_base,
                ROW_CAPACITY=output.shape[0],
                WIDTH=output.shape[1],
                ROW_PROGRAMS=row_programs,
                BLOCK_ROWS=16,
                BLOCK_COLUMNS=64,
            )
        ctx.save_for_backward(
            source_to_sequence,
            coarse_count,
            detail_count,
            logical_count,
        )
        ctx.shape = output.shape
        ctx.source_index_base = source_index_base
        ctx.coarse_gradient = coarse_gradient
        ctx.detail_gradient = detail_gradient
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        source_to_sequence, coarse_count, detail_count, logical_count = (
            ctx.saved_tensors
        )
        del logical_count
        coarse_gradient = ctx.coarse_gradient
        detail_gradient = ctx.detail_gradient
        row_programs = min(triton.cdiv(ctx.shape[0], 16), 128)
        grid = (
            row_programs,
            triton.cdiv(ctx.shape[1], 64),
        )
        for is_detail, destination in (
            (False, coarse_gradient),
            (True, detail_gradient),
        ):
            _gather_projected_gradient_kernel[grid](
                output_gradient.contiguous(),
                source_to_sequence,
                coarse_count,
                detail_count,
                destination,
                DETAIL=is_detail,
                SOURCE_INDEX_BASE=ctx.source_index_base,
                ROW_CAPACITY=ctx.shape[0],
                WIDTH=ctx.shape[1],
                ROW_PROGRAMS=row_programs,
                BLOCK_ROWS=16,
                BLOCK_COLUMNS=64,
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


def scatter_counted_projected_rows(
    workspace: CountedCoefficientProjectionWorkspace,
    coarse: torch.Tensor,
    detail: torch.Tensor,
    *,
    source_to_sequence: torch.Tensor,
    scale_offsets: torch.Tensor,
    detail_count: torch.Tensor,
    logical_row_count: torch.Tensor,
    source_index_base: int = 0,
) -> torch.Tensor:
    """Scatter configured projection outputs into document-major order."""

    return _CountedProjectionScatter.apply(
        coarse,
        detail,
        source_to_sequence,
        scale_offsets[1],
        detail_count,
        logical_row_count,
        source_index_base,
        workspace,
    )


__all__ = [
    "CountedCoefficientProjectionWorkspace",
    "allocate_counted_coefficient_projection_workspace",
    "prepare_counted_coefficient_projection_operands",
    "prepare_counted_coefficient_projection_operands_merged",
    "scatter_counted_projected_rows",
]
