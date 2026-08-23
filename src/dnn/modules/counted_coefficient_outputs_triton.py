"""Counted decoder projection operands preserving route row order."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .counted_coefficient_operands_triton import (
    counted_coefficient_channel_lane_layout,
)


class CountedCoefficientOutputWorkspace(NamedTuple):
    row_capacity: int
    channel_lane_capacity: int
    coarse_hidden: torch.Tensor
    detail_hidden: torch.Tensor
    coarse_lane_rows: torch.Tensor
    detail_lane_rows: torch.Tensor
    coarse_lane_ordinals: torch.Tensor
    detail_lane_ordinals: torch.Tensor
    coarse_lane_count: torch.Tensor
    detail_lane_count: torch.Tensor
    detail_count: torch.Tensor
    values: torch.Tensor
    hidden_gradient: torch.Tensor
    coarse_gradient: torch.Tensor
    detail_gradient: torch.Tensor


def allocate_counted_coefficient_output_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    channel_lane_capacity: int,
    hidden_dim: int,
    coarse_width: int,
    detail_width: int,
    output_width: int,
    dtype: torch.dtype,
) -> CountedCoefficientOutputWorkspace:
    return CountedCoefficientOutputWorkspace(
        row_capacity=row_capacity,
        channel_lane_capacity=channel_lane_capacity,
        coarse_hidden=torch.empty(
            channel_lane_capacity,
            hidden_dim,
            dtype=dtype,
            device=reference.device,
        ),
        detail_hidden=torch.empty(
            channel_lane_capacity,
            hidden_dim,
            dtype=dtype,
            device=reference.device,
        ),
        coarse_lane_rows=torch.empty(
            channel_lane_capacity, dtype=torch.int64, device=reference.device
        ),
        detail_lane_rows=torch.empty(
            channel_lane_capacity, dtype=torch.int64, device=reference.device
        ),
        coarse_lane_ordinals=torch.empty(
            channel_lane_capacity, dtype=torch.int64, device=reference.device
        ),
        detail_lane_ordinals=torch.empty(
            channel_lane_capacity, dtype=torch.int64, device=reference.device
        ),
        coarse_lane_count=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        detail_lane_count=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        detail_count=torch.empty((), dtype=torch.int64, device=reference.device),
        values=torch.empty(
            row_capacity,
            output_width,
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


class CountedDecoderChannelLanes(NamedTuple):
    """Runtime decoder lane carriers grouped by coefficient scale class."""

    coarse_hidden: torch.Tensor
    detail_hidden: torch.Tensor
    coarse_rows: torch.Tensor
    detail_rows: torch.Tensor
    coarse_ordinals: torch.Tensor
    detail_ordinals: torch.Tensor
    coarse_terminal: torch.Tensor
    detail_terminal: torch.Tensor
    row_channel_counts: torch.Tensor


def prepare_counted_decoder_channel_lanes(
    workspace: CountedCoefficientOutputWorkspace,
    *,
    hidden: torch.Tensor,
    source_to_sequence: torch.Tensor,
    scale_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
    document_ids: torch.Tensor,
    coefficient_layout_geometry: torch.Tensor,
) -> CountedDecoderChannelLanes:
    """Expand one routed brick state into its exact runtime channel lanes."""

    rows = torch.arange(
        workspace.row_capacity, dtype=torch.int64, device=hidden.device
    )
    row_live = rows < logical_row_count.to(torch.int64)
    safe_documents = document_ids.clamp(
        min=0, max=coefficient_layout_geometry.shape[0] - 1
    ).to(torch.int64)
    channel_counts = coefficient_layout_geometry.index_select(
        0, safe_documents
    )[:, 4].to(torch.int64)
    channel_counts = torch.where(
        row_live, channel_counts, torch.zeros_like(channel_counts)
    )
    coarse_selected = rows < scale_offsets[1].to(torch.int64)
    detail_selected = row_live & ~coarse_selected
    coarse_rows, coarse_ordinals, coarse_terminal = counted_coefficient_channel_lane_layout(
        lane_capacity=workspace.channel_lane_capacity,
        channel_counts=channel_counts,
        selected_rows=coarse_selected,
    )
    detail_rows, detail_ordinals, detail_terminal = counted_coefficient_channel_lane_layout(
        lane_capacity=workspace.channel_lane_capacity,
        channel_counts=channel_counts,
        selected_rows=detail_selected,
    )
    workspace.coarse_lane_rows.copy_(coarse_rows)
    workspace.detail_lane_rows.copy_(detail_rows)
    workspace.coarse_lane_ordinals.copy_(coarse_ordinals)
    workspace.detail_lane_ordinals.copy_(detail_ordinals)
    workspace.coarse_lane_count.copy_(coarse_terminal)
    workspace.detail_lane_count.copy_(detail_terminal)
    sequence = source_to_sequence.clamp(min=0, max=hidden.shape[0] - 1)
    row_hidden = hidden.index_select(0, sequence)
    coarse_scale = torch.where(
        torch.arange(workspace.channel_lane_capacity, device=hidden.device)
        < coarse_terminal,
        channel_counts.index_select(0, coarse_rows).to(hidden.dtype).sqrt(),
        torch.zeros((), dtype=hidden.dtype, device=hidden.device),
    )
    detail_scale = torch.where(
        torch.arange(workspace.channel_lane_capacity, device=hidden.device)
        < detail_terminal,
        channel_counts.index_select(0, detail_rows).to(hidden.dtype).sqrt(),
        torch.zeros((), dtype=hidden.dtype, device=hidden.device),
    )
    workspace.coarse_hidden.copy_(
        row_hidden.index_select(0, coarse_rows) * coarse_scale[:, None]
    )
    workspace.detail_hidden.copy_(
        row_hidden.index_select(0, detail_rows) * detail_scale[:, None]
    )
    return CountedDecoderChannelLanes(
        coarse_hidden=workspace.coarse_hidden,
        detail_hidden=workspace.detail_hidden,
        coarse_rows=workspace.coarse_lane_rows,
        detail_rows=workspace.detail_lane_rows,
        coarse_ordinals=workspace.coarse_lane_ordinals,
        detail_ordinals=workspace.detail_lane_ordinals,
        coarse_terminal=workspace.coarse_lane_count,
        detail_terminal=workspace.detail_lane_count,
        row_channel_counts=channel_counts,
    )


def _scatter_counted_channel_lane_values(
    output: torch.Tensor,
    *,
    lane_values: torch.Tensor,
    lane_rows: torch.Tensor,
    lane_ordinals: torch.Tensor,
    lane_terminal: torch.Tensor,
    channel_counts: torch.Tensor,
    components_per_cell: int,
) -> torch.Tensor:
    lane_live = torch.arange(
        lane_values.shape[0], device=lane_values.device
    ).lt(lane_terminal)
    lane_channels = channel_counts.index_select(0, lane_rows).to(torch.int64)
    scalar = torch.arange(
        lane_values.shape[1], dtype=torch.int64, device=lane_values.device
    )
    cells = torch.div(scalar, components_per_cell, rounding_mode="floor")
    components = scalar.remainder(components_per_cell)
    columns = (
        (cells[None] * components_per_cell + components[None])
        * lane_channels[:, None]
        + lane_ordinals[:, None]
    )
    scalar_live = (
        lane_live[:, None]
        & (lane_ordinals[:, None] < lane_channels[:, None])
        & (columns < output.shape[1])
    )
    flat_indices = (
        lane_rows[:, None] * output.shape[1] + columns
    ).clamp(max=output.numel() - 1)
    output.flatten().scatter_add_(
        0,
        flat_indices.reshape(-1),
        (lane_values * scalar_live.to(lane_values.dtype)).reshape(-1),
    )
    return output


def scatter_counted_decoder_channel_lanes(
    workspace: CountedCoefficientOutputWorkspace,
    *,
    coarse: torch.Tensor,
    detail: torch.Tensor,
    lanes: CountedDecoderChannelLanes,
) -> torch.Tensor:
    """Scatter B/3B lane outputs into compact cell-major brick rows."""

    output = torch.zeros_like(workspace.values)
    _scatter_counted_channel_lane_values(
        output,
        lane_values=coarse,
        lane_rows=lanes.coarse_rows,
        lane_ordinals=lanes.coarse_ordinals,
        lane_terminal=lanes.coarse_terminal,
        channel_counts=lanes.row_channel_counts,
        components_per_cell=1,
    )
    return _scatter_counted_channel_lane_values(
        output,
        lane_values=detail,
        lane_rows=lanes.detail_rows,
        lane_ordinals=lanes.detail_ordinals,
        lane_terminal=lanes.detail_terminal,
        channel_counts=lanes.row_channel_counts,
        components_per_cell=3,
    )


@triton.jit
def _gather_hidden_body(
    hidden,
    source_to_sequence,
    split,
    terminal,
    destination,
    detail_count,
    row_program,
    column_program,
    DETAIL: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    """One scale class of the hidden gather for one (row, column) program."""

    start = row_program * BLOCK_ROWS
    columns = column_program * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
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
            mask=(row_program == 0) & (column_program == 0),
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
    _gather_hidden_body(
        hidden,
        source_to_sequence,
        split,
        terminal,
        destination,
        detail_count,
        tl.program_id(0),
        tl.program_id(1),
        DETAIL=DETAIL,
        ROWS=ROWS,
        WIDTH=WIDTH,
        ROW_PROGRAMS=ROW_PROGRAMS,
        BLOCK_ROWS=BLOCK_ROWS,
        BLOCK_COLUMNS=BLOCK_COLUMNS,
    )


@triton.jit
def _gather_hidden_merged_kernel(
    hidden,
    source_to_sequence,
    split,
    terminal,
    coarse_destination,
    detail_destination,
    detail_count,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    COLUMN_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    """Both scale classes of the hidden gather in one flat-grid launch.

    Fusion atomic ``static_tuple_constexpr_launch_merge``: the two-iteration
    Python loop that launched ``_gather_hidden_kernel`` with ``DETAIL=False``
    (coarse destination) then ``DETAIL=True`` (detail destination) over the
    same ``(ROW_PROGRAMS, COLUMN_PROGRAMS)`` grid becomes one launch over
    ``2 * ROW_PROGRAMS * COLUMN_PROGRAMS`` programs whose flat program id
    selects the constexpr-specialized body.
    """

    program = tl.program_id(0)
    coarse_programs = ROW_PROGRAMS * COLUMN_PROGRAMS
    if program < coarse_programs:
        _gather_hidden_body(
            hidden,
            source_to_sequence,
            split,
            terminal,
            coarse_destination,
            detail_count,
            program // COLUMN_PROGRAMS,
            program % COLUMN_PROGRAMS,
            DETAIL=False,
            ROWS=ROWS,
            WIDTH=WIDTH,
            ROW_PROGRAMS=ROW_PROGRAMS,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLUMNS=BLOCK_COLUMNS,
        )
    else:
        detail_program = program - coarse_programs
        _gather_hidden_body(
            hidden,
            source_to_sequence,
            split,
            terminal,
            detail_destination,
            detail_count,
            detail_program // COLUMN_PROGRAMS,
            detail_program % COLUMN_PROGRAMS,
            DETAIL=True,
            ROWS=ROWS,
            WIDTH=WIDTH,
            ROW_PROGRAMS=ROW_PROGRAMS,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLUMNS=BLOCK_COLUMNS,
        )


@triton.jit
def _scatter_hidden_gradient_body(
    gradient,
    source_to_sequence,
    split,
    count,
    destination,
    row_program,
    column_program,
    GRADIENT_ROW_STRIDE: tl.constexpr,
    GRADIENT_COLUMN_STRIDE: tl.constexpr,
    DETAIL: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    """One scale class of the hidden-gradient scatter for one program."""

    start = row_program * BLOCK_ROWS
    columns = column_program * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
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
    _scatter_hidden_gradient_body(
        gradient,
        source_to_sequence,
        split,
        count,
        destination,
        tl.program_id(0),
        tl.program_id(1),
        GRADIENT_ROW_STRIDE=GRADIENT_ROW_STRIDE,
        GRADIENT_COLUMN_STRIDE=GRADIENT_COLUMN_STRIDE,
        DETAIL=DETAIL,
        ROWS=ROWS,
        WIDTH=WIDTH,
        ROW_PROGRAMS=ROW_PROGRAMS,
        BLOCK_ROWS=BLOCK_ROWS,
        BLOCK_COLUMNS=BLOCK_COLUMNS,
    )


@triton.jit
def _scatter_hidden_gradient_merged_kernel(
    coarse_gradient,
    detail_gradient,
    source_to_sequence,
    split,
    detail_count,
    destination,
    COARSE_GRADIENT_ROW_STRIDE: tl.constexpr,
    COARSE_GRADIENT_COLUMN_STRIDE: tl.constexpr,
    DETAIL_GRADIENT_ROW_STRIDE: tl.constexpr,
    DETAIL_GRADIENT_COLUMN_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    COLUMN_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    """Both scale classes of the hidden-gradient scatter in one launch.

    Fusion atomic ``static_tuple_constexpr_launch_merge``: the two-iteration
    Python loop that launched ``_scatter_hidden_gradient_kernel`` with
    ``DETAIL=False`` (coarse gradient, count ``split``) then ``DETAIL=True``
    (detail gradient, count ``detail_count``) over the same
    ``(ROW_PROGRAMS, COLUMN_PROGRAMS)`` grid becomes one launch over
    ``2 * ROW_PROGRAMS * COLUMN_PROGRAMS`` programs whose flat program id
    selects the constexpr-specialized body.
    """

    program = tl.program_id(0)
    coarse_programs = ROW_PROGRAMS * COLUMN_PROGRAMS
    if program < coarse_programs:
        _scatter_hidden_gradient_body(
            coarse_gradient,
            source_to_sequence,
            split,
            split,
            destination,
            program // COLUMN_PROGRAMS,
            program % COLUMN_PROGRAMS,
            GRADIENT_ROW_STRIDE=COARSE_GRADIENT_ROW_STRIDE,
            GRADIENT_COLUMN_STRIDE=COARSE_GRADIENT_COLUMN_STRIDE,
            DETAIL=False,
            ROWS=ROWS,
            WIDTH=WIDTH,
            ROW_PROGRAMS=ROW_PROGRAMS,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLUMNS=BLOCK_COLUMNS,
        )
    else:
        detail_program = program - coarse_programs
        _scatter_hidden_gradient_body(
            detail_gradient,
            source_to_sequence,
            split,
            detail_count,
            destination,
            detail_program // COLUMN_PROGRAMS,
            detail_program % COLUMN_PROGRAMS,
            GRADIENT_ROW_STRIDE=DETAIL_GRADIENT_ROW_STRIDE,
            GRADIENT_COLUMN_STRIDE=DETAIL_GRADIENT_COLUMN_STRIDE,
            DETAIL=True,
            ROWS=ROWS,
            WIDTH=WIDTH,
            ROW_PROGRAMS=ROW_PROGRAMS,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLUMNS=BLOCK_COLUMNS,
        )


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
        compiling = torch.compiler.is_compiling()
        if compiling:
            # Compile-visible ABI: the gather writes only live rows of each
            # hidden operand (the detail count scalar is always written), so
            # fresh tensors keep the tails defined without aliasing the
            # caller-owned arena (returning a graph-input alias leaks autograd
            # identity across steps under torch.compile). Record the arena
            # gradient geometry so the backward can allocate its fresh buffer
            # without holding the workspace on ctx.
            coarse_hidden = torch.zeros_like(workspace.coarse_hidden)
            detail_hidden = torch.zeros_like(workspace.detail_hidden)
            detail_count = torch.empty_like(workspace.detail_count)
            ctx.hidden_gradient_shape = workspace.hidden_gradient.shape
            ctx.hidden_gradient_dtype = workspace.hidden_gradient.dtype
        else:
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
        ctx.workspace = None if compiling else workspace
        return coarse_hidden, detail_hidden, detail_count

    @staticmethod
    def backward(ctx, coarse_gradient, detail_gradient, _detail_count_gradient):
        source_to_sequence, split, terminal, detail_count = ctx.saved_tensors
        if torch.compiler.is_compiling():
            # Compile-visible ABI: the scatter writes only routed rows, so
            # allocate a fresh zero buffer with the arena gradient's geometry
            # instead of zeroing the caller-owned arena in place (mutating a
            # graph input inside the traced backward is not functionalizable).
            hidden_gradient = torch.zeros(
                ctx.hidden_gradient_shape,
                dtype=ctx.hidden_gradient_dtype,
                device=source_to_sequence.device,
            )
        else:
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


class _CountedHiddenOperandsMerged(torch.autograd.Function):
    """``_CountedHiddenOperands`` with each paired launch merged into one.

    Fusion atomic ``static_tuple_constexpr_launch_merge`` applied to both the
    forward gather loop and the backward scatter loop.
    """

    @staticmethod
    def forward(
        ctx,
        hidden,
        source_to_sequence,
        split,
        terminal,
        workspace,
    ):
        compiling = torch.compiler.is_compiling()
        if compiling:
            # Compile-visible ABI: the gather writes only live rows of each
            # hidden operand (the detail count scalar is always written), so
            # fresh tensors keep the tails defined without aliasing the
            # caller-owned arena (returning a graph-input alias leaks autograd
            # identity across steps under torch.compile). Record the arena
            # gradient geometry so the backward can allocate its fresh buffer
            # without holding the workspace on ctx.
            coarse_hidden = torch.zeros_like(workspace.coarse_hidden)
            detail_hidden = torch.zeros_like(workspace.detail_hidden)
            detail_count = torch.empty_like(workspace.detail_count)
            ctx.hidden_gradient_shape = workspace.hidden_gradient.shape
            ctx.hidden_gradient_dtype = workspace.hidden_gradient.dtype
        else:
            coarse_hidden = workspace.coarse_hidden
            detail_hidden = workspace.detail_hidden
            detail_count = workspace.detail_count
        row_programs = min(128, triton.cdiv(workspace.row_capacity, 16))
        column_programs = triton.cdiv(hidden.shape[1], 64)
        _gather_hidden_merged_kernel[(2 * row_programs * column_programs,)](
            hidden,
            source_to_sequence,
            split,
            terminal,
            coarse_hidden,
            detail_hidden,
            detail_count,
            ROWS=workspace.row_capacity,
            WIDTH=hidden.shape[1],
            ROW_PROGRAMS=row_programs,
            COLUMN_PROGRAMS=column_programs,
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
        ctx.workspace = None if compiling else workspace
        return coarse_hidden, detail_hidden, detail_count

    @staticmethod
    def backward(ctx, coarse_gradient, detail_gradient, _detail_count_gradient):
        source_to_sequence, split, terminal, detail_count = ctx.saved_tensors
        if torch.compiler.is_compiling():
            # Compile-visible ABI: the scatter writes only routed rows, so
            # allocate a fresh zero buffer with the arena gradient's geometry
            # instead of zeroing the caller-owned arena in place (mutating a
            # graph input inside the traced backward is not functionalizable).
            hidden_gradient = torch.zeros(
                ctx.hidden_gradient_shape,
                dtype=ctx.hidden_gradient_dtype,
                device=source_to_sequence.device,
            )
        else:
            hidden_gradient = ctx.workspace.hidden_gradient
            hidden_gradient.zero_()
        row_programs = min(128, triton.cdiv(ctx.hidden_shape[0], 16))
        column_programs = triton.cdiv(ctx.hidden_shape[1], 64)
        _scatter_hidden_gradient_merged_kernel[(
            2 * row_programs * column_programs,
        )](
            coarse_gradient,
            detail_gradient,
            source_to_sequence,
            split,
            detail_count,
            hidden_gradient,
            COARSE_GRADIENT_ROW_STRIDE=coarse_gradient.stride(0),
            COARSE_GRADIENT_COLUMN_STRIDE=coarse_gradient.stride(1),
            DETAIL_GRADIENT_ROW_STRIDE=detail_gradient.stride(0),
            DETAIL_GRADIENT_COLUMN_STRIDE=detail_gradient.stride(1),
            ROWS=ctx.hidden_shape[0],
            WIDTH=ctx.hidden_shape[1],
            ROW_PROGRAMS=row_programs,
            COLUMN_PROGRAMS=column_programs,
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
    output,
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
        tl.store(
            output + rows[:, None] * OUTPUT_WIDTH + columns[None, :],
            item,
            mask=live[:, None] & (columns[None, :] < OUTPUT_WIDTH),
        )
        start += ROW_PROGRAMS * BLOCK_ROWS


@triton.jit
def _publish_values_backward_body(
    output_gradient,
    split,
    terminal,
    coarse_gradient,
    detail_gradient,
    row_program,
    DETAIL: tl.constexpr,
    ROWS: tl.constexpr,
    COARSE_WIDTH: tl.constexpr,
    DETAIL_WIDTH: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    OUTPUT_GRADIENT_ROW_STRIDE: tl.constexpr,
    OUTPUT_GRADIENT_COLUMN_STRIDE: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One scale class of the published-values backward for one row program."""

    row = row_program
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
        destination = detail_gradient if DETAIL else coarse_gradient
        tl.store(
            destination + row * width + columns,
            gradient,
            mask=columns < width,
        )
        row += ROW_PROGRAMS


@triton.jit
def _publish_values_backward_kernel(
    output_gradient,
    split,
    terminal,
    coarse_gradient,
    detail_gradient,
    DETAIL: tl.constexpr,
    ROWS: tl.constexpr,
    COARSE_WIDTH: tl.constexpr,
    DETAIL_WIDTH: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    OUTPUT_GRADIENT_ROW_STRIDE: tl.constexpr,
    OUTPUT_GRADIENT_COLUMN_STRIDE: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _publish_values_backward_body(
        output_gradient,
        split,
        terminal,
        coarse_gradient,
        detail_gradient,
        tl.program_id(0),
        DETAIL=DETAIL,
        ROWS=ROWS,
        COARSE_WIDTH=COARSE_WIDTH,
        DETAIL_WIDTH=DETAIL_WIDTH,
        OUTPUT_WIDTH=OUTPUT_WIDTH,
        OUTPUT_GRADIENT_ROW_STRIDE=OUTPUT_GRADIENT_ROW_STRIDE,
        OUTPUT_GRADIENT_COLUMN_STRIDE=OUTPUT_GRADIENT_COLUMN_STRIDE,
        ROW_PROGRAMS=ROW_PROGRAMS,
        BLOCK=BLOCK,
    )


@triton.jit
def _publish_values_backward_merged_kernel(
    output_gradient,
    split,
    terminal,
    coarse_gradient,
    detail_gradient,
    ROWS: tl.constexpr,
    COARSE_WIDTH: tl.constexpr,
    DETAIL_WIDTH: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    OUTPUT_GRADIENT_ROW_STRIDE: tl.constexpr,
    OUTPUT_GRADIENT_COLUMN_STRIDE: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Both scale classes of the published-values backward in one launch.

    Fusion atomic ``static_tuple_constexpr_launch_merge``: the two-iteration
    Python loop that launched ``_publish_values_backward_kernel`` with
    ``DETAIL=False`` then ``DETAIL=True`` over the same 1-D
    ``(ROW_PROGRAMS,)`` grid becomes one launch over ``2 * ROW_PROGRAMS``
    programs whose flat program id selects the constexpr-specialized body.
    """

    program = tl.program_id(0)
    if program < ROW_PROGRAMS:
        _publish_values_backward_body(
            output_gradient,
            split,
            terminal,
            coarse_gradient,
            detail_gradient,
            program,
            DETAIL=False,
            ROWS=ROWS,
            COARSE_WIDTH=COARSE_WIDTH,
            DETAIL_WIDTH=DETAIL_WIDTH,
            OUTPUT_WIDTH=OUTPUT_WIDTH,
            OUTPUT_GRADIENT_ROW_STRIDE=OUTPUT_GRADIENT_ROW_STRIDE,
            OUTPUT_GRADIENT_COLUMN_STRIDE=OUTPUT_GRADIENT_COLUMN_STRIDE,
            ROW_PROGRAMS=ROW_PROGRAMS,
            BLOCK=BLOCK,
        )
    else:
        _publish_values_backward_body(
            output_gradient,
            split,
            terminal,
            coarse_gradient,
            detail_gradient,
            program - ROW_PROGRAMS,
            DETAIL=True,
            ROWS=ROWS,
            COARSE_WIDTH=COARSE_WIDTH,
            DETAIL_WIDTH=DETAIL_WIDTH,
            OUTPUT_WIDTH=OUTPUT_WIDTH,
            OUTPUT_GRADIENT_ROW_STRIDE=OUTPUT_GRADIENT_ROW_STRIDE,
            OUTPUT_GRADIENT_COLUMN_STRIDE=OUTPUT_GRADIENT_COLUMN_STRIDE,
            ROW_PROGRAMS=ROW_PROGRAMS,
            BLOCK=BLOCK,
        )


class _PublishCountedDecoderValues(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        coarse,
        detail,
        split,
        logical_row_count,
        workspace,
    ):
        compiling = torch.compiler.is_compiling()
        if compiling:
            # Compile-visible ABI: the publish kernel writes only live rows, so
            # a fresh zero tensor keeps the tail defined without aliasing the
            # caller-owned arena (returning a graph-input alias leaks autograd
            # identity across steps under torch.compile). Record the scalar
            # capacity and arena gradient geometry the backward needs so the
            # workspace is not held on ctx.
            output = torch.zeros_like(workspace.values)
            ctx.row_capacity = workspace.row_capacity
            ctx.coarse_gradient_shape = workspace.coarse_gradient.shape
            ctx.coarse_gradient_dtype = workspace.coarse_gradient.dtype
            ctx.detail_gradient_shape = workspace.detail_gradient.shape
            ctx.detail_gradient_dtype = workspace.detail_gradient.dtype
        else:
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
            output,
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
        )
        ctx.output_width = width
        ctx.workspace = None if compiling else workspace
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        split, logical_row_count = ctx.saved_tensors
        if torch.compiler.is_compiling():
            # Compile-visible ABI: the backward writes only live rows of each
            # scale-class gradient, so allocate fresh zero buffers with the
            # arena gradients' geometry instead of zeroing the caller-owned
            # arenas in place (mutating a graph input inside the traced
            # backward is not functionalizable).
            coarse_gradient = torch.zeros(
                ctx.coarse_gradient_shape,
                dtype=ctx.coarse_gradient_dtype,
                device=output_gradient.device,
            )
            detail_gradient = torch.zeros(
                ctx.detail_gradient_shape,
                dtype=ctx.detail_gradient_dtype,
                device=output_gradient.device,
            )
            row_capacity = ctx.row_capacity
        else:
            coarse_gradient = ctx.workspace.coarse_gradient
            detail_gradient = ctx.workspace.detail_gradient
            coarse_gradient.zero_()
            detail_gradient.zero_()
            row_capacity = ctx.workspace.row_capacity
        block = triton.next_power_of_2(ctx.output_width)
        row_programs = min(128, row_capacity)
        for detail_path in (False, True):
            _publish_values_backward_kernel[(row_programs,)](
                output_gradient,
                split,
                logical_row_count,
                coarse_gradient,
                detail_gradient,
                DETAIL=detail_path,
                ROWS=row_capacity,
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
        )


class _PublishCountedDecoderValuesMerged(torch.autograd.Function):
    """``_PublishCountedDecoderValues`` with the backward pair merged.

    Fusion atomic ``static_tuple_constexpr_launch_merge`` applied to the
    backward loop; the forward is the unchanged single launch.
    """

    @staticmethod
    def forward(
        ctx,
        coarse,
        detail,
        split,
        logical_row_count,
        workspace,
    ):
        compiling = torch.compiler.is_compiling()
        if compiling:
            # Compile-visible ABI: the publish kernel writes only live rows, so
            # a fresh zero tensor keeps the tail defined without aliasing the
            # caller-owned arena (returning a graph-input alias leaks autograd
            # identity across steps under torch.compile). Record the scalar
            # capacity and arena gradient geometry the backward needs so the
            # workspace is not held on ctx.
            output = torch.zeros_like(workspace.values)
            ctx.row_capacity = workspace.row_capacity
            ctx.coarse_gradient_shape = workspace.coarse_gradient.shape
            ctx.coarse_gradient_dtype = workspace.coarse_gradient.dtype
            ctx.detail_gradient_shape = workspace.detail_gradient.shape
            ctx.detail_gradient_dtype = workspace.detail_gradient.dtype
        else:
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
            output,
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
        )
        ctx.output_width = width
        ctx.workspace = None if compiling else workspace
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        split, logical_row_count = ctx.saved_tensors
        if torch.compiler.is_compiling():
            # Compile-visible ABI: the backward writes only live rows of each
            # scale-class gradient, so allocate fresh zero buffers with the
            # arena gradients' geometry instead of zeroing the caller-owned
            # arenas in place (mutating a graph input inside the traced
            # backward is not functionalizable).
            coarse_gradient = torch.zeros(
                ctx.coarse_gradient_shape,
                dtype=ctx.coarse_gradient_dtype,
                device=output_gradient.device,
            )
            detail_gradient = torch.zeros(
                ctx.detail_gradient_shape,
                dtype=ctx.detail_gradient_dtype,
                device=output_gradient.device,
            )
            row_capacity = ctx.row_capacity
        else:
            coarse_gradient = ctx.workspace.coarse_gradient
            detail_gradient = ctx.workspace.detail_gradient
            coarse_gradient.zero_()
            detail_gradient.zero_()
            row_capacity = ctx.workspace.row_capacity
        block = triton.next_power_of_2(ctx.output_width)
        row_programs = min(128, row_capacity)
        _publish_values_backward_merged_kernel[(2 * row_programs,)](
            output_gradient,
            split,
            logical_row_count,
            coarse_gradient,
            detail_gradient,
            ROWS=row_capacity,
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
    workspace: CountedCoefficientOutputWorkspace,
) -> torch.Tensor:
    return _PublishCountedDecoderValues.apply(
        coarse,
        detail,
        scale_offsets[1],
        logical_row_count,
        workspace,
    )


def prepare_counted_decoder_hidden_operands_merged(
    workspace: CountedCoefficientOutputWorkspace,
    *,
    hidden: torch.Tensor,
    source_to_sequence: torch.Tensor,
    scale_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
):
    """Same contract as ``prepare_counted_decoder_hidden_operands``.

    Rewrite of fusion atomic ``static_tuple_constexpr_launch_merge``: the
    forward gather pair and the backward scatter pair each run as one
    flat-grid launch.
    """

    coarse, detail, detail_count = _CountedHiddenOperandsMerged.apply(
        hidden,
        source_to_sequence,
        scale_offsets[1],
        logical_row_count,
        workspace,
    )
    return (coarse, detail), (scale_offsets[1], detail_count)


def publish_counted_decoder_values_merged(
    coarse: torch.Tensor,
    detail: torch.Tensor,
    *,
    scale_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
    workspace: CountedCoefficientOutputWorkspace,
) -> torch.Tensor:
    """Same contract as ``publish_counted_decoder_values``.

    Rewrite of fusion atomic ``static_tuple_constexpr_launch_merge``: the
    backward launch pair runs as one flat-grid launch.
    """

    return _PublishCountedDecoderValuesMerged.apply(
        coarse,
        detail,
        scale_offsets[1],
        logical_row_count,
        workspace,
    )


__all__ = [
    "CountedCoefficientOutputWorkspace",
    "allocate_counted_coefficient_output_workspace",
    "prepare_counted_decoder_hidden_operands",
    "prepare_counted_decoder_hidden_operands_merged",
    "publish_counted_decoder_values",
    "publish_counted_decoder_values_merged",
]
