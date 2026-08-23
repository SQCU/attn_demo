"""Stable coarse/detail coefficient operands for configured projections."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class CountedCoefficientProjectionWorkspace(NamedTuple):
    """Two semantic scale-class arenas and their device terminals."""

    row_capacity: int
    channel_lane_capacity: int
    coarse_values: torch.Tensor
    detail_values: torch.Tensor
    coarse_lane_rows: torch.Tensor
    detail_lane_rows: torch.Tensor
    coarse_lane_ordinals: torch.Tensor
    detail_lane_ordinals: torch.Tensor
    coarse_lane_count: torch.Tensor
    detail_lane_count: torch.Tensor
    detail_count: torch.Tensor
    projected_output: torch.Tensor
    coarse_gradient: torch.Tensor
    detail_gradient: torch.Tensor


def allocate_counted_coefficient_projection_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    channel_lane_capacity: int,
    coarse_width: int,
    detail_width: int,
    projected_width: int,
    dtype: torch.dtype,
) -> CountedCoefficientProjectionWorkspace:
    """Allocate reusable operands from an outer source-owned capacity."""

    return CountedCoefficientProjectionWorkspace(
        row_capacity=row_capacity,
        channel_lane_capacity=channel_lane_capacity,
        coarse_values=torch.empty(
            channel_lane_capacity,
            coarse_width,
            dtype=dtype,
            device=reference.device,
        ),
        detail_values=torch.empty(
            channel_lane_capacity,
            detail_width,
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


class CountedCoefficientChannelLanes(NamedTuple):
    """Runtime channel lanes for the two shared coefficient projections."""

    coarse_values: torch.Tensor
    detail_values: torch.Tensor
    coarse_rows: torch.Tensor
    detail_rows: torch.Tensor
    coarse_ordinals: torch.Tensor
    detail_ordinals: torch.Tensor
    coarse_terminal: torch.Tensor
    detail_terminal: torch.Tensor
    detail_row_terminal: torch.Tensor
    row_channel_counts: torch.Tensor


def channel_lane_capacity_from_detail_width(
    row_capacity: int,
    detail_width: int,
    detail_lane_width: int,
) -> int:
    """Bound runtime channel lanes by physical detail-row storage."""

    return row_capacity * detail_width // detail_lane_width


def counted_coefficient_channel_lane_layout(
    *,
    lane_capacity: int,
    channel_counts: torch.Tensor,
    selected_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    counts = channel_counts * selected_rows.to(channel_counts.dtype)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    lanes = torch.arange(
        lane_capacity, dtype=torch.int64, device=channel_counts.device
    )
    live = lanes < offsets[-1]
    rows = torch.bucketize(lanes, offsets[1:], right=True)
    rows = torch.where(live, rows, torch.zeros_like(rows))
    ordinals = lanes - offsets.index_select(0, rows)
    ordinals = torch.where(live, ordinals, torch.zeros_like(ordinals))
    return rows, ordinals, offsets[-1]


def _copy_channel_lane_values(
    destination: torch.Tensor,
    *,
    values: torch.Tensor,
    value_source_positions: torch.Tensor | None,
    value_source_present: torch.Tensor | None,
    valid_counts: torch.Tensor,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    document_scale_input_scales: torch.Tensor | None,
    channel_counts: torch.Tensor,
    rows: torch.Tensor,
    ordinals: torch.Tensor,
    terminal: torch.Tensor,
    components_per_cell: int,
) -> torch.Tensor:
    lane_live = torch.arange(
        destination.shape[0], device=destination.device
    ).lt(terminal)
    source_rows = rows
    if value_source_positions is not None:
        source_rows = value_source_positions.index_select(0, rows).to(torch.int64)
    source_present = lane_live
    if value_source_present is not None:
        source_present = source_present & value_source_present.index_select(
            0, rows
        ).to(torch.bool)
    source_valid = valid_counts.index_select(0, rows).to(torch.int64)
    source_channels = channel_counts.index_select(0, rows)
    scalar = torch.arange(
        destination.shape[1], dtype=torch.int64, device=destination.device
    )
    cells = torch.div(scalar, components_per_cell, rounding_mode="floor")
    components = scalar.remainder(components_per_cell)
    columns = (
        (cells[None] * components_per_cell + components[None])
        * source_channels[:, None]
        + ordinals[:, None]
    )
    source_width = values.shape[1]
    safe_columns = columns.clamp(0, source_width - 1)
    gathered = values[source_rows[:, None], safe_columns]
    scalar_live = (
        lane_live[:, None]
        & source_present[:, None]
        & (ordinals[:, None] < source_channels[:, None])
        & (columns < source_valid[:, None])
        & (columns < source_width)
    )
    row_scales = scale_ids.index_select(0, rows).to(torch.int64)
    row_documents = document_ids.index_select(0, rows).to(torch.int64)
    input_scales = (
        torch.ones((), dtype=gathered.dtype, device=gathered.device)
        if document_scale_input_scales is None
        else document_scale_input_scales[
            row_documents,
            row_scales,
        ].to(gathered.dtype)
    )
    destination.copy_(torch.where(scalar_live, gathered, 0.0) * input_scales[:, None])
    return destination


def prepare_counted_coefficient_channel_lanes(
    workspace: CountedCoefficientProjectionWorkspace,
    *,
    values: torch.Tensor,
    value_source_positions: torch.Tensor | None,
    value_source_present: torch.Tensor | None,
    valid_counts: torch.Tensor,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    coefficient_layout_geometry: torch.Tensor,
    document_scale_input_scales: torch.Tensor | None,
    scale_offsets: torch.Tensor,
    logical_row_count: torch.Tensor,
) -> CountedCoefficientChannelLanes:
    """Unpack compact cell-major rows into runtime channel lanes.

    The lane carrier is a high-water arena only.  Exact per-document channel
    cardinality comes from layout geometry and consumes no attention tokens.
    """

    row_indices = torch.arange(
        workspace.row_capacity, dtype=torch.int64, device=values.device
    )
    row_live = row_indices < logical_row_count.to(torch.int64)
    safe_documents = document_ids.clamp(
        min=0, max=coefficient_layout_geometry.shape[0] - 1
    ).to(torch.int64)
    channel_counts = coefficient_layout_geometry.index_select(
        0, safe_documents
    )[:, 4].to(torch.int64)
    channel_counts = torch.where(
        row_live, channel_counts, torch.zeros_like(channel_counts)
    )
    coarse_rows = row_indices < scale_offsets[1].to(torch.int64)
    detail_rows = row_live & ~coarse_rows
    coarse_rows, coarse_ordinals, coarse_terminal = counted_coefficient_channel_lane_layout(
        lane_capacity=workspace.channel_lane_capacity,
        channel_counts=channel_counts,
        selected_rows=coarse_rows,
    )
    detail_rows, detail_ordinals, detail_terminal = counted_coefficient_channel_lane_layout(
        lane_capacity=workspace.channel_lane_capacity,
        channel_counts=channel_counts,
        selected_rows=detail_rows,
    )
    workspace.coarse_lane_rows.copy_(coarse_rows)
    workspace.detail_lane_rows.copy_(detail_rows)
    workspace.coarse_lane_ordinals.copy_(coarse_ordinals)
    workspace.detail_lane_ordinals.copy_(detail_ordinals)
    workspace.coarse_lane_count.copy_(coarse_terminal)
    workspace.detail_lane_count.copy_(detail_terminal)
    workspace.detail_count.copy_(
        (logical_row_count.to(torch.int64) - scale_offsets[1].to(torch.int64))
        .clamp_min(0)
    )
    coarse_values = _copy_channel_lane_values(
        workspace.coarse_values,
        values=values,
        value_source_positions=value_source_positions,
        value_source_present=value_source_present,
        valid_counts=valid_counts,
        document_ids=document_ids,
        scale_ids=scale_ids,
        document_scale_input_scales=document_scale_input_scales,
        channel_counts=channel_counts,
        rows=coarse_rows,
        ordinals=coarse_ordinals,
        terminal=coarse_terminal,
        components_per_cell=1,
    )
    detail_values = _copy_channel_lane_values(
        workspace.detail_values,
        values=values,
        value_source_positions=value_source_positions,
        value_source_present=value_source_present,
        valid_counts=valid_counts,
        document_ids=document_ids,
        scale_ids=scale_ids,
        document_scale_input_scales=document_scale_input_scales,
        channel_counts=channel_counts,
        rows=detail_rows,
        ordinals=detail_ordinals,
        terminal=detail_terminal,
        components_per_cell=3,
    )
    return CountedCoefficientChannelLanes(
        coarse_values=coarse_values,
        detail_values=detail_values,
        coarse_rows=workspace.coarse_lane_rows,
        detail_rows=workspace.detail_lane_rows,
        coarse_ordinals=workspace.coarse_lane_ordinals,
        detail_ordinals=workspace.detail_lane_ordinals,
        coarse_terminal=workspace.coarse_lane_count,
        detail_terminal=workspace.detail_lane_count,
        detail_row_terminal=workspace.detail_count,
        row_channel_counts=channel_counts,
    )


def reduce_counted_coefficient_channel_lanes(
    workspace: CountedCoefficientProjectionWorkspace,
    *,
    coarse: torch.Tensor,
    detail: torch.Tensor,
    coarse_rows: torch.Tensor,
    detail_rows: torch.Tensor,
    coarse_terminal: torch.Tensor,
    detail_terminal: torch.Tensor,
    row_channel_counts: torch.Tensor,
    coarse_row_terminal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Segment-sum channel-lane states back to their single brick token."""

    coarse_live = torch.arange(
        workspace.channel_lane_capacity, device=coarse.device
    ).lt(coarse_terminal)
    detail_live = torch.arange(
        workspace.channel_lane_capacity, device=detail.device
    ).lt(detail_terminal)
    coarse_rows = coarse_rows.to(torch.int64)
    detail_rows = detail_rows.to(torch.int64)
    coarse_row_terminal = coarse_row_terminal.to(torch.int64)
    coarse_normalization = torch.where(
        coarse_live,
        row_channel_counts.index_select(0, coarse_rows).to(coarse.dtype).rsqrt(),
        torch.zeros((), dtype=coarse.dtype, device=coarse.device),
    )
    detail_normalization = torch.where(
        detail_live,
        row_channel_counts.index_select(0, detail_rows).to(detail.dtype).rsqrt(),
        torch.zeros((), dtype=detail.dtype, device=detail.device),
    )
    coarse_result = torch.zeros_like(workspace.projected_output)
    detail_result = torch.zeros_like(workspace.projected_output)
    coarse_result.index_add_(
        0,
        coarse_rows,
        coarse * coarse_normalization[:, None],
    )
    detail_result.index_add_(
        0,
        torch.where(
            detail_live,
            detail_rows - coarse_row_terminal,
            torch.zeros_like(detail_rows),
        ),
        detail * detail_normalization[:, None],
    )
    return coarse_result, detail_result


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
def _scatter_projected_body(
    coarse,
    detail,
    source_to_sequence,
    coarse_count,
    detail_count,
    output,
    row_program,
    column_program,
    DETAIL: tl.constexpr,
    SOURCE_INDEX_BASE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    """One scale class of the projected scatter for one (row, column) program."""

    start = row_program * BLOCK_ROWS
    columns = column_program * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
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
    _scatter_projected_body(
        coarse,
        detail,
        source_to_sequence,
        coarse_count,
        detail_count,
        output,
        tl.program_id(0),
        tl.program_id(1),
        DETAIL=DETAIL,
        SOURCE_INDEX_BASE=SOURCE_INDEX_BASE,
        ROW_CAPACITY=ROW_CAPACITY,
        WIDTH=WIDTH,
        ROW_PROGRAMS=ROW_PROGRAMS,
        BLOCK_ROWS=BLOCK_ROWS,
        BLOCK_COLUMNS=BLOCK_COLUMNS,
    )


@triton.jit
def _scatter_projected_merged_kernel(
    coarse,
    detail,
    source_to_sequence,
    coarse_count,
    detail_count,
    output,
    SOURCE_INDEX_BASE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    COLUMN_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    """Both scale classes of the scatter in one launch over a flat grid.

    Fusion atomic ``static_tuple_constexpr_launch_merge``: the two-iteration
    Python loop that launched ``_scatter_projected_kernel`` with
    ``DETAIL=False`` then ``DETAIL=True`` over one shared grid becomes one
    launch over ``2 * ROW_PROGRAMS * COLUMN_PROGRAMS`` programs; the first
    half selects ``DETAIL=False`` and the second half ``DETAIL=True``.
    """

    program = tl.program_id(0)
    branch_programs = ROW_PROGRAMS * COLUMN_PROGRAMS
    if program < branch_programs:
        _scatter_projected_body(
            coarse,
            detail,
            source_to_sequence,
            coarse_count,
            detail_count,
            output,
            program // COLUMN_PROGRAMS,
            program % COLUMN_PROGRAMS,
            DETAIL=False,
            SOURCE_INDEX_BASE=SOURCE_INDEX_BASE,
            ROW_CAPACITY=ROW_CAPACITY,
            WIDTH=WIDTH,
            ROW_PROGRAMS=ROW_PROGRAMS,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLUMNS=BLOCK_COLUMNS,
        )
    else:
        detail_program = program - branch_programs
        _scatter_projected_body(
            coarse,
            detail,
            source_to_sequence,
            coarse_count,
            detail_count,
            output,
            detail_program // COLUMN_PROGRAMS,
            detail_program % COLUMN_PROGRAMS,
            DETAIL=True,
            SOURCE_INDEX_BASE=SOURCE_INDEX_BASE,
            ROW_CAPACITY=ROW_CAPACITY,
            WIDTH=WIDTH,
            ROW_PROGRAMS=ROW_PROGRAMS,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLUMNS=BLOCK_COLUMNS,
        )


@triton.jit
def _gather_projected_gradient_body(
    output_gradient,
    source_to_sequence,
    coarse_count,
    detail_count,
    destination,
    row_program,
    column_program,
    DETAIL: tl.constexpr,
    SOURCE_INDEX_BASE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    """One scale class of the gradient gather for one (row, column) program."""

    start = row_program * BLOCK_ROWS
    columns = column_program * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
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
    _gather_projected_gradient_body(
        output_gradient,
        source_to_sequence,
        coarse_count,
        detail_count,
        destination,
        tl.program_id(0),
        tl.program_id(1),
        DETAIL=DETAIL,
        SOURCE_INDEX_BASE=SOURCE_INDEX_BASE,
        ROW_CAPACITY=ROW_CAPACITY,
        WIDTH=WIDTH,
        ROW_PROGRAMS=ROW_PROGRAMS,
        BLOCK_ROWS=BLOCK_ROWS,
        BLOCK_COLUMNS=BLOCK_COLUMNS,
    )


@triton.jit
def _gather_projected_gradient_merged_kernel(
    output_gradient,
    source_to_sequence,
    coarse_count,
    detail_count,
    coarse_gradient,
    detail_gradient,
    SOURCE_INDEX_BASE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    COLUMN_PROGRAMS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    """Both scale classes of the gradient gather in one launch over a flat grid.

    Fusion atomic ``static_tuple_constexpr_launch_merge``: the two-iteration
    Python loop that launched ``_gather_projected_gradient_kernel`` with
    ``(DETAIL=False, coarse_gradient)`` then ``(DETAIL=True, detail_gradient)``
    over one shared grid becomes one launch over
    ``2 * ROW_PROGRAMS * COLUMN_PROGRAMS`` programs; the first half selects
    ``DETAIL=False`` writing ``coarse_gradient`` and the second half selects
    ``DETAIL=True`` writing ``detail_gradient``.
    """

    program = tl.program_id(0)
    branch_programs = ROW_PROGRAMS * COLUMN_PROGRAMS
    if program < branch_programs:
        _gather_projected_gradient_body(
            output_gradient,
            source_to_sequence,
            coarse_count,
            detail_count,
            coarse_gradient,
            program // COLUMN_PROGRAMS,
            program % COLUMN_PROGRAMS,
            DETAIL=False,
            SOURCE_INDEX_BASE=SOURCE_INDEX_BASE,
            ROW_CAPACITY=ROW_CAPACITY,
            WIDTH=WIDTH,
            ROW_PROGRAMS=ROW_PROGRAMS,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLUMNS=BLOCK_COLUMNS,
        )
    else:
        detail_program = program - branch_programs
        _gather_projected_gradient_body(
            output_gradient,
            source_to_sequence,
            coarse_count,
            detail_count,
            detail_gradient,
            detail_program // COLUMN_PROGRAMS,
            detail_program % COLUMN_PROGRAMS,
            DETAIL=True,
            SOURCE_INDEX_BASE=SOURCE_INDEX_BASE,
            ROW_CAPACITY=ROW_CAPACITY,
            WIDTH=WIDTH,
            ROW_PROGRAMS=ROW_PROGRAMS,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLUMNS=BLOCK_COLUMNS,
        )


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
        if torch.compiler.is_compiling():
            # Compile-visible path: publish a fresh output instead of the
            # caller-owned arena (returning a graph-input alias leaks
            # autograd identity across steps).  The scatter writes only live
            # rows, so the tail must be defined: zeros_like.
            output = torch.zeros_like(workspace.projected_output)
        else:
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
        if torch.compiler.is_compiling():
            # Compile-visible path: do not keep the arena gradient buffers on
            # ctx; backward allocates fresh tensors of their shape/dtype.
            ctx.coarse_gradient = None
            ctx.detail_gradient = None
            ctx.gradient_dtype = coarse_gradient.dtype
        else:
            ctx.coarse_gradient = coarse_gradient
            ctx.detail_gradient = detail_gradient
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        source_to_sequence, coarse_count, detail_count, logical_count = (
            ctx.saved_tensors
        )
        del logical_count
        if torch.compiler.is_compiling():
            # Compile-visible path: fresh gradient tensors of the arena
            # buffers' shape/dtype instead of writing into graph inputs.  The
            # gather writes every physical row (zeros past the live count), so
            # the buffers need no initialisation.
            coarse_gradient = torch.empty(
                ctx.shape, dtype=ctx.gradient_dtype, device=output_gradient.device
            )
            detail_gradient = torch.empty(
                ctx.shape, dtype=ctx.gradient_dtype, device=output_gradient.device
            )
        else:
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


class _CountedProjectionScatterMerged(torch.autograd.Function):
    """``_CountedProjectionScatter`` with each launch pair merged into one.

    Fusion atomic ``static_tuple_constexpr_launch_merge`` applied to both the
    forward scatter loop and the backward gather loop; the ctx bookkeeping,
    shape checks and return tuple are those of ``_CountedProjectionScatter``.
    """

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
        if torch.compiler.is_compiling():
            # Compile-visible path: publish a fresh output instead of the
            # caller-owned arena (returning a graph-input alias leaks
            # autograd identity across steps).  The scatter writes only live
            # rows, so the tail must be defined: zeros_like.
            output = torch.zeros_like(workspace.projected_output)
        else:
            output = workspace.projected_output
        coarse_gradient = workspace.coarse_gradient
        detail_gradient = workspace.detail_gradient
        if output.shape != coarse.shape:
            raise ValueError("projection output workspace has the wrong shape")
        if coarse_gradient.shape != coarse.shape or detail_gradient.shape != coarse.shape:
            raise ValueError("projection gradient workspace has the wrong shape")
        row_programs = min(triton.cdiv(output.shape[0], 16), 128)
        column_programs = triton.cdiv(output.shape[1], 64)
        _scatter_projected_merged_kernel[(2 * row_programs * column_programs,)](
            coarse,
            detail,
            source_to_sequence,
            coarse_count,
            detail_count,
            output,
            SOURCE_INDEX_BASE=source_index_base,
            ROW_CAPACITY=output.shape[0],
            WIDTH=output.shape[1],
            ROW_PROGRAMS=row_programs,
            COLUMN_PROGRAMS=column_programs,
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
        if torch.compiler.is_compiling():
            # Compile-visible path: do not keep the arena gradient buffers on
            # ctx; backward allocates fresh tensors of their shape/dtype.
            ctx.coarse_gradient = None
            ctx.detail_gradient = None
            ctx.gradient_dtype = coarse_gradient.dtype
        else:
            ctx.coarse_gradient = coarse_gradient
            ctx.detail_gradient = detail_gradient
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        source_to_sequence, coarse_count, detail_count, logical_count = (
            ctx.saved_tensors
        )
        del logical_count
        if torch.compiler.is_compiling():
            # Compile-visible path: fresh gradient tensors of the arena
            # buffers' shape/dtype instead of writing into graph inputs.  The
            # gather writes every physical row (zeros past the live count), so
            # the buffers need no initialisation.
            coarse_gradient = torch.empty(
                ctx.shape, dtype=ctx.gradient_dtype, device=output_gradient.device
            )
            detail_gradient = torch.empty(
                ctx.shape, dtype=ctx.gradient_dtype, device=output_gradient.device
            )
        else:
            coarse_gradient = ctx.coarse_gradient
            detail_gradient = ctx.detail_gradient
        row_programs = min(triton.cdiv(ctx.shape[0], 16), 128)
        column_programs = triton.cdiv(ctx.shape[1], 64)
        _gather_projected_gradient_merged_kernel[(
            2 * row_programs * column_programs,
        )](
            output_gradient.contiguous(),
            source_to_sequence,
            coarse_count,
            detail_count,
            coarse_gradient,
            detail_gradient,
            SOURCE_INDEX_BASE=ctx.source_index_base,
            ROW_CAPACITY=ctx.shape[0],
            WIDTH=ctx.shape[1],
            ROW_PROGRAMS=row_programs,
            COLUMN_PROGRAMS=column_programs,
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


def scatter_counted_projected_rows_merged(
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
    """Same contract as ``scatter_counted_projected_rows``, as merged launches.

    This is the rewrite of fusion atomic ``static_tuple_constexpr_launch_merge``
    for the forward scatter and backward gather launch pairs of
    ``_CountedProjectionScatter``.
    """

    return _CountedProjectionScatterMerged.apply(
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
    "scatter_counted_projected_rows_merged",
]
