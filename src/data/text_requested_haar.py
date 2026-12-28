"""Analytic sparse Haar evaluation of immutable authored text scenes.

Sparse native glyph cells are reduced by document and authored lattice
coordinate before any query geometry is applied. Optical density is scalar;
the three value lanes retain their exact chromatically shifted query preimages.
Retained sparse row integrals answer coefficient-boundary queries through
the shared constant-piece Haar interval functional. The selected row is the join key and
output position; no coefficient candidate, membership search, incidence
relation, address-key relation, or expanded rectangle is materialized.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .haar import haar_axis_interval_weight_sum_tl, haar_axis_weight_piece_tl
from .haar_coefficient_source import HaarTaskBasisValueRequest
from .source_sampling import exclusive_prefix_offsets
from .ragged_search_triton import find_ragged_segment
from .sparse_renderers.text import AuthoredTextScene
from .text_native_coverage_triton import (
    reduce_authored_text_native_cell_densities,
    TextNativeCellDensityRelation,
    TextNativeCoverageArena,
    TextNativeCoveragePlan,
)
from .text_sparse_scene import TextSceneArtifact


class TextNativeCellIndex(NamedTuple):
    """Packed native-row and native-column search ranges by document."""

    document_row_offsets: torch.Tensor
    row_coordinates: torch.Tensor
    row_cell_offsets: torch.Tensor


class TextHaarAnalysisPlan(NamedTuple):
    """Sparse authored cells retained behind the common Haar tensor."""

    native_cells: TextNativeCellDensityRelation
    native_cell_index: TextNativeCellIndex
    query_grid_sizes: torch.Tensor
    level_counts: torch.Tensor
    column_moments: torch.Tensor


class TextHaarTransform(NamedTuple):
    """One retained analytic text scene and its coefficient projection plan."""

    scene: AuthoredTextScene
    analysis: TextHaarAnalysisPlan
    solid_rgb_uint8: torch.Tensor


@triton.jit(do_not_specialize=["cell_capacity"])
def _mark_native_cell_row_starts_kernel(
    native_cell_count,
    native_cell_documents,
    native_cell_rows,
    row_start_flags,
    cell_capacity,
    BLOCK: tl.constexpr,
):
    cell = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    logical_count = tl.load(native_cell_count)
    physical = cell < cell_capacity
    live = physical & (cell < logical_count)
    document = tl.load(
        native_cell_documents + cell,
        mask=live,
        other=0,
    ).to(tl.int64)
    native_row = tl.load(
        native_cell_rows + cell,
        mask=live,
        other=0,
    ).to(tl.int64)
    has_previous = live & (cell > 0)
    previous_document = tl.load(
        native_cell_documents + cell - 1,
        mask=has_previous,
        other=-1,
    ).to(tl.int64)
    previous_row = tl.load(
        native_cell_rows + cell - 1,
        mask=has_previous,
        other=-1,
    ).to(tl.int64)
    starts = live & (
        (cell == 0)
        | (document != previous_document)
        | (native_row != previous_row)
    )
    tl.store(
        row_start_flags + cell,
        starts.to(tl.int64),
        mask=physical,
    )


@triton.jit(do_not_specialize=["cell_capacity", "documents"])
def _emit_native_cell_row_index_kernel(
    native_cell_count,
    native_cell_documents,
    native_cell_rows,
    row_group_positions,
    document_row_counts,
    row_coordinates,
    row_cell_offsets,
    cell_capacity,
    documents,
    BLOCK: tl.constexpr,
):
    cell = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    logical_count = tl.load(native_cell_count)
    live = cell < tl.minimum(cell_capacity, logical_count)
    group = tl.load(row_group_positions + cell, mask=live, other=0)
    previous_group = tl.load(
        row_group_positions + cell - 1,
        mask=live & (cell > 0),
        other=-1,
    )
    starts = live & ((cell == 0) | (group != previous_group))
    document = tl.load(
        native_cell_documents + cell,
        mask=starts,
        other=documents,
    ).to(tl.int64)
    tl.store(
        row_coordinates + group,
        tl.load(native_cell_rows + cell, mask=starts, other=0),
        mask=starts,
    )
    tl.store(row_cell_offsets + group, cell, mask=starts)
    tl.atomic_add(
        document_row_counts + document,
        1,
        mask=starts & (document < documents),
    )
    tl.store(
        row_cell_offsets + group + 1,
        logical_count,
        mask=live & (cell == logical_count - 1),
    )


@triton.jit
def _query_cell_interval_tl(
    native_coordinate,
    channel_offset,
    chromatic_shift,
    scene_offset,
    scale,
    query_extent,
    scene_extent,
):
    scene_start = tl.ceil(
        scene_offset
        + scale * (native_coordinate + channel_offset * chromatic_shift)
    )
    scene_stop = tl.ceil(
        scene_offset
        + scale * (native_coordinate + 1.0 + channel_offset * chromatic_shift)
    )
    query_start = tl.ceil(
        scene_start * query_extent.to(tl.float32) / scene_extent - 0.5
    ).to(tl.int64)
    query_stop = tl.ceil(
        scene_stop * query_extent.to(tl.float32) / scene_extent - 0.5
    ).to(tl.int64)
    return (
        tl.minimum(tl.maximum(query_start, 0), query_extent),
        tl.minimum(tl.maximum(query_stop, 0), query_extent),
    )


@triton.jit
def _native_interval_lower_bound_tl(
    native_coordinates,
    begin,
    limit,
    active,
    support_boundary,
    channel_offset,
    chromatic_shift,
    scene_offset,
    scale,
    query_extent,
    scene_extent,
    INTERVAL_STOPS: tl.constexpr,
):
    """Lower bound monotone query starts, or first stop above a boundary."""

    integer_zeros = tl.zeros(channel_offset.shape, tl.int64)
    low = begin.to(tl.int64) + integer_zeros
    high = limit.to(tl.int64) + integer_zeros
    searching = active & (low < high)
    while tl.sum(searching.to(tl.int32)) > 0:
        middle = (low + high) // 2
        native_coordinate = tl.load(
            native_coordinates + middle,
            mask=searching,
            other=0,
        ).to(tl.float32)
        query_start, query_stop = _query_cell_interval_tl(
            native_coordinate,
            channel_offset,
            chromatic_shift,
            scene_offset,
            scale,
            query_extent,
            scene_extent,
        )
        if INTERVAL_STOPS:
            advances = query_stop <= support_boundary
        else:
            advances = query_start < support_boundary
        low = tl.where(searching & advances, middle + 1, low)
        high = tl.where(searching & ~advances, middle, high)
        searching = active & (low < high)
    return low


@triton.jit(do_not_specialize=["document_count"])
def _text_column_moments_kernel(
    document_row_offsets, row_cell_offsets, native_documents, native_columns,
    density, scene_values, scene_offsets, query_sizes, moments, document_count,
    CHANNELS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Retain each sparse native row's exact shifted column integrals once."""

    row_count = tl.load(document_row_offsets + document_count)
    row = tl.program_id(0).to(tl.int64)
    channel = tl.arange(0, CHANNELS).to(tl.int64)
    while row < row_count:
        begin = tl.load(row_cell_offsets + row).to(tl.int64)
        limit = tl.load(row_cell_offsets + row + 1).to(tl.int64)
        document = tl.load(native_documents + begin)
        scene = tl.load(scene_offsets + document)
        width = tl.load(query_sizes + document * 2 + 1).to(tl.int64)
        scene_width = tl.load(scene_values + scene + 8).to(tl.float32)
        scale = tl.load(scene_values + scene + 12).to(tl.float32) / 65536.0
        offset = tl.load(scene_values + scene + 13).to(tl.float32) / 65536.0
        shift = tl.load(scene_values + scene + 3).to(tl.float32) / 65536.0
        carry = tl.zeros((CHANNELS,), tl.float64)
        position = begin
        while position < limit:
            cells = position + tl.arange(0, BLOCK).to(tl.int64)
            live = cells < limit
            column = tl.load(native_columns + cells, live, other=0).to(tl.float32)
            start, stop = _query_cell_interval_tl(
                column[None, :], channel[:, None].to(tl.float32) - 1.0,
                shift, offset, scale, width, scene_width,
            )
            optical = tl.minimum(tl.load(density + cells, live, other=0), (1 << 21) - 1).to(tl.float32)
            alpha = tl.where(optical == (1 << 21) - 1, 1.0, 1.0 - libdevice.exp(-optical / 4096.0))
            mass = tl.where(live[None, :] & (channel[:, None] < 3),
                            alpha[None, :].to(tl.float64) * (stop - start).to(tl.float64), 0.0)
            prefix = tl.cumsum(mass, axis=1) + carry[:, None]
            tl.store(moments + cells[None, :] * 3 + channel[:, None], prefix,
                     live[None, :] & (channel[:, None] < 3))
            carry += tl.sum(mass, axis=1)
            position += BLOCK
        row += tl.num_programs(0)


@triton.jit
def _text_column_integral_tl(
    boundary, begin, limit, search_begin, active, channel, native_columns, density, moments,
    shift, offset, scale, width, scene_width,
):
    """Query one sparse row prefix, correcting only its last partial cell."""

    interior = active & (boundary > 0) & (boundary < width)
    terminal = _native_interval_lower_bound_tl(
        native_columns, search_begin, limit, interior, boundary,
        channel.to(tl.float32) - 1.0, shift, offset, scale, width, scene_width,
        INTERVAL_STOPS=False,
    )
    terminal = tl.where(boundary <= 0, begin, tl.where(boundary >= width, limit, terminal))
    present = active & (terminal > begin)
    last = terminal - 1
    prefix = tl.load(moments + last * 3 + channel, present, other=0)
    partial = present & interior
    column = tl.load(native_columns + last, partial, other=0).to(tl.float32)
    start, stop = _query_cell_interval_tl(
        column, channel.to(tl.float32) - 1.0, shift, offset, scale, width, scene_width,
    )
    optical = tl.minimum(tl.load(density + last, partial, other=0), (1 << 21) - 1).to(tl.float32)
    alpha = tl.where(optical == (1 << 21) - 1, 1.0, 1.0 - libdevice.exp(-optical / 4096.0))
    return prefix - tl.where(partial, alpha.to(tl.float64) * tl.maximum(stop - boundary, 0).to(tl.float64), 0.0), terminal


@triton.jit(do_not_specialize=["selected_count"])
def _count_text_haar_row_tiles_kernel(
    selected_documents, selected_addresses, selected_count,
    document_row_offsets, row_coordinates, scene_values, scene_offsets,
    solid_rgb, query_sizes, levels, row_ranges, tile_prefix, values,
    SELECTED: tl.constexpr, CHANNELS: tl.constexpr, ROWS: tl.constexpr,
):
    selected = tl.program_id(0) * SELECTED + tl.arange(0, SELECTED)
    live = selected < selected_count
    channel = tl.arange(0, CHANNELS)
    document = tl.load(selected_documents + selected, live, other=0)
    basis_round = tl.load(selected_addresses + selected * 4, live, other=0)
    basis_row = tl.load(selected_addresses + selected * 4 + 1, live, other=0)
    basis_column = tl.load(selected_addresses + selected * 4 + 2, live, other=0)
    orientation = tl.load(selected_addresses + selected * 4 + 3, live, other=0)
    level = tl.load(levels + document, live, other=0)
    depth = tl.maximum(tl.where(basis_round == 0, level, level - basis_round + 1), 0)
    span = 1 << depth
    origin = basis_row * span
    height = tl.load(query_sizes + document * 2, live, other=0).to(tl.int64)
    width = tl.load(query_sizes + document * 2 + 1, live, other=0).to(tl.int64)
    scene = tl.load(scene_offsets + document, live, other=0)
    scene_height = tl.load(scene_values + scene + 7, live, other=1).to(tl.float32)
    scale = tl.load(scene_values + scene + 12, live, other=65536).to(tl.float32) / 65536.0
    offset = tl.load(scene_values + scene + 14, live, other=0).to(tl.float32) / 65536.0
    shift = tl.load(scene_values + scene + 4, live, other=0).to(tl.float32) / 65536.0
    begin = tl.load(document_row_offsets + document, live, other=0)
    limit = tl.load(document_row_offsets + document + 1, live, other=0)
    active = live[:, None] & (channel[None, :] < 3)
    first = _native_interval_lower_bound_tl(
        row_coordinates, begin[:, None], limit[:, None], active, origin[:, None],
        channel[None, :].to(tl.float32) - 1.0, shift[:, None], offset[:, None],
        scale[:, None], height[:, None], scene_height[:, None], INTERVAL_STOPS=True,
    )
    last = _native_interval_lower_bound_tl(
        row_coordinates, first, limit[:, None], active, (origin + span)[:, None],
        channel[None, :].to(tl.float32) - 1.0, shift[:, None], offset[:, None],
        scale[:, None], height[:, None], scene_height[:, None], INTERVAL_STOPS=False,
    )
    first_row = tl.min(tl.where(active, first, limit[:, None]), 1)
    last_row = tl.max(tl.where(active, last, begin[:, None]), 1)
    tl.store(row_ranges + selected * 2, first_row, live)
    tl.store(row_ranges + selected * 2 + 1, last_row, live)
    tl.store(tile_prefix + selected + 1, (tl.maximum(last_row - first_row, 0) + ROWS - 1) // ROWS, live)
    tl.store(tile_prefix + selected, 0, selected == 0)
    row_weight = haar_axis_interval_weight_sum_tl(basis_round, basis_row, (orientation & 2) != 0, 0 * height, height, height, level)
    column_weight = haar_axis_interval_weight_sum_tl(basis_round, basis_column, (orientation & 1) != 0, 0 * width, width, width, level)
    background = tl.load(solid_rgb + document[:, None] * 3 + channel[None, :], active, other=0).to(tl.float32) / 255.0
    tl.store(values + selected[:, None] * 3 + channel[None, :], background * row_weight[:, None] * column_weight[:, None], active)


@triton.jit(do_not_specialize=["selected_count"])
def _text_haar_row_tiles_kernel(
    selected_documents, selected_addresses, selected_count,
    row_ranges, tile_prefix, row_coordinates, row_cell_offsets,
    native_columns, density, moments, scene_values, scene_offsets,
    solid_rgb, query_sizes, levels, values,
    TASKS: tl.constexpr, CHANNELS: tl.constexpr, ROWS: tl.constexpr,
):
    """Execute only counted native-row tiles, with no empty coefficient cohorts."""

    task = tl.program_id(0) * TASKS + tl.arange(0, TASKS)
    task_count = tl.load(tile_prefix + selected_count)
    channel = tl.arange(0, CHANNELS)
    while tl.min(task, 0) < task_count:
        active_task = task < task_count
        selected = find_ragged_segment(tile_prefix, selected_count, task, active_task)
        document = tl.load(selected_documents + selected, active_task, other=0)
        basis_round = tl.load(selected_addresses + selected * 4, active_task, other=0)
        basis_row = tl.load(selected_addresses + selected * 4 + 1, active_task, other=0)
        basis_column = tl.load(selected_addresses + selected * 4 + 2, active_task, other=0)
        orientation = tl.load(selected_addresses + selected * 4 + 3, active_task, other=0)
        level = tl.load(levels + document, active_task, other=0)
        depth = tl.maximum(tl.where(basis_round == 0, level, level - basis_round + 1), 0)
        span = 1 << depth
        column_origin = basis_column * span
        scene = tl.load(scene_offsets + document, active_task, other=0)
        height = tl.load(query_sizes + document * 2, active_task, other=0).to(tl.int64)
        width = tl.load(query_sizes + document * 2 + 1, active_task, other=0).to(tl.int64)
        scene_height = tl.load(scene_values + scene + 7, active_task, other=1).to(tl.float32)
        scene_width = tl.load(scene_values + scene + 8, active_task, other=1).to(tl.float32)
        scale = tl.load(scene_values + scene + 12, active_task, other=65536).to(tl.float32) / 65536.0
        offset_x = tl.load(scene_values + scene + 13, active_task, other=0).to(tl.float32) / 65536.0
        offset_y = tl.load(scene_values + scene + 14, active_task, other=0).to(tl.float32) / 65536.0
        shift_x = tl.load(scene_values + scene + 3, active_task, other=0).to(tl.float32) / 65536.0
        shift_y = tl.load(scene_values + scene + 4, active_task, other=0).to(tl.float32) / 65536.0
        first = tl.load(row_ranges + selected * 2, active_task, other=0)
        limit = tl.load(row_ranges + selected * 2 + 1, active_task, other=0)
        tile = task - tl.load(tile_prefix + selected, active_task, other=0)
        rows = first[:, None] + tile[:, None] * ROWS + tl.arange(0, ROWS)[None, :]
        row_live = active_task[:, None] & (rows < limit[:, None])
        live = row_live[:, None, :] & (channel[None, :, None] < 3)
        native_row = tl.load(row_coordinates + rows, row_live, other=0).to(tl.float32)
        start, stop = _query_cell_interval_tl(
            native_row[:, None, :], channel[None, :, None].to(tl.float32) - 1.0,
            shift_y[:, None, None], offset_y[:, None, None], scale[:, None, None],
            height[:, None, None], scene_height[:, None, None],
        )
        row_weight = haar_axis_interval_weight_sum_tl(
            basis_round[:, None, None], basis_row[:, None, None], (orientation[:, None, None] & 2) != 0,
            start, stop, height[:, None, None], level[:, None, None],
        )
        cell_begin = tl.load(row_cell_offsets + rows, row_live, other=0)[:, None, :]
        cell_limit = tl.load(row_cell_offsets + rows + 1, row_live, other=0)[:, None, :]
        # The piece schedule belongs to the coefficient, not its row/channel
        # intersections. Adjacent pieces share a boundary integral in registers.
        live = live & (row_weight != 0)
        piece_depth = depth
        piece_leaves = tl.where(
            tl.sum(tl.sum(live.to(tl.int32), 2), 1) > 0,
            tl.minimum(tl.maximum(width - column_origin, 0), span), 0,
        )
        piece_origin = column_origin
        multiplier = tl.full((TASKS,), 1.0, tl.float32)
        detail = (orientation & 1) != 0
        column_weight = tl.zeros((TASKS, CHANNELS, ROWS), tl.float64)
        lower, search_begin = _text_column_integral_tl(
            piece_origin[:, None, None], cell_begin, cell_limit, cell_begin,
            live & (piece_leaves[:, None, None] > 0), channel[None, :, None],
            native_columns, density, moments, shift_x[:, None, None], offset_x[:, None, None],
            scale[:, None, None], width[:, None, None], scene_width[:, None, None],
        )
        while tl.sum((piece_leaves > 0).to(tl.int32)) > 0:
            piece_stop, weight, next_depth, next_leaves, next_origin, next_multiplier = haar_axis_weight_piece_tl(
                piece_depth, piece_leaves, piece_origin, multiplier, detail,
            )
            piece_live = live & (piece_leaves[:, None, None] > 0)
            upper, search_begin = _text_column_integral_tl(
                piece_stop[:, None, None], cell_begin, cell_limit, search_begin, piece_live, channel[None, :, None],
                native_columns, density, moments, shift_x[:, None, None], offset_x[:, None, None],
                scale[:, None, None], width[:, None, None], scene_width[:, None, None],
            )
            column_weight += tl.where(piece_live, (upper - lower) * weight[:, None, None].to(tl.float64), 0.0)
            lower = upper
            piece_depth, piece_leaves, piece_origin, multiplier = next_depth, next_leaves, next_origin, next_multiplier
            detail = tl.full((TASKS,), False, tl.int1)
        contribution = tl.sum(tl.where(live, row_weight.to(tl.float64) * column_weight, 0.0), 2)
        foreground = tl.load(scene_values + scene + 1, active_task, other=0)
        foreground_channel = ((foreground[:, None] >> (channel[None, :] * 8)) & 255).to(tl.float32) / 255.0
        live_channel = active_task[:, None] & (channel[None, :] < 3)
        background = tl.load(solid_rgb + document[:, None] * 3 + channel[None, :], live_channel, other=0).to(tl.float32) / 255.0
        contribution *= (foreground_channel - background).to(tl.float64)
        tl.atomic_add(values + selected[:, None] * 3 + channel[None, :], contribution, live_channel, sem="relaxed")
        task += tl.num_programs(0) * TASKS


def _index_text_native_cells(
    native_cells: TextNativeCellDensityRelation,
    document_count: int,
) -> TextNativeCellIndex:
    """Index the packed lexicographic cell relation by document and native row."""

    cell_capacity = native_cells.document_ids.shape[0]
    block = 256
    grid = (triton.cdiv(cell_capacity, block),)
    row_start_flags = torch.empty_like(native_cells.document_ids)
    _mark_native_cell_row_starts_kernel[grid](
        native_cells.logical_count,
        native_cells.document_ids,
        native_cells.native_rows,
        row_start_flags,
        cell_capacity,
        BLOCK=block,
        num_warps=8,
    )
    row_group_positions = torch.cumsum(row_start_flags, dim=0).sub_(1)
    document_row_counts = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=native_cells.document_ids.device,
    )
    row_coordinates = torch.empty_like(native_cells.native_rows)
    row_cell_offsets = torch.empty(
        cell_capacity + 1,
        dtype=torch.int64,
        device=native_cells.document_ids.device,
    )
    _emit_native_cell_row_index_kernel[grid](
        native_cells.logical_count,
        native_cells.document_ids,
        native_cells.native_rows,
        row_group_positions,
        document_row_counts,
        row_coordinates,
        row_cell_offsets,
        cell_capacity,
        document_count,
        BLOCK=block,
        num_warps=8,
    )
    return TextNativeCellIndex(
        exclusive_prefix_offsets(document_row_counts),
        row_coordinates,
        row_cell_offsets,
    )


def compile_text_haar_analysis_plan(
    scene: AuthoredTextScene,
    artifact: TextSceneArtifact,
    query_grid_sizes: torch.Tensor,
    levels: torch.Tensor,
    coverage_arena: TextNativeCoverageArena,
    coverage: TextNativeCoveragePlan,
) -> TextHaarAnalysisPlan:
    """Lower glyph coverage to cells without enumerating coefficients."""

    native_cells = reduce_authored_text_native_cell_densities(
        scene, artifact, coverage_arena, coverage
    )
    sizes = query_grid_sizes.to(
        device=scene.integer_values.device, dtype=torch.int64
    )
    level_values = levels.to(
        device=scene.integer_values.device, dtype=torch.int64
    )
    index = _index_text_native_cells(native_cells, sizes.shape[0])
    moments = torch.empty((native_cells.native_columns.shape[0], 3), dtype=torch.float64, device=sizes.device)
    _text_column_moments_kernel[(1024,)](
        index.document_row_offsets, index.row_cell_offsets,
        native_cells.document_ids, native_cells.native_columns, native_cells.density,
        scene.integer_values, scene.integer_offsets, sizes, moments, sizes.shape[0],
        CHANNELS=4, BLOCK=256, num_warps=8,
    )
    return TextHaarAnalysisPlan(native_cells, index, sizes, level_values, moments)


def materialize_requested_text_haar_values(
    scene: AuthoredTextScene,
    analysis: TextHaarAnalysisPlan,
    solid_rgb_uint8: torch.Tensor,
    request: HaarTaskBasisValueRequest,
    selected_values: torch.Tensor,
) -> torch.Tensor:
    """Stream selected sparse-cell moments into requested Haar rows."""

    if selected_values.shape[0] == 0:
        return selected_values
    native_cells = analysis.native_cells
    count = request.addresses.shape[0]
    row_ranges = torch.empty((count, 2), dtype=torch.int64, device=selected_values.device)
    tile_prefix = torch.empty(count + 1, dtype=torch.int64, device=selected_values.device)
    values = torch.empty((count, 3), dtype=torch.float64, device=selected_values.device)
    _count_text_haar_row_tiles_kernel[(triton.cdiv(count, 128),)](
        request.document_ids, request.addresses, count,
        analysis.native_cell_index.document_row_offsets,
        analysis.native_cell_index.row_coordinates,
        scene.integer_values, scene.integer_offsets, solid_rgb_uint8,
        analysis.query_grid_sizes, analysis.level_counts, row_ranges, tile_prefix, values,
        SELECTED=128, CHANNELS=4, ROWS=8, num_warps=8,
    )
    torch.cumsum(tile_prefix[1:], dim=0, out=tile_prefix[1:])
    _text_haar_row_tiles_kernel[(1024,)](
        request.document_ids, request.addresses, count, row_ranges, tile_prefix,
        analysis.native_cell_index.row_coordinates,
        analysis.native_cell_index.row_cell_offsets,
        native_cells.native_columns, native_cells.density, analysis.column_moments,
        scene.integer_values, scene.integer_offsets, solid_rgb_uint8,
        analysis.query_grid_sizes, analysis.level_counts, values,
        TASKS=8, CHANNELS=4, ROWS=8, num_warps=8,
    )
    selected_values.copy_(values)
    return selected_values



__all__ = [
    "compile_text_haar_analysis_plan",
    "materialize_requested_text_haar_values",
    "TextHaarAnalysisPlan",
    "TextHaarTransform",
]
