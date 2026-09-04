"""Analytic sparse Haar evaluation of immutable authored text scenes.

Sparse native glyph cells are reduced by document and authored lattice
coordinate before any query geometry is applied. Optical density is scalar;
the three value lanes retain their exact chromatically shifted query preimages.
Each requested row reduces the union of those native-cell intervals through
the separable Haar interval functional. The selected row is the join key and
output position; no coefficient candidate, membership search, incidence
relation, address-key relation, or expanded rectangle is materialized.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .haar import INVERSE_SQRT2, haar_axis_interval_weight_sum_tl
from .haar_task_basis import HaarTaskBasisValueRequest
from .source_sampling import exclusive_prefix_offsets
from .sparse_renderers.text import AuthoredTextScene
from .text_native_coverage_triton import (
    reduce_authored_text_native_cell_densities,
    TextNativeCellDensityRelation,
    TextNativeCoverageArena,
)
from .text_scene_artifact import TextSceneArtifact


_TEXT_OPTICAL_DENSITY_SCALE = 4096.0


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
    maximum_level_count: int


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
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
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


@triton.jit
def _next_union_position_tl(position, begins, limits, active, sentinel):
    """Advance to the next member of a small interval union."""

    remaining = active & (limits > position)
    return tl.min(
        tl.where(remaining, tl.maximum(begins, position), sentinel),
        axis=0,
    )


@triton.jit(
    do_not_specialize=["selected_count"],
    do_not_specialize_on_alignment=["selected_count"],
)
def _text_haar_rows_kernel(
    selected_documents,
    selected_addresses,
    selected_count,
    document_row_offsets,
    row_coordinates,
    row_cell_offsets,
    native_cell_columns,
    native_cell_density,
    scene_integer_values,
    scene_integer_offsets,
    solid_rgb_uint8,
    query_grid_sizes,
    level_counts,
    output_values,
    OPTICAL_DENSITY_MASK: tl.constexpr,
    OPTICAL_DENSITY_SCALE: tl.constexpr,
    INVERSE_SQRT2_TL: tl.constexpr,
    MAXIMUM_LEVEL_COUNT: tl.constexpr,
    CHANNEL_BLOCK: tl.constexpr,
    CELL_BLOCK: tl.constexpr,
):
    selected_position = tl.program_id(0).to(tl.int64)
    channel = tl.arange(0, CHANNEL_BLOCK).to(tl.int64)
    live_selected = selected_position < selected_count
    live_channel = live_selected & (channel < 3)
    document = tl.load(
        selected_documents + selected_position,
        mask=live_selected,
        other=0,
    ).to(tl.int64)
    address_base = selected_position * 4
    basis_round = tl.load(
        selected_addresses + address_base,
        mask=live_selected,
        other=0,
    ).to(tl.int64)
    basis_row = tl.load(
        selected_addresses + address_base + 1,
        mask=live_selected,
        other=0,
    ).to(tl.int64)
    basis_column = tl.load(
        selected_addresses + address_base + 2,
        mask=live_selected,
        other=0,
    ).to(tl.int64)
    orientation = tl.load(
        selected_addresses + address_base + 3,
        mask=live_selected,
        other=0,
    ).to(tl.int64)
    level_count = tl.load(
        level_counts + document,
        mask=live_selected,
        other=0,
    ).to(tl.int64)
    root = basis_round == 0
    depth = tl.where(root, level_count, level_count - basis_round + 1)
    span = 1 << tl.maximum(depth, 0)
    row_detail = (orientation & 2) != 0
    column_detail = (orientation & 1) != 0
    support_row_start = basis_row * span
    support_row_stop = support_row_start + span
    support_column_start = basis_column * span
    support_column_stop = support_column_start + span
    scene_base = tl.load(
        scene_integer_offsets + document,
        mask=live_selected,
        other=0,
    ).to(tl.int64)
    scene_height = tl.load(
        scene_integer_values + scene_base + 7,
        mask=live_selected,
        other=1,
    ).to(tl.float32)
    scene_width = tl.load(
        scene_integer_values + scene_base + 8,
        mask=live_selected,
        other=1,
    ).to(tl.float32)
    scale = tl.load(
        scene_integer_values + scene_base + 12,
        mask=live_selected,
        other=65536,
    ).to(tl.float32) * (1.0 / 65536.0)
    offset_x = tl.load(
        scene_integer_values + scene_base + 13,
        mask=live_selected,
        other=0,
    ).to(tl.float32) * (1.0 / 65536.0)
    offset_y = tl.load(
        scene_integer_values + scene_base + 14,
        mask=live_selected,
        other=0,
    ).to(tl.float32) * (1.0 / 65536.0)
    shift_x = tl.load(
        scene_integer_values + scene_base + 3,
        mask=live_selected,
        other=0,
    ).to(tl.float32) * (1.0 / 65536.0)
    shift_y = tl.load(
        scene_integer_values + scene_base + 4,
        mask=live_selected,
        other=0,
    ).to(tl.float32) * (1.0 / 65536.0)
    height = tl.load(
        query_grid_sizes + document * 2,
        mask=live_selected,
        other=1,
    ).to(tl.int64)
    width = tl.load(
        query_grid_sizes + document * 2 + 1,
        mask=live_selected,
        other=1,
    ).to(tl.int64)
    foreground = tl.load(
        scene_integer_values + scene_base + 1,
        mask=live_selected,
        other=0,
    ).to(tl.int64)
    foreground_channel = ((foreground >> (channel * 8)) & 255).to(
        tl.float32
    ) * (1.0 / 255.0)
    background_channel = tl.load(
        solid_rgb_uint8 + document * 3 + channel,
        mask=live_channel,
        other=0,
    ).to(tl.float32) * (1.0 / 255.0)
    channel_offset = channel.to(tl.float32) - 1.0
    document_row_begin = tl.load(
        document_row_offsets + document,
        mask=live_selected,
        other=0,
    ).to(tl.int64)
    document_row_limit = tl.load(
        document_row_offsets + document + 1,
        mask=live_selected,
        other=0,
    ).to(tl.int64)
    row_begins = _native_interval_lower_bound_tl(
        row_coordinates,
        document_row_begin,
        document_row_limit,
        live_channel,
        support_row_start,
        channel_offset,
        shift_y,
        offset_y,
        scale,
        height,
        scene_height,
        INTERVAL_STOPS=True,
    )
    row_limits = _native_interval_lower_bound_tl(
        row_coordinates,
        row_begins,
        document_row_limit,
        live_channel,
        support_row_stop,
        channel_offset,
        shift_y,
        offset_y,
        scale,
        height,
        scene_height,
        INTERVAL_STOPS=False,
    )
    live_row_range = live_channel & (row_begins < row_limits)
    row_group = tl.min(
        tl.where(live_row_range, row_begins, document_row_limit),
        axis=0,
    )
    accumulated = tl.zeros((CHANNEL_BLOCK,), tl.float32)
    while row_group < document_row_limit:
        live_row = (
            live_row_range
            & (row_group >= row_begins)
            & (row_group < row_limits)
        )
        native_row = tl.load(row_coordinates + row_group).to(tl.float32)
        row_start, row_stop = _query_cell_interval_tl(
            native_row,
            channel_offset,
            shift_y,
            offset_y,
            scale,
            height,
            scene_height,
        )
        row_weight = haar_axis_interval_weight_sum_tl(
            basis_round,
            basis_row,
            row_detail,
            row_start,
            row_stop,
            height,
            level_count,
            INVERSE_SQRT2_TL,
            MAXIMUM_LEVEL_COUNT,
        )
        row_cell_begin = tl.load(row_cell_offsets + row_group).to(tl.int64)
        row_cell_limit = tl.load(row_cell_offsets + row_group + 1).to(tl.int64)
        cell_begins = _native_interval_lower_bound_tl(
            native_cell_columns,
            row_cell_begin,
            row_cell_limit,
            live_row,
            support_column_start,
            channel_offset,
            shift_x,
            offset_x,
            scale,
            width,
            scene_width,
            INTERVAL_STOPS=True,
        )
        cell_limits = _native_interval_lower_bound_tl(
            native_cell_columns,
            cell_begins,
            row_cell_limit,
            live_row,
            support_column_stop,
            channel_offset,
            shift_x,
            offset_x,
            scale,
            width,
            scene_width,
            INTERVAL_STOPS=False,
        )
        live_cell_range = live_row & (cell_begins < cell_limits)
        cell_begin = tl.min(
            tl.where(live_cell_range, cell_begins, row_cell_limit),
            axis=0,
        )
        while cell_begin < row_cell_limit:
            cell = cell_begin + tl.arange(0, CELL_BLOCK)
            lane_cell = (
                live_cell_range[:, None]
                & (cell[None, :] >= cell_begins[:, None])
                & (cell[None, :] < cell_limits[:, None])
            )
            live_cell = (cell < row_cell_limit) & (
                tl.sum(lane_cell.to(tl.int32), axis=0) > 0
            )
            native_column = tl.load(
                native_cell_columns + cell,
                mask=live_cell,
                other=0,
            ).to(tl.float32)
            column_start, column_stop = _query_cell_interval_tl(
                native_column[None, :],
                channel_offset[:, None],
                shift_x,
                offset_x,
                scale,
                width,
                scene_width,
            )
            density = tl.load(
                native_cell_density + cell,
                mask=live_cell,
                other=0,
            ).to(tl.float32)
            density = tl.minimum(density, OPTICAL_DENSITY_MASK)
            alpha = tl.where(
                density == OPTICAL_DENSITY_MASK,
                1.0,
                1.0 - libdevice.exp(-density / OPTICAL_DENSITY_SCALE),
            )
            delta = alpha[None, :] * (
                foreground_channel[:, None] - background_channel[:, None]
            )
            column_weight = haar_axis_interval_weight_sum_tl(
                basis_round,
                basis_column,
                column_detail,
                column_start,
                column_stop,
                width,
                level_count,
                INVERSE_SQRT2_TL,
                MAXIMUM_LEVEL_COUNT,
            )
            accumulated += tl.sum(
                tl.where(
                    lane_cell & live_cell[None, :],
                    delta * row_weight[:, None] * column_weight,
                    0.0,
                ),
                axis=1,
            )
            cell_begin = _next_union_position_tl(
                cell_begin + CELL_BLOCK,
                cell_begins,
                cell_limits,
                live_cell_range,
                row_cell_limit,
            )
        row_group = _next_union_position_tl(
            row_group + 1,
            row_begins,
            row_limits,
            live_row_range,
            document_row_limit,
        )
    background_row_weight = haar_axis_interval_weight_sum_tl(
        basis_round,
        basis_row,
        row_detail,
        0,
        height,
        height,
        level_count,
        INVERSE_SQRT2_TL,
        MAXIMUM_LEVEL_COUNT,
    )
    background_column_weight = haar_axis_interval_weight_sum_tl(
        basis_round,
        basis_column,
        column_detail,
        0,
        width,
        width,
        level_count,
        INVERSE_SQRT2_TL,
        MAXIMUM_LEVEL_COUNT,
    )
    tl.store(
        output_values + selected_position * 3 + channel,
        background_channel
        * background_row_weight
        * background_column_weight
        + accumulated,
        mask=live_channel,
    )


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
    *,
    maximum_level_count: int,
) -> TextHaarAnalysisPlan:
    """Lower glyph coverage to cells without enumerating coefficients."""

    native_cells = reduce_authored_text_native_cell_densities(
        scene, artifact, coverage_arena
    )
    sizes = query_grid_sizes.to(
        device=scene.integer_values.device, dtype=torch.int64
    )
    level_values = levels.to(
        device=scene.integer_values.device, dtype=torch.int64
    )
    return TextHaarAnalysisPlan(
        native_cells,
        _index_text_native_cells(native_cells, sizes.shape[0]),
        sizes,
        level_values,
        maximum_level_count,
    )


def materialize_requested_text_haar_values(
    scene: AuthoredTextScene,
    analysis: TextHaarAnalysisPlan,
    solid_rgb_uint8: torch.Tensor,
    request: HaarTaskBasisValueRequest,
) -> torch.Tensor:
    """Stream selected sparse-cell moments into requested Haar rows."""

    selected_values = torch.empty(
        (request.addresses.shape[0], 3),
        dtype=torch.float32,
        device=solid_rgb_uint8.device,
    )
    native_cells = analysis.native_cells
    cell_block = 256
    _text_haar_rows_kernel[(max(request.addresses.shape[0], 1),)](
        request.document_ids,
        request.addresses,
        request.addresses.shape[0],
        analysis.native_cell_index.document_row_offsets,
        analysis.native_cell_index.row_coordinates,
        analysis.native_cell_index.row_cell_offsets,
        native_cells.native_columns,
        native_cells.density,
        scene.integer_values,
        scene.integer_offsets,
        solid_rgb_uint8,
        analysis.query_grid_sizes,
        analysis.level_counts,
        selected_values,
        OPTICAL_DENSITY_MASK=(1 << 21) - 1,
        OPTICAL_DENSITY_SCALE=_TEXT_OPTICAL_DENSITY_SCALE,
        INVERSE_SQRT2_TL=INVERSE_SQRT2,
        MAXIMUM_LEVEL_COUNT=analysis.maximum_level_count,
        CHANNEL_BLOCK=4,
        CELL_BLOCK=cell_block,
        num_warps=8,
    )
    return selected_values


__all__ = [
    "compile_text_haar_analysis_plan",
    "materialize_requested_text_haar_values",
    "TextHaarAnalysisPlan",
    "TextHaarTransform",
]
