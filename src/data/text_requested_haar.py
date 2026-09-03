"""Analytic sparse Haar evaluation of immutable authored text scenes.

Sparse native glyph cells are reduced by document and authored lattice
coordinate before any query geometry is applied. Chromatic channels remain
value lanes through that reduction. Each reduced cell is
then mapped to the exact half-open interval of query-grid pixel centers that
the historical inverse sampler assigns to it. Candidate addresses and selected
values use rectangle/address incidences, so neither path enumerates those
pixels or expands the area of a coarse Haar support.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .header import (
    HaarTaskBasisValueRequest,
    requested_haar_rectangle_weights,
)
from .selected_haar_rectangle_accumulation import (
    selected_haar_rectangle_incidences,
)
from .sparse_renderers.text import AuthoredTextScene
from .text_native_coverage_triton import (
    reduce_authored_text_native_cell_densities,
    TextNativeCellDensityRelation,
)
from .text_scene_artifact import TextSceneArtifact


_TEXT_OPTICAL_DENSITY_SCALE = 4096.0


class TextNativeCellRectangles(NamedTuple):
    """Reduced native cells mapped to exact query-center preimages."""

    document_ids: torch.Tensor
    channels: torch.Tensor
    row_starts: torch.Tensor
    row_stops: torch.Tensor
    column_starts: torch.Tensor
    column_stops: torch.Tensor


class TextHaarAnalysisPlan(NamedTuple):
    """Sparse authored cells retained behind the common Haar tensor."""

    rectangles: TextNativeCellRectangles
    cell_densities: torch.Tensor
    query_grid_sizes: torch.Tensor
    level_counts: torch.Tensor


def _query_center_preimage_rectangles(
    scene: AuthoredTextScene,
    native_cells: TextNativeCellDensityRelation,
    query_grid_sizes: torch.Tensor,
) -> TextNativeCellRectangles:
    """Map native cells through the exact historical center-sampling law."""

    channels = torch.arange(
        3,
        dtype=torch.int64,
        device=native_cells.document_ids.device,
    ).repeat(native_cells.document_ids.shape[0])
    documents = torch.repeat_interleave(native_cells.document_ids, 3)
    native_rows = torch.repeat_interleave(
        native_cells.native_rows, 3
    ).to(torch.float32)
    native_columns = torch.repeat_interleave(
        native_cells.native_columns, 3
    ).to(torch.float32)
    bases = scene.integer_offsets.index_select(0, documents)
    scene_heights = scene.integer_values.index_select(
        0, bases + 7
    ).to(torch.float32)
    scene_widths = scene.integer_values.index_select(
        0, bases + 8
    ).to(torch.float32)
    scales = scene.integer_values.index_select(
        0, bases + 12
    ).to(torch.float32) * (1.0 / 65536.0)
    offsets_x = scene.integer_values.index_select(
        0, bases + 13
    ).to(torch.float32) * (1.0 / 65536.0)
    offsets_y = scene.integer_values.index_select(
        0, bases + 14
    ).to(torch.float32) * (1.0 / 65536.0)
    shifts_x = scene.integer_values.index_select(
        0, bases + 3
    ).to(torch.float32) * (1.0 / 65536.0)
    shifts_y = scene.integer_values.index_select(
        0, bases + 4
    ).to(torch.float32) * (1.0 / 65536.0)
    channel_offsets = channels.to(torch.float32) - 1.0
    scene_row_starts = torch.ceil(
        offsets_y + scales * (native_rows + channel_offsets * shifts_y)
    )
    scene_row_stops = torch.ceil(
        offsets_y + scales * (native_rows + 1.0 + channel_offsets * shifts_y)
    )
    scene_column_starts = torch.ceil(
        offsets_x + scales * (native_columns + channel_offsets * shifts_x)
    )
    scene_column_stops = torch.ceil(
        offsets_x + scales * (native_columns + 1.0 + channel_offsets * shifts_x)
    )
    sizes = query_grid_sizes.to(
        device=native_cells.document_ids.device, dtype=torch.int64
    )
    query_heights = sizes[:, 0].index_select(0, documents)
    query_widths = sizes[:, 1].index_select(0, documents)
    row_starts = torch.ceil(
        scene_row_starts * query_heights.to(torch.float32) / scene_heights
        - 0.5
    ).to(torch.int64).clamp_min(0)
    row_stops = torch.ceil(
        scene_row_stops * query_heights.to(torch.float32) / scene_heights
        - 0.5
    ).to(torch.int64).clamp_min(0)
    column_starts = torch.ceil(
        scene_column_starts * query_widths.to(torch.float32) / scene_widths
        - 0.5
    ).to(torch.int64).clamp_min(0)
    column_stops = torch.ceil(
        scene_column_stops * query_widths.to(torch.float32) / scene_widths
        - 0.5
    ).to(torch.int64).clamp_min(0)
    return TextNativeCellRectangles(
        document_ids=documents,
        channels=channels,
        row_starts=torch.minimum(row_starts, query_heights),
        row_stops=torch.minimum(row_stops, query_heights),
        column_starts=torch.minimum(column_starts, query_widths),
        column_stops=torch.minimum(column_stops, query_widths),
    )


def _document_rectangles(
    rectangles: TextNativeCellRectangles,
    positions: torch.Tensor,
) -> TextNativeCellRectangles:
    return TextNativeCellRectangles(*(
        field.index_select(0, positions) for field in rectangles
    ))


def compile_text_haar_analysis_plan(
    scene: AuthoredTextScene,
    artifact: TextSceneArtifact,
    query_grid_sizes: torch.Tensor,
    levels: torch.Tensor,
) -> TextHaarAnalysisPlan:
    """Lower glyph coverage to cells without enumerating coefficients."""

    native_cells = reduce_authored_text_native_cell_densities(scene, artifact)
    rectangles = _query_center_preimage_rectangles(
        scene, native_cells, query_grid_sizes
    )
    sizes = query_grid_sizes.to(
        device=scene.integer_values.device, dtype=torch.int64
    )
    level_values = levels.to(
        device=scene.integer_values.device, dtype=torch.int64
    )
    return TextHaarAnalysisPlan(
        rectangles,
        native_cells.channel_densities.flatten(),
        sizes,
        level_values,
    )


def materialize_requested_text_haar_values(
    scene: AuthoredTextScene,
    artifact: TextSceneArtifact,
    analysis: TextHaarAnalysisPlan,
    request: HaarTaskBasisValueRequest,
    solid_rgb_uint8: torch.Tensor,
) -> torch.Tensor:
    """Stream selected sparse-cell moments into requested Haar rows."""

    request_keys = torch.cat(
        (request.document_ids[:, None], request.addresses), dim=1
    )
    unique_keys, request_to_unique = torch.unique(
        request_keys, dim=0, sorted=True, return_inverse=True
    )
    request_sizes = analysis.query_grid_sizes.index_select(
        0, request.document_ids
    )
    request_rgb = solid_rgb_uint8.index_select(
        0, request.document_ids
    ).to(torch.float32) * (1.0 / 255.0)
    background_scales = requested_haar_rectangle_weights(
        request.addresses,
        request.addresses.new_zeros(request.addresses.shape[0]),
        request_sizes[:, 0],
        request.addresses.new_zeros(request.addresses.shape[0]),
        request_sizes[:, 1],
        raster_height=request_sizes[:, 0],
        raster_width=request_sizes[:, 1],
        levels=analysis.level_counts.index_select(0, request.document_ids),
    )

    rectangles = analysis.rectangles
    scalar_densities = analysis.cell_densities.to(torch.float32)
    cell_alpha = torch.where(
        analysis.cell_densities.eq((1 << 21) - 1),
        torch.ones_like(scalar_densities),
        1.0 - torch.exp(-scalar_densities / _TEXT_OPTICAL_DENSITY_SCALE),
    )
    foreground_bases = scene.integer_offsets.index_select(
        0, rectangles.document_ids
    )
    foreground = scene.integer_values.index_select(0, foreground_bases + 1)
    foreground_rgb = torch.stack((
        torch.bitwise_and(foreground, 255),
        torch.bitwise_and(torch.bitwise_right_shift(foreground, 8), 255),
        torch.bitwise_and(torch.bitwise_right_shift(foreground, 16), 255),
    ), dim=1).to(torch.float32) * (1.0 / 255.0)
    foreground_channels = foreground_rgb.gather(
        1, rectangles.channels[:, None]
    ).flatten()
    background_channels = (
        solid_rgb_uint8.index_select(0, rectangles.document_ids)
        .gather(1, rectangles.channels[:, None])
        .flatten()
        .to(torch.float32)
        * (1.0 / 255.0)
    )
    cell_deltas = cell_alpha * (foreground_channels - background_channels)
    unique_deltas = foreground_rgb.new_zeros((unique_keys.shape[0], 3))
    incidences = selected_haar_rectangle_incidences(
        unique_keys,
        rectangles.document_ids,
        rectangles.row_starts,
        rectangles.row_stops,
        rectangles.column_starts,
        rectangles.column_stops,
        analysis.query_grid_sizes,
        analysis.level_counts,
    )
    selected_positions, selected_cells = incidences
    selected_documents = unique_keys[:, 0].index_select(
        0, selected_positions
    )
    selected_addresses = unique_keys[:, 1:].index_select(
        0, selected_positions
    )
    selected_rectangles = _document_rectangles(rectangles, selected_cells)
    selected_sizes = analysis.query_grid_sizes.index_select(
        0, selected_documents
    )
    weights = requested_haar_rectangle_weights(
        selected_addresses,
        selected_rectangles.row_starts,
        selected_rectangles.row_stops,
        selected_rectangles.column_starts,
        selected_rectangles.column_stops,
        raster_height=selected_sizes[:, 0],
        raster_width=selected_sizes[:, 1],
        levels=analysis.level_counts.index_select(0, selected_documents),
    )
    flat_positions = (
        selected_positions * 3 + selected_rectangles.channels
    )
    unique_deltas.view(-1).index_add_(
        0,
        flat_positions,
        cell_deltas.index_select(0, selected_cells) * weights,
    )
    return background_scales[:, None] * request_rgb + unique_deltas.index_select(
        0, request_to_unique
    )


__all__ = [
    "compile_text_haar_analysis_plan",
    "materialize_requested_text_haar_values",
    "TextHaarAnalysisPlan",
    "TextNativeCellRectangles",
]
