"""Analytic sparse Haar evaluation of immutable authored text scenes.

Sparse native glyph cells are reduced by document, color channel, and authored
lattice coordinate before any query geometry is applied. Each reduced cell is
then mapped to the exact half-open interval of query-grid pixel centers that
the historical inverse sampler assigns to it. Candidate addresses and selected
values use rectangle/address incidences, so neither path enumerates those
pixels or expands the area of a coarse Haar support.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .header import (
    aligned_ragged_cartesian_product_positions,
    exclusive_prefix_offsets,
    packed_owner_ids,
    HaarTaskBasisValueRequest,
    requested_haar_rectangle_weights,
)
from .sparse_renderers.text import AuthoredTextScene
from .text_scene_artifact import TextSceneArtifact


_TEXT_OPTICAL_DENSITY_MASK = (1 << 21) - 1
_TEXT_OPTICAL_DENSITY_SCALE = 4096.0


class TextNativeCoverageRelation(NamedTuple):
    """Sparse artifact coverage occurrences in authored scene coordinates."""

    document_ids: torch.Tensor
    channels: torch.Tensor
    native_rows: torch.Tensor
    native_columns: torch.Tensor
    coverage_indices: torch.Tensor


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

    coverage: TextNativeCoverageRelation
    coverage_cell_inverse: torch.Tensor
    rectangles: TextNativeCellRectangles
    query_grid_sizes: torch.Tensor
    level_counts: torch.Tensor


def _authored_native_coverage_relation(
    scene: AuthoredTextScene,
    artifact: TextSceneArtifact,
) -> TextNativeCoverageRelation:
    """Join authored glyph records to immutable sparse coverage slabs."""

    document_count = scene.integer_offsets.shape[0] - 1
    device = scene.integer_values.device
    bases = scene.integer_offsets[:document_count].to(torch.int64)
    glyph_counts = scene.integer_values.index_select(0, bases + 2)
    glyph_offsets = torch.cat(
        (glyph_counts.new_zeros(1), glyph_counts.cumsum(0))
    )
    glyph_documents = torch.repeat_interleave(
        torch.arange(document_count, dtype=torch.int64, device=device),
        glyph_counts,
    )
    glyph_ordinals = torch.arange(
        int(glyph_offsets[-1]), dtype=torch.int64, device=device
    )
    local_glyphs = glyph_ordinals - glyph_offsets.index_select(
        0, glyph_documents
    )
    records = bases.index_select(0, glyph_documents) + 15 + local_glyphs * 3
    phase_glyphs = scene.integer_values.index_select(0, records)
    glyph_lefts = scene.integer_values.index_select(0, records + 1)
    glyph_tops = scene.integer_values.index_select(0, records + 2)
    coverage_starts = artifact.glyph_phase_coverage_offsets.index_select(
        0, phase_glyphs
    )
    coverage_stops = artifact.glyph_phase_coverage_offsets.index_select(
        0, phase_glyphs + 1
    )
    coverage_counts = coverage_stops - coverage_starts
    coverage_glyphs = torch.repeat_interleave(glyph_ordinals, coverage_counts)
    coverage_offsets = torch.cat(
        (coverage_counts.new_zeros(1), coverage_counts.cumsum(0))
    )
    local_coverage = torch.arange(
        int(coverage_offsets[-1]), dtype=torch.int64, device=device
    ) - coverage_offsets.index_select(0, coverage_glyphs)
    coverage_indices = coverage_starts.index_select(
        0, coverage_glyphs
    ) + local_coverage
    channels = torch.arange(3, dtype=torch.int64, device=device)
    occurrences = torch.repeat_interleave(coverage_indices, 3)
    occurrence_glyphs = torch.repeat_interleave(coverage_glyphs, 3)
    occurrence_channels = channels.repeat(coverage_indices.shape[0])
    return TextNativeCoverageRelation(
        document_ids=glyph_documents.index_select(0, occurrence_glyphs),
        channels=occurrence_channels,
        native_rows=(
            glyph_tops.index_select(0, occurrence_glyphs)
            + artifact.coverage_y.index_select(0, occurrences).to(torch.int64)
        ),
        native_columns=(
            glyph_lefts.index_select(0, occurrence_glyphs)
            + artifact.coverage_x.index_select(0, occurrences).to(torch.int64)
        ),
        coverage_indices=occurrences,
    )


def _native_cells(
    coverage: TextNativeCoverageRelation,
) -> tuple[torch.Tensor, torch.Tensor]:
    keys = torch.stack((
        coverage.document_ids,
        coverage.channels,
        coverage.native_rows,
        coverage.native_columns,
    ), dim=1)
    return torch.unique(keys, dim=0, sorted=True, return_inverse=True)


def _query_center_preimage_rectangles(
    scene: AuthoredTextScene,
    native_keys: torch.Tensor,
    query_grid_sizes: torch.Tensor,
) -> TextNativeCellRectangles:
    """Map native cells through the exact historical center-sampling law."""

    documents = native_keys[:, 0]
    channels = native_keys[:, 1]
    native_rows = native_keys[:, 2].to(torch.float32)
    native_columns = native_keys[:, 3].to(torch.float32)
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
        device=native_keys.device, dtype=torch.int64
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


def _event_axis_cells(
    starts: torch.Tensor,
    stops: torch.Tensor,
    spans: torch.Tensor,
    axis_extents: torch.Tensor,
    detail: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enumerate approximation cells or only nonzero detail boundaries."""

    row_ids = torch.arange(
        starts.shape[0],
        dtype=torch.int64,
        device=starts.device,
    )
    nonempty = stops.gt(starts)
    first = torch.div(starts, spans, rounding_mode="floor")
    last = torch.div((stops - 1).clamp_min(0), spans, rounding_mode="floor")
    cell_stops = torch.div(stops + spans - 1, spans, rounding_mode="floor")
    approximation_counts = torch.where(
        ~detail & nonempty,
        cell_stops - first,
        torch.zeros_like(first),
    )
    approximation_owners = torch.repeat_interleave(
        row_ids,
        approximation_counts,
    )
    approximation_offsets = exclusive_prefix_offsets(approximation_counts)
    approximation_local = torch.arange(
        approximation_offsets[-1],
        dtype=torch.int64,
        device=starts.device,
    ) - approximation_offsets.index_select(0, approximation_owners)
    approximation_cells = first.index_select(
        0, approximation_owners
    ) + approximation_local
    first_cut = starts.gt(first * spans)
    last_full_stop = (last + 1) * spans
    last_actual_stop = torch.minimum(
        last_full_stop,
        axis_extents,
    )
    last_cut = stops.lt(last_actual_stop) | last_actual_stop.lt(last_full_stop)
    keys = torch.cat((
        torch.stack((approximation_owners, approximation_cells), dim=1),
        torch.stack((
            row_ids[detail & first_cut & nonempty],
            first[detail & first_cut & nonempty],
        ), dim=1),
        torch.stack((
            row_ids[detail & last_cut & nonempty],
            last[detail & last_cut & nonempty],
        ), dim=1),
    ))
    unique = torch.unique(keys, dim=0, sorted=True)
    return unique[:, 0], unique[:, 1]


def _address_matches(
    candidate_addresses: torch.Tensor,
    selected_addresses: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    combined = torch.cat((selected_addresses, candidate_addresses))
    unique, inverse = torch.unique(
        combined, dim=0, sorted=True, return_inverse=True
    )
    selected_ids = inverse[: selected_addresses.shape[0]]
    candidate_ids = inverse[selected_addresses.shape[0] :]
    selected_lookup = selected_ids.new_full((unique.shape[0],), -1)
    selected_lookup.index_copy_(
        0,
        selected_ids,
        torch.arange(
            selected_addresses.shape[0],
            dtype=torch.int64,
            device=selected_addresses.device,
        ),
    )
    selected_positions = selected_lookup.index_select(0, candidate_ids)
    return selected_positions.ge(0), selected_positions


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

    coverage = _authored_native_coverage_relation(scene, artifact)
    native_keys, coverage_cell_inverse = _native_cells(coverage)
    rectangles = _query_center_preimage_rectangles(
        scene, native_keys, query_grid_sizes
    )
    sizes = query_grid_sizes.to(
        device=scene.integer_values.device, dtype=torch.int64
    )
    level_values = levels.to(
        device=scene.integer_values.device, dtype=torch.int64
    )
    return TextHaarAnalysisPlan(
        coverage,
        coverage_cell_inverse,
        rectangles,
        sizes,
        level_values,
    )


def _rectangle_haar_address_incidences(
    rectangles: TextNativeCellRectangles,
    source_cell_positions: torch.Tensor,
    query_grid_sizes: torch.Tensor,
    level_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Enumerate one bounded rectangle shard's possible Haar incidences."""

    sizes = query_grid_sizes
    document_count = sizes.shape[0]
    documents = torch.arange(
        document_count, dtype=torch.int64, device=sizes.device
    )

    rectangle_offsets = exclusive_prefix_offsets(torch.bincount(
        rectangles.document_ids,
        minlength=document_count,
    ))

    event_counts = 1 + 3 * level_counts
    event_offsets = exclusive_prefix_offsets(event_counts)
    event_documents = packed_owner_ids(event_offsets)
    event_ordinals = torch.arange(
        event_offsets[-1],
        dtype=torch.int64,
        device=sizes.device,
    ) - event_offsets.index_select(0, event_documents)
    roots = event_ordinals.eq(0)
    basis_rounds = torch.where(
        roots,
        torch.zeros_like(event_ordinals),
        torch.div(event_ordinals - 1, 3, rounding_mode="floor") + 1,
    )
    orientations = torch.where(
        roots,
        torch.zeros_like(event_ordinals),
        (event_ordinals - 1).remainder(3) + 1,
    )
    event_levels = level_counts.index_select(0, event_documents)
    depths = torch.where(
        roots,
        event_levels,
        event_levels - basis_rounds + 1,
    )
    spans = torch.bitwise_left_shift(torch.ones_like(depths), depths)

    event_positions, rectangle_positions = (
        aligned_ragged_cartesian_product_positions(
            event_offsets,
            rectangle_offsets,
        )
    )
    pair_documents = event_documents.index_select(0, event_positions)
    pair_orientations = orientations.index_select(0, event_positions)
    pair_spans = spans.index_select(0, event_positions)
    pair_sizes = sizes.index_select(0, pair_documents)
    row_owners, row_cells = _event_axis_cells(
        rectangles.row_starts.index_select(0, rectangle_positions),
        rectangles.row_stops.index_select(0, rectangle_positions),
        pair_spans,
        pair_sizes[:, 0],
        torch.bitwise_and(pair_orientations, 2).ne(0),
    )
    column_owners, column_cells = _event_axis_cells(
        rectangles.column_starts.index_select(0, rectangle_positions),
        rectangles.column_stops.index_select(0, rectangle_positions),
        pair_spans,
        pair_sizes[:, 1],
        torch.bitwise_and(pair_orientations, 1).ne(0),
    )
    row_offsets = exclusive_prefix_offsets(torch.bincount(
        row_owners,
        minlength=event_positions.shape[0],
    ))
    column_offsets = exclusive_prefix_offsets(torch.bincount(
        column_owners,
        minlength=event_positions.shape[0],
    ))
    row_positions, column_positions = (
        aligned_ragged_cartesian_product_positions(
            row_offsets,
            column_offsets,
        )
    )
    pair_owners = row_owners.index_select(0, row_positions)
    rows = row_cells.index_select(0, row_positions)
    columns = column_cells.index_select(0, column_positions)
    live_events = event_positions.index_select(0, pair_owners)
    live_documents = event_documents.index_select(0, live_events)
    live_orientations = orientations.index_select(0, live_events)
    live_spans = spans.index_select(0, live_events)
    live_sizes = sizes.index_select(0, live_documents)
    preceding_strides = torch.bitwise_right_shift(live_spans, 1).clamp_min(1)
    preceding_shapes = torch.div(
        live_sizes + preceding_strides[:, None] - 1,
        preceding_strides[:, None],
        rounding_mode="floor",
    )
    low_shapes = torch.div(preceding_shapes + 1, 2, rounding_mode="floor")
    high_shapes = torch.div(preceding_shapes, 2, rounding_mode="floor")
    root_shapes = torch.div(
        live_sizes + live_spans[:, None] - 1,
        live_spans[:, None],
        rounding_mode="floor",
    )
    detail_shapes = torch.stack((
        torch.where(
            torch.bitwise_and(live_orientations, 2).ne(0),
            high_shapes[:, 0],
            low_shapes[:, 0],
        ),
        torch.where(
            torch.bitwise_and(live_orientations, 1).ne(0),
            high_shapes[:, 1],
            low_shapes[:, 1],
        ),
    ), dim=1)
    plane_shapes = torch.where(
        live_orientations.eq(0)[:, None],
        root_shapes,
        detail_shapes,
    )
    valid = rows.lt(plane_shapes[:, 0]) & columns.lt(plane_shapes[:, 1])
    pair_owners = pair_owners[valid]
    rows = rows[valid]
    columns = columns[valid]
    live_events = live_events[valid]
    live_documents = live_documents[valid]
    candidate_addresses = torch.stack((
        basis_rounds.index_select(0, live_events),
        rows,
        columns,
        orientations.index_select(0, live_events),
    ), dim=1)
    return (
        live_documents,
        candidate_addresses,
        source_cell_positions.index_select(
            0, rectangle_positions.index_select(0, pair_owners)
        ),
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

    contrast = artifact.chromatic_contrast.to(torch.float32)
    source_alpha = artifact.coverage_alpha.index_select(
        0, analysis.coverage.coverage_indices
    ).to(torch.float32) * contrast
    alpha = torch.minimum(
        source_alpha.new_full((), 255.0), torch.floor(source_alpha + 0.5)
    )
    transmittance = torch.clamp_min(
        1.0 - alpha * (1.0 / 255.0),
        1.0 / 255.0,
    )
    densities = torch.where(
        alpha.eq(255.0),
        alpha.new_full(alpha.shape, _TEXT_OPTICAL_DENSITY_MASK),
        torch.floor(
            -torch.log(transmittance) * _TEXT_OPTICAL_DENSITY_SCALE + 0.5
        ),
    ).to(torch.int64)
    rectangles = analysis.rectangles
    cell_densities = rectangles.channels.new_zeros(
        rectangles.channels.shape[0]
    ).index_add(0, analysis.coverage_cell_inverse, densities)
    cell_densities.clamp_max_(_TEXT_OPTICAL_DENSITY_MASK)
    scalar_densities = cell_densities.to(torch.float32)
    cell_alpha = torch.where(
        cell_densities.eq(_TEXT_OPTICAL_DENSITY_MASK),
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
    rectangle_count = rectangles.document_ids.shape[0]
    for begin in range(0, rectangle_count, 4096):
        cell_positions = torch.arange(
            begin,
            min(begin + 4096, rectangle_count),
            dtype=torch.int64,
            device=rectangles.document_ids.device,
        )
        shard = _document_rectangles(rectangles, cell_positions)
        candidate_documents, candidate_addresses, candidate_cells = (
            _rectangle_haar_address_incidences(
                shard,
                cell_positions,
                analysis.query_grid_sizes,
                analysis.level_counts,
            )
        )
        present, selected_positions = _address_matches(
            torch.cat(
                (candidate_documents[:, None], candidate_addresses), dim=1
            ),
            unique_keys,
        )
        selected_documents = candidate_documents[present]
        selected_addresses = candidate_addresses[present]
        selected_cells = candidate_cells[present]
        selected_rectangles = _document_rectangles(
            rectangles, selected_cells
        )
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
            levels=analysis.level_counts.index_select(
                0, selected_documents
            ),
        )
        flat_positions = (
            selected_positions[present] * 3
            + selected_rectangles.channels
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
    "TextNativeCoverageRelation",
]
