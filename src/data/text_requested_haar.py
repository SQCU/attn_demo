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
    complete_haar_document_support,
    exclusive_prefix_offsets,
    packed_owner_ids,
    PackedHaarDocumentSupport,
    HaarTaskBasisValueRequest,
    requested_haar_point_weights,
    requested_haar_raster_support,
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


class TextHaarAddressPlan(NamedTuple):
    """Value-free text support retained across shared PDF/budget selection."""

    coverage: TextNativeCoverageRelation
    coverage_cell_inverse: torch.Tensor
    rectangles: TextNativeCellRectangles
    support: PackedHaarDocumentSupport
    incidence_cell_positions: torch.Tensor
    incidence_address_positions: torch.Tensor


class TextSelectedCellPlan(NamedTuple):
    """Value-free sparse native-cell plan for all selected request rows."""

    request_addresses: torch.Tensor
    request_document_ids: torch.Tensor
    unique_address_keys: torch.Tensor
    request_to_unique: torch.Tensor
    coverage_indices: torch.Tensor
    coverage_to_live_cell: torch.Tensor
    live_cell_document_ids: torch.Tensor
    live_cell_channels: torch.Tensor
    row_starts: torch.Tensor
    row_stops: torch.Tensor
    column_starts: torch.Tensor
    column_stops: torch.Tensor
    incidence_live_cell_positions: torch.Tensor
    incidence_unique_address_positions: torch.Tensor
    query_grid_sizes: torch.Tensor
    level_counts: torch.Tensor


class TextBackgroundHaarEvaluation(NamedTuple):
    """Named background moments aligned to one packed selected-cell plan."""

    requested_values: torch.Tensor
    incidence_values: torch.Tensor


class TextBackgroundHaarSamplePlan(NamedTuple):
    """Sparse raster reads needed by nonconstant selected backgrounds."""

    document_ids: torch.Tensor
    flat_positions: torch.Tensor
    request_positions: torch.Tensor
    request_sample_positions: torch.Tensor
    request_unique_row_positions: torch.Tensor
    request_weights: torch.Tensor
    request_to_unique_positions: torch.Tensor
    request_unique_row_count: int
    incidence_positions: torch.Tensor
    incidence_sample_positions: torch.Tensor
    incidence_owner_positions: torch.Tensor
    incidence_weights: torch.Tensor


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


def compile_text_candidate_haar_addresses(
    scene: AuthoredTextScene,
    artifact: TextSceneArtifact,
    query_grid_sizes: torch.Tensor,
    levels: torch.Tensor,
    complete_background_documents: torch.Tensor,
) -> TextHaarAddressPlan:
    """Compile glyph support plus exact support of selected backgrounds."""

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
    document_count = sizes.shape[0]
    documents = torch.arange(
        document_count,
        dtype=torch.int64,
        device=sizes.device,
    )

    native_cell_positions = torch.arange(
        rectangles.document_ids.shape[0],
        dtype=torch.int64,
        device=sizes.device,
    )
    combined_document_ids = torch.cat((
        rectangles.document_ids,
        documents,
    ))
    combined_cell_positions = torch.cat((
        native_cell_positions,
        native_cell_positions.new_full((document_count,), -1),
    ))
    combined_channels = torch.cat((
        rectangles.channels,
        documents.new_zeros(document_count),
    ))
    combined_row_starts = torch.cat((
        rectangles.row_starts,
        documents.new_zeros(document_count),
    ))
    combined_row_stops = torch.cat((
        rectangles.row_stops,
        sizes[:, 0],
    ))
    combined_column_starts = torch.cat((
        rectangles.column_starts,
        documents.new_zeros(document_count),
    ))
    combined_column_stops = torch.cat((
        rectangles.column_stops,
        sizes[:, 1],
    ))
    rectangle_order = torch.argsort(combined_document_ids, stable=True)
    combined = TextNativeCellRectangles(
        combined_document_ids.index_select(0, rectangle_order),
        combined_channels.index_select(0, rectangle_order),
        combined_row_starts.index_select(0, rectangle_order),
        combined_row_stops.index_select(0, rectangle_order),
        combined_column_starts.index_select(0, rectangle_order),
        combined_column_stops.index_select(0, rectangle_order),
    )
    combined_cell_positions = combined_cell_positions.index_select(
        0, rectangle_order
    )
    rectangle_offsets = exclusive_prefix_offsets(torch.bincount(
        combined.document_ids,
        minlength=document_count,
    ))

    event_counts = 1 + 3 * level_values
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
    event_levels = level_values.index_select(0, event_documents)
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
        combined.row_starts.index_select(0, rectangle_positions),
        combined.row_stops.index_select(0, rectangle_positions),
        pair_spans,
        pair_sizes[:, 0],
        torch.bitwise_and(pair_orientations, 2).ne(0),
    )
    column_owners, column_cells = _event_axis_cells(
        combined.column_starts.index_select(0, rectangle_positions),
        combined.column_stops.index_select(0, rectangle_positions),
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
    live_rectangles = rectangle_positions.index_select(0, pair_owners)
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
    live_rectangles = live_rectangles[valid]
    live_documents = live_documents[valid]
    candidate_addresses = torch.stack((
        basis_rounds.index_select(0, live_events),
        rows,
        columns,
        orientations.index_select(0, live_events),
    ), dim=1)
    live_sizes = sizes.index_select(0, live_documents)
    moments = requested_haar_rectangle_weights(
        candidate_addresses,
        combined.row_starts.index_select(0, live_rectangles),
        combined.row_stops.index_select(0, live_rectangles),
        combined.column_starts.index_select(0, live_rectangles),
        combined.column_stops.index_select(0, live_rectangles),
        raster_height=live_sizes[:, 0],
        raster_width=live_sizes[:, 1],
        levels=level_values.index_select(0, live_documents),
    )
    nonzero = moments.ne(0.0)
    live_rectangles = live_rectangles[nonzero]
    cell_positions = combined_cell_positions.index_select(
        0, live_rectangles
    )
    sparse_address_keys, incidence_address_positions = torch.unique(
        torch.cat((
            live_documents[nonzero, None],
            candidate_addresses[nonzero],
        ), dim=1),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    native = cell_positions.ge(0)
    background_document_positions = torch.nonzero(
        complete_background_documents
    ).flatten()
    if background_document_positions.shape[0] == 0:
        background_address_keys = sparse_address_keys.new_empty(
            (0, sparse_address_keys.shape[1])
        )
    else:
        complete = complete_haar_document_support(
            sizes.index_select(0, background_document_positions),
            level_values.index_select(0, background_document_positions),
            sizes.device,
        )
        complete_documents = background_document_positions.index_select(
            0, packed_owner_ids(complete.address_offsets)
        )
        background_address_keys = torch.cat((
            complete_documents[:, None],
            complete.addresses,
        ), dim=1)
    address_keys, sparse_to_combined = torch.unique(
        torch.cat((sparse_address_keys, background_address_keys)),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    incidence_address_positions = sparse_to_combined[
        : sparse_address_keys.shape[0]
    ].index_select(0, incidence_address_positions[native])
    address_documents = address_keys[:, 0]
    return TextHaarAddressPlan(
        coverage=coverage,
        coverage_cell_inverse=coverage_cell_inverse,
        rectangles=rectangles,
        support=PackedHaarDocumentSupport(
            source_shapes=sizes,
            level_counts=level_values,
            addresses=address_keys[:, 1:],
            address_offsets=exclusive_prefix_offsets(
                torch.bincount(
                    address_documents,
                    minlength=document_count,
                )
            ),
        ),
        incidence_cell_positions=cell_positions[native],
        incidence_address_positions=incidence_address_positions,
    )


def compile_text_selected_cell_plan(
    address_plan: TextHaarAddressPlan,
    request: HaarTaskBasisValueRequest,
) -> TextSelectedCellPlan:
    """Join selected addresses to native cells without reading coverage alpha."""

    request_keys = torch.cat((
        request.document_ids[:, None],
        request.addresses,
    ), dim=1)
    unique_keys, request_to_unique = torch.unique(
        request_keys,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    candidate_documents = packed_owner_ids(
        address_plan.support.address_offsets
    )
    candidate_keys = torch.cat((
        candidate_documents[:, None],
        address_plan.support.addresses,
    ), dim=1)
    candidate_present, candidate_to_unique = _address_matches(
        candidate_keys,
        unique_keys,
    )
    incidence_present = candidate_present.index_select(
        0, address_plan.incidence_address_positions
    )
    incidence_cells = address_plan.incidence_cell_positions[
        incidence_present
    ]
    incidence_unique_addresses = candidate_to_unique.index_select(
        0,
        address_plan.incidence_address_positions[incidence_present],
    )
    live_cells = torch.unique(incidence_cells, sorted=True)
    global_to_live = incidence_cells.new_full(
        (address_plan.rectangles.document_ids.shape[0],), -1
    )
    global_to_live.index_copy_(
        0,
        live_cells,
        torch.arange(
            live_cells.shape[0],
            dtype=torch.int64,
            device=live_cells.device,
        ),
    )
    coverage_to_live = global_to_live.index_select(
        0, address_plan.coverage_cell_inverse
    )
    coverage_positions = torch.nonzero(coverage_to_live.ge(0)).flatten()
    rectangles = _document_rectangles(address_plan.rectangles, live_cells)
    return TextSelectedCellPlan(
        request_addresses=request.addresses,
        request_document_ids=request.document_ids,
        unique_address_keys=unique_keys,
        request_to_unique=request_to_unique,
        coverage_indices=address_plan.coverage.coverage_indices.index_select(
            0, coverage_positions
        ),
        coverage_to_live_cell=coverage_to_live.index_select(
            0, coverage_positions
        ),
        live_cell_document_ids=rectangles.document_ids,
        live_cell_channels=rectangles.channels,
        row_starts=rectangles.row_starts,
        row_stops=rectangles.row_stops,
        column_starts=rectangles.column_starts,
        column_stops=rectangles.column_stops,
        incidence_live_cell_positions=global_to_live.index_select(
            0, incidence_cells
        ),
        incidence_unique_address_positions=incidence_unique_addresses,
        query_grid_sizes=address_plan.support.source_shapes,
        level_counts=address_plan.support.level_counts,
    )


def _packed_incidence_weights(plan: TextSelectedCellPlan) -> torch.Tensor:
    cells = plan.incidence_live_cell_positions
    address_positions = plan.incidence_unique_address_positions
    keys = plan.unique_address_keys.index_select(0, address_positions)
    documents = keys[:, 0]
    sizes = plan.query_grid_sizes.index_select(0, documents)
    return requested_haar_rectangle_weights(
        keys[:, 1:],
        plan.row_starts.index_select(0, cells),
        plan.row_stops.index_select(0, cells),
        plan.column_starts.index_select(0, cells),
        plan.column_stops.index_select(0, cells),
        raster_height=sizes[:, 0],
        raster_width=sizes[:, 1],
        levels=plan.level_counts.index_select(0, documents),
    )


def evaluate_solid_text_background(
    plan: TextSelectedCellPlan,
    solid_rgb_uint8: torch.Tensor,
) -> TextBackgroundHaarEvaluation:
    """Evaluate an explicitly selected constant RGB background analytically."""

    request_documents = plan.request_document_ids
    request_sizes = plan.query_grid_sizes.index_select(0, request_documents)
    request_rgb = solid_rgb_uint8.index_select(
        0, request_documents
    ).to(torch.float32) * (1.0 / 255.0)
    background_scales = requested_haar_rectangle_weights(
        plan.request_addresses,
        plan.request_addresses.new_zeros(plan.request_addresses.shape[0]),
        request_sizes[:, 0],
        plan.request_addresses.new_zeros(plan.request_addresses.shape[0]),
        request_sizes[:, 1],
        raster_height=request_sizes[:, 0],
        raster_width=request_sizes[:, 1],
        levels=plan.level_counts.index_select(0, request_documents),
    )
    incidence_cells = plan.incidence_live_cell_positions
    incidence_documents = plan.live_cell_document_ids.index_select(
        0, incidence_cells
    )
    incidence_channels = plan.live_cell_channels.index_select(
        0, incidence_cells
    )
    incidence_rgb = solid_rgb_uint8.index_select(
        0, incidence_documents
    ).to(torch.float32) * (1.0 / 255.0)
    return TextBackgroundHaarEvaluation(
        requested_values=background_scales[:, None] * request_rgb,
        incidence_values=(
            _packed_incidence_weights(plan)
            * incidence_rgb.gather(1, incidence_channels[:, None]).flatten()
        ),
    )


def compile_text_background_haar_sample_plan(
    plan: TextSelectedCellPlan,
    sampled_documents: torch.Tensor,
) -> TextBackgroundHaarSamplePlan:
    """Compile only raster points required by selected nonconstant moments."""

    device = plan.request_addresses.device
    sampled = sampled_documents.to(device=device, dtype=torch.bool)
    request_positions = torch.nonzero(
        sampled.index_select(0, plan.request_document_ids)
    ).flatten()
    incidence_cells = plan.incidence_live_cell_positions
    incidence_documents = plan.live_cell_document_ids.index_select(
        0, incidence_cells
    )
    incidence_positions = torch.nonzero(
        sampled.index_select(0, incidence_documents)
    ).flatten()

    request_sample_keys = []
    request_row_positions = []
    request_weights = []
    request_to_unique_positions = torch.empty_like(request_positions)
    incidence_sample_keys = []
    incidence_owner_positions = []
    incidence_weights = []
    request_unique_row_count = 0
    document_count = plan.query_grid_sizes.shape[0]
    for document in range(document_count):
        document_requests = torch.nonzero(
            plan.request_document_ids.index_select(
                0, request_positions
            ).eq(document)
        ).flatten()
        if document_requests.shape[0] > 0:
            local_request_positions = request_positions.index_select(
                0, document_requests
            )
            height, width = map(
                int,
                plan.query_grid_sizes[document].to(device="cpu").tolist(),
            )
            levels = int(plan.level_counts[document].to(device="cpu"))
            (
                flat_positions,
                local_row_positions,
                weights,
                row_offsets,
                request_inverse,
            ) = requested_haar_raster_support(
                plan.request_addresses.index_select(
                    0, local_request_positions
                ),
                raster_height=height,
                raster_width=width,
                levels=levels,
            )
            request_sample_keys.append(torch.stack((
                torch.full_like(flat_positions, document),
                flat_positions,
            ), dim=1))
            request_row_positions.append(
                local_row_positions + request_unique_row_count
            )
            request_weights.append(weights)
            request_to_unique_positions.index_copy_(
                0,
                document_requests,
                request_inverse + request_unique_row_count,
            )
            request_unique_row_count += row_offsets.shape[0] - 1

        document_incidences = torch.nonzero(
            incidence_documents.index_select(
                0, incidence_positions
            ).eq(document)
        ).flatten()
        if document_incidences.shape[0] == 0:
            continue
        selected_incidences = incidence_positions.index_select(
            0, document_incidences
        )
        address_positions = plan.incidence_unique_address_positions.index_select(
            0, selected_incidences
        )
        addresses = plan.unique_address_keys.index_select(
            0, address_positions
        )[:, 1:]
        cells = incidence_cells.index_select(0, selected_incidences)
        levels = int(plan.level_counts[document].to(device="cpu"))
        height, width = map(
            int,
            plan.query_grid_sizes[document].to(device="cpu").tolist(),
        )
        basis_rounds = addresses[:, 0]
        analysis_depths = torch.where(
            basis_rounds.eq(0),
            torch.full_like(basis_rounds, levels),
            levels - basis_rounds + 1,
        )
        extents = torch.bitwise_left_shift(
            torch.ones_like(analysis_depths), analysis_depths
        )
        row_starts = torch.maximum(
            plan.row_starts.index_select(0, cells),
            addresses[:, 1] * extents,
        )
        row_stops = torch.minimum(
            plan.row_stops.index_select(0, cells),
            torch.minimum(
                row_starts.new_full(row_starts.shape, height),
                addresses[:, 1] * extents + extents,
            ),
        )
        column_starts = torch.maximum(
            plan.column_starts.index_select(0, cells),
            addresses[:, 2] * extents,
        )
        column_stops = torch.minimum(
            plan.column_stops.index_select(0, cells),
            torch.minimum(
                column_starts.new_full(column_starts.shape, width),
                addresses[:, 2] * extents + extents,
            ),
        )
        row_counts = (row_stops - row_starts).clamp_min(0)
        column_counts = (column_stops - column_starts).clamp_min(0)
        point_counts = row_counts * column_counts
        point_offsets = exclusive_prefix_offsets(point_counts)
        owners = packed_owner_ids(point_offsets)
        ordinals = torch.arange(
            point_offsets[-1], dtype=torch.int64, device=device
        ) - point_offsets.index_select(0, owners)
        live_column_counts = column_counts.index_select(0, owners)
        rows = row_starts.index_select(0, owners) + torch.div(
            ordinals, live_column_counts, rounding_mode="floor"
        )
        columns = column_starts.index_select(0, owners) + ordinals.remainder(
            live_column_counts
        )
        incidence_sample_keys.append(torch.stack((
            torch.full_like(rows, document),
            rows * width + columns,
        ), dim=1))
        incidence_owner_positions.append(
            document_incidences.index_select(0, owners)
        )
        incidence_weights.append(requested_haar_point_weights(
            addresses.index_select(0, owners),
            rows,
            columns,
            raster_height=height,
            raster_width=width,
            levels=levels,
        ))

    empty_keys = torch.empty((0, 2), dtype=torch.int64, device=device)
    request_keys = (
        torch.cat(request_sample_keys) if request_sample_keys else empty_keys
    )
    incidence_keys = (
        torch.cat(incidence_sample_keys) if incidence_sample_keys else empty_keys
    )
    sample_keys, sample_inverse = torch.unique(
        torch.cat((request_keys, incidence_keys)),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    request_sample_count = request_keys.shape[0]
    empty_i64 = torch.empty(0, dtype=torch.int64, device=device)
    empty_f32 = torch.empty(0, dtype=torch.float32, device=device)
    return TextBackgroundHaarSamplePlan(
        document_ids=sample_keys[:, 0],
        flat_positions=sample_keys[:, 1],
        request_positions=request_positions,
        request_sample_positions=sample_inverse[:request_sample_count],
        request_unique_row_positions=(
            torch.cat(request_row_positions)
            if request_row_positions else empty_i64
        ),
        request_weights=(
            torch.cat(request_weights) if request_weights else empty_f32
        ),
        request_to_unique_positions=request_to_unique_positions,
        request_unique_row_count=request_unique_row_count,
        incidence_positions=incidence_positions,
        incidence_sample_positions=sample_inverse[request_sample_count:],
        incidence_owner_positions=(
            torch.cat(incidence_owner_positions)
            if incidence_owner_positions else empty_i64
        ),
        incidence_weights=(
            torch.cat(incidence_weights) if incidence_weights else empty_f32
        ),
    )


def evaluate_sampled_text_background(
    plan: TextSelectedCellPlan,
    sample_plan: TextBackgroundHaarSamplePlan,
    sampled_rgb: torch.Tensor,
) -> TextBackgroundHaarEvaluation:
    """Reduce sparse source-authored point samples into background moments."""

    requested_unique = sampled_rgb.new_zeros(
        (sample_plan.request_unique_row_count, 3)
    ).index_add(
        0,
        sample_plan.request_unique_row_positions,
        sampled_rgb.index_select(
            0, sample_plan.request_sample_positions
        ) * sample_plan.request_weights[:, None].to(sampled_rgb.dtype),
    )
    incidence_channels = plan.live_cell_channels.index_select(
        0,
        plan.incidence_live_cell_positions.index_select(
            0, sample_plan.incidence_positions
        ),
    )
    incidence_samples = sampled_rgb.index_select(
        0, sample_plan.incidence_sample_positions
    ).gather(
        1,
        incidence_channels.index_select(
            0, sample_plan.incidence_owner_positions
        )[:, None],
    ).flatten()
    return TextBackgroundHaarEvaluation(
        requested_values=requested_unique.index_select(
            0, sample_plan.request_to_unique_positions
        ),
        incidence_values=sampled_rgb.new_zeros(
            sample_plan.incidence_positions.shape[0]
        ).index_add(
            0,
            sample_plan.incidence_owner_positions,
            incidence_samples
            * sample_plan.incidence_weights.to(sampled_rgb.dtype),
        ),
    )


def materialize_requested_text_haar_values(
    scene: AuthoredTextScene,
    artifact: TextSceneArtifact,
    plan: TextSelectedCellPlan,
    background: TextBackgroundHaarEvaluation,
) -> torch.Tensor:
    """Reduce sparse native glyph cells and add named background moments."""

    contrast = artifact.chromatic_contrast.to(torch.float32)
    source_alpha = artifact.coverage_alpha.index_select(
        0, plan.coverage_indices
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
    cell_densities = plan.live_cell_channels.new_zeros(
        plan.live_cell_channels.shape[0]
    ).index_add(0, plan.coverage_to_live_cell, densities)
    cell_densities.clamp_max_(_TEXT_OPTICAL_DENSITY_MASK)
    scalar_densities = cell_densities.to(torch.float32)
    cell_alpha = torch.where(
        cell_densities.eq(_TEXT_OPTICAL_DENSITY_MASK),
        torch.ones_like(scalar_densities),
        1.0 - torch.exp(-scalar_densities / _TEXT_OPTICAL_DENSITY_SCALE),
    )
    foreground_bases = scene.integer_offsets.index_select(
        0, plan.live_cell_document_ids
    )
    foreground = scene.integer_values.index_select(0, foreground_bases + 1)
    foreground_rgb = torch.stack((
        torch.bitwise_and(foreground, 255),
        torch.bitwise_and(torch.bitwise_right_shift(foreground, 8), 255),
        torch.bitwise_and(torch.bitwise_right_shift(foreground, 16), 255),
    ), dim=1).to(torch.float32) * (1.0 / 255.0)
    incidence_cells = plan.incidence_live_cell_positions
    incidence_channels = plan.live_cell_channels.index_select(
        0, incidence_cells
    )
    incidence_deltas = cell_alpha.index_select(0, incidence_cells) * (
        foreground_rgb.index_select(0, incidence_cells).gather(
            1, incidence_channels[:, None]
        ).flatten()
        * _packed_incidence_weights(plan)
        - background.incidence_values
    )
    flat_positions = (
        plan.incidence_unique_address_positions * 3 + incidence_channels
    )
    unique_deltas = incidence_deltas.new_zeros(
        plan.unique_address_keys.shape[0] * 3
    ).index_add(0, flat_positions, incidence_deltas).reshape(-1, 3)
    return background.requested_values + unique_deltas.index_select(
        0, plan.request_to_unique
    )


__all__ = [
    "compile_text_background_haar_sample_plan",
    "compile_text_candidate_haar_addresses",
    "compile_text_selected_cell_plan",
    "evaluate_sampled_text_background",
    "evaluate_solid_text_background",
    "materialize_requested_text_haar_values",
    "TextBackgroundHaarEvaluation",
    "TextBackgroundHaarSamplePlan",
    "TextHaarAddressPlan",
    "TextNativeCellRectangles",
    "TextNativeCoverageRelation",
    "TextSelectedCellPlan",
]
