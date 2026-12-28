"""Rank-generic finite-product task-basis planning and requested values.

The value-free compiler owns implicit block grids, temporal root availability,
product schedules, literal geometry, causal lowering, and bounded topology.
After PDF-and-budget selection, one request lowering owns the selected pyramid
rows, active-root source support, terminal padding, and value attachment.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Generic, NamedTuple, TypeVar

import torch

from src.literal_numeric import literal_integer, literal_real

from .basis_geometry import stacked_axis_records
from .basis_rejection import (
    PackedCompactCoefficientRowBlocks,
    RacePrefix,
    select_activation_rank_node_budget,
    select_nodes,
)
from .basis_refinement_graph import close_refinement_node_mask
from .basis_rows import PackedBasisRowLayout, TaskBasisLayoutSelection
from .coefficient_population_preconditioning import (
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
)
from .document_lowering import (
    CompleteTaskBasisDocumentLayout,
    DeclaredCoefficientDomain,
    ExplicitCoefficientDocumentLayout,
    PackedGeometryPayloadRows,
    TaskBasisGeometryLayout,
    complete_task_basis_document_layout,
    concatenate_geometry_payload_rows,
    empty_geometry_payload_rows,
    lower_declared_document_layout,
    packed_task_basis_geometry_layout,
)
from .finite_product_chirplet import (
    AffineGeneratorRun,
    CHIRP_RATE_Q16_DENOMINATOR,
    FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD,
    FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD,
    FiniteProductBlockRequest,
    FiniteProductChirpletAnalysisPlan,
    FiniteProductEmission,
    FiniteProductRootPlacement,
    FiniteProductRowSelection,
    FiniteProductStructure,
    FiniteProductValueIndex,
    FiniteProductValuePlan,
    PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY,
    PackedFiniteProductRootGeometry,
    analyze_selected_finite_product_chirplets,
    apply_finite_product_source_block_boundary,
    compile_compact_finite_product_chirplet_structure,
    compile_finite_product_source_blocks,
    compile_finite_product_value_plan,
    lower_compact_finite_product_emission_nodes,
)
from .parametric_scenegraph import (
    PackedParametricSceneSamples,
    ParametricSceneConfig,
    pack_parametric_scene_samples,
    parametric_scene_config_from_mapping,
    render_packed_motion_depth_max,
    sample_parametric_scene,
)
from .product_refinement import (
    PackedCausalRootSpans,
    dyadic_product_schedule,
    mixed_radix_coordinates,
    mixed_radix_ordinals,
)
from .sampled_fields import (
    PackedSampledFieldGeometry,
    PackedSampledFields,
    packed_sampled_field_geometry,
    sum_byte_terms,
)
from .finite_schedule import exclusive_prefix_offsets
from .source_sampling import (
    box_muller_normal,
    counter_uniforms,
    integer_range,
    packed_owner_ids,
    packed_owner_local_positions,
)
from .task_basis_types import namedtuple_from_exact_mapping


SourceAuthorityT = TypeVar("SourceAuthorityT")
AnalysisPlanT = TypeVar("AnalysisPlanT")


class FiniteProductChirpletFunctional(NamedTuple):
    """Shared finite-product analysis operands inside a distinct source case."""

    block_extents: tuple[int, ...]
    chirp_rates_cycles_per_block: tuple[float, ...]
    boundary_law: str
    support_rms_law: str


class FiniteProductPlan(NamedTuple, Generic[AnalysisPlanT]):
    """One shared finite-product analysis and coefficient-row authority."""

    analysis_plan: AnalysisPlanT
    coefficient_layout: "CompactFiniteProductLayout"


class FiniteProductSourcePlan(NamedTuple, Generic[SourceAuthorityT, AnalysisPlanT]):
    """Source acquisition authority plus one value-free shared plan."""

    source_authority: SourceAuthorityT
    field_geometry: PackedSampledFieldGeometry
    task_basis: FiniteProductPlan[AnalysisPlanT]
    source_identities: torch.Tensor
    value_scalar_capacity: int
    acquisition_byte_counts: torch.Tensor


class FiniteProductBytePhases(NamedTuple):
    """Reusable byte-valued phases of finite-product value acquisition."""

    value_compiler: torch.Tensor
    retained_value_request: torch.Tensor
    pyramid_execution: torch.Tensor
    fixed_block_compiler: torch.Tensor
    retained_fixed_block_request: torch.Tensor
    fixed_block_execution: torch.Tensor


class FiniteProductValueRequest(NamedTuple):
    """One source-neutral finite-product coefficient request."""

    complete_row_storage_positions: torch.Tensor
    coefficient_values: FiniteProductValuePlan


class _RunIndex(NamedTuple):
    row_origins: torch.Tensor
    row_ends: torch.Tensor
    document_ids: torch.Tensor
    positions: torch.Tensor
    generator_origins: torch.Tensor
    root_span_origins: torch.Tensor
    root_span_strides: torch.Tensor
    rows_per_root: torch.Tensor
    node_address_origins: torch.Tensor
    nodes_per_root: torch.Tensor
    emission_row_origins: torch.Tensor


class _EmissionIndex(NamedTuple):
    row_origins: torch.Tensor
    row_ends: torch.Tensor
    node_address_origins: torch.Tensor
    stages: torch.Tensor
    row_factors: torch.Tensor
    axis_digit_counts: torch.Tensor
    coordinate_extents: torch.Tensor
    axis_value_offsets: torch.Tensor
    coordinate_values: torch.Tensor
    address_values: torch.Tensor
    address_steps: torch.Tensor
    node_addresses: torch.Tensor
    node_ordinal_columns: torch.Tensor
    coordinate_address_columns: torch.Tensor
    within_address_columns: torch.Tensor
    within_widths: torch.Tensor
    within_extents: torch.Tensor


class _RowIndex(NamedTuple):
    row_count: int
    runs: _RunIndex
    emissions: _EmissionIndex


class CompactFiniteProductLayout(NamedTuple):
    """Implicit emission spans and their bounded row-race intervals."""

    geometry: TaskBasisGeometryLayout
    runtime_scalar_counts: torch.Tensor
    document_row_offsets: torch.Tensor
    mandatory_row_counts: torch.Tensor
    blocks: PackedCompactCoefficientRowBlocks
    row_index: _RowIndex
    value_index: FiniteProductValueIndex


class FiniteProductRowUnrank(NamedTuple):
    """One canonical finite-product row lowering shared by every consumer."""

    storage_positions: torch.Tensor
    document_ids: torch.Tensor
    run_indices: torch.Tensor
    emission_positions: torch.Tensor
    root_span_positions: torch.Tensor
    local_node_positions: torch.Tensor
    within_node_positions: torch.Tensor
    axis_positions: torch.Tensor
    refinement_coordinates: torch.Tensor
    refinement_coordinate_widths: torch.Tensor
    refinement_stages: torch.Tensor
    coefficient_values: FiniteProductRowSelection


def finite_product_acquisition_byte_counts(*phase_byte_counts: torch.Tensor) -> torch.Tensor:
    """Reduce the actual source-selected acquisition phases to one bound."""

    return torch.stack(phase_byte_counts).amax(0)


def finite_product_byte_phases(
    field_geometry: PackedSampledFieldGeometry,
    coefficient_layout: CompactFiniteProductLayout,
) -> FiniteProductBytePhases:
    """Measure reusable common and fixed-block finite-product phases."""

    runtime_scalars = field_geometry.runtime_scalar_counts.to(torch.int64)
    sampled_scalars = field_geometry.document_offsets.diff() * runtime_scalars
    rows = coefficient_layout.document_row_offsets.diff()
    coeff_scalars = rows * runtime_scalars
    runs = coefficient_layout.row_index.runs
    run_repeats = torch.div(runs.row_ends - runs.row_origins, runs.rows_per_root, rounding_mode="floor")
    run_leaf_shapes = coefficient_layout.value_index.run_leaf_shapes
    run_leaf_counts = run_leaf_shapes.prod(1)
    run_docs = coefficient_layout.value_index.run_document_ids
    run_freqs = torch.div(runs.rows_per_root, runs.nodes_per_root, rounding_mode="floor")
    generators = rows.new_zeros(rows.shape).index_add_(0, run_docs, run_repeats)
    source_blocks = rows.new_zeros(rows.shape).index_add_(0, run_docs, run_repeats * run_leaf_counts)
    source_cells = rows.new_zeros(rows.shape).index_add_(0, run_docs, run_repeats * run_leaf_counts * run_freqs)
    tmpl_count = len(coefficient_layout.value_index.pyramids)
    doc_tmpl_keys, groups = torch.unique(
        run_docs * tmpl_count + coefficient_layout.value_index.run_template_positions,
        sorted=True, return_inverse=True,
    )
    tmpl_gens = run_repeats.new_zeros(doc_tmpl_keys.shape[0]).index_add_(0, groups, run_repeats)
    tmpl_blocks = run_repeats.new_zeros(doc_tmpl_keys.shape[0]).index_add_(0, groups, run_repeats * run_leaf_counts)
    tmpl_docs = torch.div(doc_tmpl_keys, tmpl_count, rounding_mode="floor")
    templates = rows.new_zeros(rows.shape).index_add_(0, tmpl_docs, torch.ones_like(tmpl_docs))
    max_tmpl_gens = rows.new_zeros(rows.shape).scatter_reduce_(0, tmpl_docs, tmpl_gens, reduce="amax")
    max_tmpl_blocks = rows.new_zeros(rows.shape).scatter_reduce_(0, tmpl_docs, tmpl_blocks, reduce="amax")
    max_tmpl_leaves = rows.new_zeros(rows.shape).scatter_reduce_(
        0, tmpl_docs, torch.div(tmpl_blocks, tmpl_gens, rounding_mode="floor"), reduce="amax",
    )
    unrank_rank = coefficient_layout.row_index.emissions.coordinate_extents.shape[1]
    source_rank = run_leaf_shapes.shape[1]

    retained_unrank = sum_byte_terms(rows, ((rows, torch.int64, 12 + 3 * unrank_rank),))
    completed_plan = sum_byte_terms(rows, ((generators, torch.int64, 6), (1, torch.int64), (rows, torch.int64, 4)))
    value_compiler = torch.maximum(
        retained_unrank + sum_byte_terms(rows, ((rows, torch.int64, 6 + 3 * unrank_rank),)),
        torch.maximum(
            retained_unrank + sum_byte_terms(rows, ((rows, torch.int64, 4), (generators, torch.int64, 3))),
            retained_unrank + sum_byte_terms(rows, (
                (generators, torch.int64, 9 + source_rank), (rows, torch.int64, 7),
                (templates, torch.int64, 15), (2, torch.int64), (torch.maximum(generators, rows), torch.int64),
            )),
        ),
    )
    retained_request = sum_byte_terms(rows, ((rows, torch.int64),)) + completed_plan
    retained_relations = retained_request + sum_byte_terms(rows, (
        (source_blocks, torch.int64), (source_cells, torch.int64), (source_cells, torch.bool), (6 + source_rank, torch.int64),
    ))
    block_compiler = retained_request + sum_byte_terms(rows, (
        (source_blocks, torch.int64, 2), (generators, torch.int64, 2), (8 + source_rank, torch.int64),
        (max_tmpl_blocks, torch.int64, 2 + 2 * source_rank), (max_tmpl_leaves, torch.int64, 2 * source_rank),
        (max_tmpl_gens, torch.int64, source_rank), (source_cells, torch.int64), (source_cells, torch.bool),
    ))
    sampled_and_coeff = sum_byte_terms(rows, ((sampled_scalars, torch.float32, 2), (coeff_scalars, torch.float32, 2)))
    analysis_peak = sampled_and_coeff + sum_byte_terms(
        rows, ((rows, torch.float32), (rows, torch.complex64), (coeff_scalars, torch.complex64, 6)),
    )
    pyramid_execution = sum_byte_terms(rows, ((coeff_scalars, torch.complex64, 8), (max_tmpl_blocks, torch.int64)))
    return FiniteProductBytePhases(
        value_compiler=value_compiler,
        retained_value_request=retained_request,
        pyramid_execution=pyramid_execution,
        fixed_block_compiler=block_compiler,
        retained_fixed_block_request=retained_relations,
        fixed_block_execution=torch.maximum(analysis_peak, sampled_and_coeff + pyramid_execution) + retained_relations,
    )


def _row_index(compact: FiniteProductStructure, document_row_counts: list[int], device: torch.device) -> _RowIndex:
    """Compile monotone run/emission intervals and packed axis gathers."""

    doc_origins: list[int] = []
    doc_origin = 0
    for count in document_row_counts:
        doc_origins.append(doc_origin)
        doc_origin += count
    emissions = compact.emissions
    run_rows: list[tuple[int, ...]] = []
    em_origins = [0] * len(emissions)
    em_ends = [0] * len(emissions)
    em_origin = 0
    for doc, groups in enumerate(compact.document_groups):
        for run_pos, g in enumerate(groups):
            row_origin = doc_origins[doc] + g.complete_row_origin
            run_rows.append((
                row_origin, row_origin + g.repeat_count * g.row_count_per_root, doc, run_pos,
                g.generator_origin, g.root_span_origin, g.root_span_stride, g.row_count_per_root,
                g.node_address_origin, g.node_count_per_root, em_origin,
            ))
            for e_pos in range(g.emission_begin, g.emission_limit):
                e = emissions[e_pos]
                origin = em_origin + e.generator_row_origin
                em_origins[e_pos] = origin
                em_ends[e_pos] = origin + math.prod(a.shape[0] for a in e.coordinate_axes) * e.within_node_row_count
            em_origin += g.row_count_per_root

    coord_parts, addr_parts, step_parts, axis_offsets, coord_extents = [], [], [], [], []
    offset = 0
    for e in emissions:
        local_offsets, local_extents = [], []
        for coord_ax, addr_ax, step_ax in zip(e.coordinate_axes, e.address_axes, e.address_axis_steps, strict=True):
            local_offsets.append(offset)
            local_extents.append(coord_ax.shape[0])
            offset += coord_ax.shape[0]
            coord_parts.append(coord_ax)
            addr_parts.append(addr_ax)
            step_parts.append(step_ax)
        axis_offsets.append(local_offsets)
        coord_extents.append(local_extents)

    max_within = max(e.within_node_address_extents.shape[0] for e in emissions)
    within_extents = torch.stack(tuple(
        torch.cat((e.within_node_address_extents, e.within_node_address_extents.new_ones(max_within - e.within_node_address_extents.shape[0])))
        for e in emissions
    ))
    ikw = dict(dtype=torch.int64, device=device)
    return _RowIndex(
        doc_origin,
        _RunIndex(*(torch.tensor(col, **ikw) for col in zip(*run_rows, strict=True))),
        _EmissionIndex(
            row_origins=torch.tensor(em_origins, **ikw),
            row_ends=torch.tensor(em_ends, **ikw),
            node_address_origins=torch.tensor(tuple(e.node_address_origin for e in emissions), **ikw),
            stages=torch.tensor(tuple(e.stage for e in emissions), **ikw),
            row_factors=torch.tensor(tuple(e.within_node_row_count for e in emissions), **ikw),
            axis_digit_counts=torch.stack(tuple(e.axis_digit_counts for e in emissions)),
            coordinate_extents=torch.tensor(coord_extents, **ikw),
            axis_value_offsets=torch.tensor(axis_offsets, **ikw),
            coordinate_values=torch.cat(tuple(coord_parts)),
            address_values=torch.cat(tuple(addr_parts)),
            address_steps=torch.cat(tuple(step_parts)),
            node_addresses=torch.stack(tuple(e.node_address for e in emissions)),
            node_ordinal_columns=torch.tensor(tuple(e.node_ordinal_address_column for e in emissions), **ikw),
            coordinate_address_columns=torch.tensor(tuple(e.coordinate_address_columns for e in emissions), **ikw),
            within_address_columns=torch.tensor(tuple(e.within_node_address_column for e in emissions), **ikw),
            within_widths=torch.tensor(tuple(e.within_node_address_extents.shape[0] for e in emissions), **ikw),
            within_extents=within_extents,
        ),
    )


def _value_index(compact: FiniteProductStructure, device: torch.device) -> FiniteProductValueIndex:
    """Retain run placement and one copy of each exact pyramid template."""

    groups = tuple(g for doc_groups in compact.document_groups for g in doc_groups)
    pyramids = {g.pyramid_template_position: g.pyramid for g in groups}
    ikw = dict(dtype=torch.int64, device=device)
    return FiniteProductValueIndex(
        run_document_ids=torch.tensor(tuple(g.document_position for g in groups), **ikw),
        run_generator_offsets=exclusive_prefix_offsets(torch.tensor(tuple(g.repeat_count for g in groups), **ikw)),
        run_root_span_origins=torch.tensor(tuple(g.root_span_origin for g in groups), **ikw),
        run_root_span_strides=torch.tensor(tuple(g.root_span_stride for g in groups), **ikw),
        run_leaf_shapes=torch.tensor(tuple(tuple(a.shape[0] for a in g.pyramid.source_leaf_axes) for g in groups), **ikw),
        run_template_positions=torch.tensor(tuple(g.pyramid_template_position for g in groups), **ikw),
        pyramids=tuple(pyramids[pos] for pos in range(len(pyramids))),
    )


def compile_compact_finite_product_emission_layout(
    compact: FiniteProductStructure,
    geometry: TaskBasisGeometryLayout,
    runtime_scalar_counts: torch.Tensor,
) -> CompactFiniteProductLayout:
    """Pack template emissions as algebraically repeated race segments."""

    device = runtime_scalar_counts.device
    doc_count = runtime_scalar_counts.shape[0]
    groups = tuple(g for doc_groups in compact.document_groups for g in doc_groups)
    emissions = compact.emissions
    em_row_counts = tuple(math.prod(a.shape[0] for a in e.coordinate_axes) * e.within_node_row_count for e in emissions)
    doc_row_counts = [0] * doc_count
    mandatory_counts = [0] * doc_count
    doc_max_stages = [0] * doc_count
    block_rows: list[tuple[int, int, int, int, int, int]] = []
    for g in groups:
        doc_row_counts[g.document_position] += g.repeat_count * g.row_count_per_root
        for e_pos in range(g.emission_begin, g.emission_limit):
            e = emissions[e_pos]
            row_count = em_row_counts[e_pos]
            if e.stage == 0:
                mandatory_counts[g.document_position] += g.repeat_count * row_count
            if row_count > 0:
                doc_max_stages[g.document_position] = max(doc_max_stages[g.document_position], e.stage)
            origin = 0
            for bit in range(max(row_count.bit_length() - 1, 0), -1, -1):
                count = 1 << bit
                if row_count & count:
                    block_rows.append((
                        g.document_position, count, g.complete_row_origin + e.generator_row_origin + origin,
                        e.stage, g.repeat_count, g.row_count_per_root,
                    ))
                    origin += count
    ikw = dict(dtype=torch.int64, device=device)
    b_docs, b_counts, b_origins, b_stages, b_repeats, b_strides = (torch.tensor(col, **ikw) for col in zip(*block_rows, strict=True))
    doc_row_counts_t = torch.tensor(doc_row_counts, **ikw)
    return CompactFiniteProductLayout(
        geometry=geometry,
        runtime_scalar_counts=runtime_scalar_counts,
        document_row_offsets=exclusive_prefix_offsets(doc_row_counts_t),
        mandatory_row_counts=torch.tensor(mandatory_counts, **ikw),
        blocks=PackedCompactCoefficientRowBlocks(
            document_offsets=exclusive_prefix_offsets(torch.bincount(b_docs, minlength=doc_count)),
            document_row_counts=doc_row_counts_t,
            document_ids=b_docs,
            row_counts=b_counts,
            complete_row_origins=b_origins,
            refinement_stages=b_stages,
            repeat_counts=b_repeats,
            repeat_strides=b_strides,
            document_maximum_refinement_stages=torch.tensor(doc_max_stages, **ikw),
        ),
        row_index=_row_index(compact, doc_row_counts, device),
        value_index=_value_index(compact, device),
    )


def finite_product_chirplet_functional_from_mapping(
    values: Mapping[str, object],
    *,
    rank: int,
    scope: str,
) -> FiniteProductChirpletFunctional:
    """Resolve the one admitted finite-product functional configuration."""

    def _ranked(raw: object, convert, label: str) -> tuple:
        if not isinstance(raw, list) or len(raw) != rank:
            raise TypeError(f"{scope} {label}s must have rank {rank}: {raw!r}")
        return tuple(convert(item, f"{scope} {label}") for item in raw)

    def _literal(expected: str):
        def _check(raw: object) -> str:
            if raw != expected:
                raise TypeError(f"unsupported {scope} configuration {values!r}")
            return expected
        return _check

    return namedtuple_from_exact_mapping(
        FiniteProductChirpletFunctional, values,
        validators={
            "block_extents": lambda raw: _ranked(raw, literal_integer, "block extent"),
            "chirp_rates_cycles_per_block": lambda raw: _ranked(raw, literal_real, "chirp rate"),
            "boundary_law": _literal("periodic_block_zero_extended_terminal_v1"),
            "support_rms_law": _literal("document_coefficient_row_l2_rms_v1"),
        },
        scope=f"{scope} configuration",
    )


def finite_product_chirplet_coefficient_row_boundary(rows: PackedBasisRowLayout) -> PackedCoefficientRowBoundary:
    """Declare the source-owned single finite-product population coordinate."""

    zeros = rows.addresses.new_zeros(rows.addresses.shape[0])
    return PackedCoefficientRowBoundary(
        PackedCoefficientRowStatisticalCoordinates(zeros, zeros),
        torch.ones_like(zeros, dtype=torch.float64),
    )


def _finite_product_synthesis_geometry(
    block_extents: torch.Tensor,
    temporal_axis_count: int,
    additional_synthesis_geometry: PackedGeometryPayloadRows,
) -> PackedGeometryPayloadRows:
    """Prepend decoded domain/block operands; chirp remains a row coordinate."""

    doc_count = additional_synthesis_geometry.document_offsets.shape[0] - 1
    rank = block_extents.shape[0]
    dev = block_extents.device
    headers = torch.zeros(doc_count, 1, 4, dtype=torch.int64, device=dev)
    headers[:, 0, 0] = FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD
    headers[:, 0, 1] = PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY
    headers[:, 0, 2] = rank
    headers[:, 0, 3] = temporal_axis_count
    axes = torch.zeros(doc_count, rank, 4, dtype=torch.int64, device=dev)
    axes[:, :, 0] = FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD
    axes[:, :, 1] = torch.arange(rank, dtype=torch.int64, device=dev)[None]
    axes[:, :, 2] = block_extents[None]
    return concatenate_geometry_payload_rows((
        PackedGeometryPayloadRows(
            torch.cat((headers, axes), dim=1).reshape(-1, 4),
            torch.arange(0, doc_count * (rank + 1) + 1, rank + 1, dtype=torch.int64, device=dev),
        ),
        additional_synthesis_geometry,
    ))


def _finite_product_roots(
    geometry: PackedSampledFieldGeometry,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor,
    temporal_axis_count: int,
    temporal_root_block_extents: torch.Tensor,
) -> PackedFiniteProductRootGeometry:
    """Author root spans without lowering their complete block products."""

    dev = geometry.domain_extents.device
    grid_extents = torch.div(geometry.domain_extents + block_extents[None] - 1, block_extents[None], rounding_mode="floor")
    key_parts, coord_parts, ord_parts, doc_parts, root_counts, extent_parts = [], [], [], [], [], []
    for doc in range(geometry.document_offsets.shape[0] - 1):
        local_grid = grid_extents[doc]
        if temporal_axis_count == 0:
            root_count = 1
            root_keys = local_grid.new_empty((1, 0))
            root_coords = local_grid.new_empty((1, 0))
            root_extents = local_grid
        else:
            temporal_grid = local_grid[:temporal_axis_count]
            buffered = torch.minimum(temporal_root_block_extents, temporal_grid)
            root_grid = torch.div(temporal_grid + buffered - 1, buffered, rounding_mode="floor")
            root_count = int(torch.prod(root_grid))
            root_coords = mixed_radix_coordinates(torch.arange(root_count, dtype=torch.int64, device=dev), root_grid)
            root_keys = torch.minimum(
                (root_coords + 1) * buffered * block_extents[:temporal_axis_count],
                geometry.domain_extents[doc, :temporal_axis_count],
            )
            root_extents = torch.cat((buffered, local_grid[temporal_axis_count:]))
        ordinals = torch.arange(root_count, dtype=torch.int64, device=dev)
        key_parts.append(root_keys.reshape(-1))
        coord_parts.append(root_coords)
        ord_parts.append(ordinals)
        doc_parts.append(torch.full_like(ordinals, doc))
        root_counts.append(root_count)
        extent_parts.append(root_extents)
    root_count_t = torch.tensor(root_counts, dtype=torch.int64, device=dev)
    total_roots = sum(root_counts)
    key_offsets = (
        root_count_t.new_zeros(total_roots + 1)
        if temporal_axis_count == 0
        else torch.arange(0, total_roots * temporal_axis_count + 1, temporal_axis_count, dtype=torch.int64, device=dev)
    )
    return PackedFiniteProductRootGeometry(
        PackedCausalRootSpans(torch.cat(key_parts), key_offsets, torch.cat(ord_parts), torch.cat(doc_parts), exclusive_prefix_offsets(root_count_t)),
        FiniteProductRootPlacement(torch.cat(coord_parts), grid_extents, torch.stack(extent_parts), chirp_rates_q16),
    )


def _axis_geometry(
    geometry: PackedSampledFieldGeometry,
    root_extents: torch.Tensor,
    axis_digit_counts: tuple[torch.Tensor, ...],
    spacing_numerators: torch.Tensor,
    spacing_denominators: torch.Tensor,
) -> PackedGeometryPayloadRows:
    doc_count, rank = geometry.domain_extents.shape
    dev = geometry.domain_extents.device
    axis_ordinals = torch.arange(rank, dtype=torch.int64, device=dev)
    zeros, ones = torch.zeros_like(axis_ordinals), torch.ones_like(axis_ordinals)
    boundary = torch.full_like(axis_ordinals, PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY)
    values = torch.cat(tuple(
        stacked_axis_records((
            axis_ordinals, geometry.domain_extents[d], root_extents[d],
            zeros, ones, spacing_numerators[d], spacing_denominators[d], boundary, axis_digit_counts[d],
        ))
        for d in range(doc_count)
    ))
    return PackedGeometryPayloadRows(values, torch.arange(0, doc_count * rank + 1, rank, dtype=torch.int64, device=dev))


def compile_compact_finite_product_task_basis_document_plan(
    field_geometry: PackedSampledFieldGeometry,
    functional: FiniteProductChirpletFunctional,
    temporal_axis_count: int,
    temporal_root_block_extents: tuple[int, ...],
    axis_spacing_numerators: torch.Tensor,
    axis_spacing_denominators: torch.Tensor,
    additional_synthesis_geometry: PackedGeometryPayloadRows,
    *,
    descriptor_width: int,
) -> FiniteProductPlan:
    """Compile the sole compact generator, metadata, and row authority."""

    match functional:
        case FiniteProductChirpletFunctional(
            block_extents, chirp_rates, "periodic_block_zero_extended_terminal_v1", "document_coefficient_row_l2_rms_v1",
        ):
            pass
        case unsupported:
            raise TypeError(f"unsupported finite-product functional {unsupported!r}")
    dev = field_geometry.domain_extents.device
    doc_count, rank = field_geometry.domain_extents.shape
    extents = torch.tensor(block_extents, dtype=torch.int64, device=dev)
    rates = torch.round(torch.tensor(chirp_rates, dtype=torch.float32, device=dev) * CHIRP_RATE_Q16_DENOMINATOR).to(torch.int64)[None].expand(doc_count, -1)
    roots = _finite_product_roots(field_geometry, extents, rates, temporal_axis_count, torch.tensor(temporal_root_block_extents, dtype=torch.int64, device=dev))
    root_extents = roots.placement.document_root_block_extents
    schedules = tuple(dyadic_product_schedule(root_extents[d], temporal_axis_count) for d in range(doc_count))
    digit_counts = tuple(torch.bincount(s.stage_event_axis_ids, minlength=rank) for s in schedules)
    structure = compile_compact_finite_product_chirplet_structure(field_geometry, roots, extents, schedules, temporal_axis_count)
    geometry = packed_task_basis_geometry_layout(
        temporal_axis_counts=torch.full((doc_count,), temporal_axis_count, dtype=torch.int64, device=dev),
        axis_geometry=_axis_geometry(field_geometry, root_extents, digit_counts, axis_spacing_numerators, axis_spacing_denominators),
        schedules=schedules,
        source_geometry=_finite_product_synthesis_geometry(extents, temporal_axis_count, additional_synthesis_geometry),
        descriptor_width=descriptor_width,
    )
    return FiniteProductPlan(
        structure,
        compile_compact_finite_product_emission_layout(structure, geometry, field_geometry.runtime_scalar_counts * 2),
    )


def unrank_finite_product_rows(
    coefficient_layout: CompactFiniteProductLayout,
    complete_row_storage_positions: torch.Tensor,
) -> FiniteProductRowUnrank:
    """Project stored complete rows once and unrank their canonical identities."""

    if not isinstance(coefficient_layout, CompactFiniteProductLayout):
        raise TypeError(f"unsupported finite-product coefficient layout {coefficient_layout!r}")
    storage_positions = complete_row_storage_positions.to(dtype=torch.int64, device=coefficient_layout.document_row_offsets.device)
    runs, emissions = coefficient_layout.row_index.runs, coefficient_layout.row_index.emissions
    run_indices = torch.searchsorted(runs.row_ends, storage_positions, right=True)
    run_rows = storage_positions - runs.row_origins.index_select(0, run_indices)
    rows_per_root = runs.rows_per_root.index_select(0, run_indices)
    repeat_positions = torch.div(run_rows, rows_per_root, rounding_mode="floor")
    generator_rows = torch.remainder(run_rows, rows_per_root)
    emission_rows = runs.emission_row_origins.index_select(0, run_indices) + generator_rows
    emission_positions = torch.searchsorted(emissions.row_ends, emission_rows, right=True)
    local_em_rows = emission_rows - emissions.row_origins.index_select(0, emission_positions)
    row_factors = emissions.row_factors.index_select(0, emission_positions)
    local_nodes = torch.div(local_em_rows, row_factors, rounding_mode="floor")
    axis_positions = mixed_radix_coordinates(local_nodes, emissions.coordinate_extents.index_select(0, emission_positions))
    packed_axis = emissions.axis_value_offsets.index_select(0, emission_positions) + axis_positions
    coordinates = emissions.coordinate_values.index_select(0, packed_axis.reshape(-1)).reshape_as(packed_axis)
    return FiniteProductRowUnrank(
        storage_positions=storage_positions,
        document_ids=runs.document_ids.index_select(0, run_indices),
        run_indices=run_indices,
        emission_positions=emission_positions,
        root_span_positions=(
            repeat_positions * runs.root_span_strides.index_select(0, run_indices)
            + runs.root_span_origins.index_select(0, run_indices)
        ),
        local_node_positions=local_nodes,
        within_node_positions=torch.remainder(local_em_rows, row_factors),
        axis_positions=axis_positions,
        refinement_coordinates=coordinates,
        refinement_coordinate_widths=emissions.axis_digit_counts.index_select(0, emission_positions),
        refinement_stages=emissions.stages.index_select(0, emission_positions),
        coefficient_values=FiniteProductRowSelection(
            repeat_positions + runs.generator_origins.index_select(0, run_indices),
            generator_rows, runs.positions.index_select(0, run_indices), repeat_positions,
        ),
    )


def _row_columns(layout: CompactFiniteProductLayout, storage_positions: torch.Tensor) -> tuple[FiniteProductRowUnrank, torch.Tensor]:
    """Unrank rows and lower their exact shared address columns once."""

    unranked = unrank_finite_product_rows(layout, storage_positions)
    runs, emissions = layout.row_index.runs, layout.row_index.emissions
    ep, rp = unranked.emission_positions, unranked.run_indices
    addresses = emissions.node_addresses.index_select(0, ep).clone()
    node_cols = emissions.node_ordinal_columns.index_select(0, ep)
    node_deltas = (
        runs.node_address_origins.index_select(0, rp)
        + unranked.coefficient_values.repeat_positions * runs.nodes_per_root.index_select(0, rp)
        + emissions.node_address_origins.index_select(0, ep)
        + unranked.local_node_positions
    )
    addresses.scatter_add_(1, node_cols.clamp_min(0)[:, None], torch.where(node_cols.ge(0), node_deltas, torch.zeros_like(node_deltas))[:, None])

    packed_axis = emissions.axis_value_offsets.index_select(0, ep) + unranked.axis_positions
    addr_vals = emissions.address_values.index_select(0, packed_axis.reshape(-1)).reshape_as(packed_axis)
    addr_steps = emissions.address_steps.index_select(0, packed_axis.reshape(-1)).reshape_as(packed_axis)
    coord_cols = emissions.coordinate_address_columns.index_select(0, ep)
    coord_pos = coord_cols.clamp_min(0)
    desired = addr_vals + unranked.coefficient_values.repeat_positions[:, None] * addr_steps
    addresses.scatter_add_(1, coord_pos, torch.where(coord_cols.ge(0), desired - addresses.gather(1, coord_pos), torch.zeros_like(desired)))

    within_width = emissions.within_extents.shape[1]
    if within_width > 0:
        within_axes = torch.arange(within_width, dtype=torch.int64, device=storage_positions.device)[None]
        within_pos = mixed_radix_coordinates(unranked.within_node_positions, emissions.within_extents.index_select(0, ep))
        within_cols = (emissions.within_address_columns.index_select(0, ep)[:, None] + within_axes).clamp(0, addresses.shape[1] - 1)
        present = within_axes.lt(emissions.within_widths.index_select(0, ep)[:, None])
        addresses.scatter_add_(1, within_cols, torch.where(present, within_pos - addresses.gather(1, within_cols), torch.zeros_like(within_pos)))
    return unranked, addresses


def _lower_requested_finite_product_rows(
    compact: FiniteProductStructure,
    layout: CompactFiniteProductLayout,
    source_row_positions: torch.Tensor,
) -> CompleteTaskBasisDocumentLayout:
    """Lower requested rows through the one declared-domain construction."""

    unranked, addresses = _row_columns(layout, source_row_positions)
    coords = unranked.refinement_coordinates
    doc_count = layout.runtime_scalar_counts.shape[0]
    dev = source_row_positions.device
    explicit = ExplicitCoefficientDocumentLayout(
        addresses=addresses,
        refinement_coordinate_values=coords.reshape(-1),
        refinement_coordinate_offsets=torch.arange(0, coords.numel() + 1, coords.shape[1], dtype=torch.int64, device=dev),
        root_span_positions=unranked.root_span_positions,
        refinement_stages=unranked.refinement_stages,
        document_offsets=exclusive_prefix_offsets(torch.bincount(unranked.document_ids, minlength=doc_count)),
        runtime_scalar_counts=layout.runtime_scalar_counts,
        address_column_counts=torch.full((doc_count,), addresses.shape[1], dtype=torch.int64, device=dev),
    )
    prepared = lower_declared_document_layout(explicit, *DeclaredCoefficientDomain(compact.root_spans, layout.geometry))
    return complete_task_basis_document_layout(prepared, torch.zeros(prepared.rows.document_ids.shape[0], dtype=torch.bool, device=prepared.rows.addresses.device))


def _compact_emission_closure_nodes(
    group: AffineGeneratorRun,
    emission: FiniteProductEmission,
    closure_roots: torch.Tensor,
    closure_coordinates: torch.Tensor,
    closure_activation_ranks: torch.Tensor,
    coordinate_extents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve bounded ancestor coordinates inside one Cartesian emission."""

    node_count = math.prod(axis.shape[0] for axis in emission.coordinate_axes)
    if emission.stage == 0:
        roots = torch.arange(group.repeat_count, dtype=torch.int64, device=closure_coordinates.device) * group.root_span_stride + group.root_span_origin
        root_positions = roots.repeat_interleave(node_count)
        return (
            root_positions,
            torch.arange(node_count, dtype=torch.int64, device=closure_coordinates.device).repeat(group.repeat_count),
            torch.full_like(root_positions, torch.iinfo(torch.int64).max),
        )
    if closure_roots.numel() == 0:
        return (closure_roots,) * 3
    local_parts = []
    present = torch.ones(closure_roots.shape[0], dtype=torch.bool, device=closure_coordinates.device)
    for axis_pos, axis in enumerate(emission.coordinate_axes):
        req = closure_coordinates[:, axis_pos].contiguous()
        ins = torch.searchsorted(axis, req)
        present &= ins.lt(axis.shape[0]) & axis.index_select(0, ins.clamp_max(axis.shape[0] - 1)).eq(req)
        local_parts.append(ins)
    ordinals = mixed_radix_ordinals(torch.stack(local_parts, dim=1), coordinate_extents)
    # The closure is already unique and ordered by root, stage, coordinates.
    keep = torch.nonzero(present).flatten()
    return closure_roots.index_select(0, keep), ordinals.index_select(0, keep), closure_activation_ranks.index_select(0, keep)


def select_compact_finite_product_task_basis_layout(
    compact: FiniteProductStructure,
    layout: CompactFiniteProductLayout,
    prefix: RacePrefix,
    coefficient_row_budgets: torch.Tensor,
) -> TaskBasisLayoutSelection:
    """Materialize only activated nodes and apply the shared exact budget cut."""

    device = layout.document_row_offsets.device
    unranked = unrank_finite_product_rows(
        layout, layout.document_row_offsets.index_select(0, prefix.document_ids) + prefix.complete_row_positions,
    )
    emissions = compact.emissions
    selected_stages = unranked.refinement_stages
    max_stage = max(e.stage for e in emissions)
    stage_domain = torch.arange(max_stage + 1, dtype=torch.int64, device=device)
    live = stage_domain[None] <= selected_stages[:, None]
    closure_stages = stage_domain[None].expand(selected_stages.shape[0], -1)[live]
    closure_owners = torch.arange(selected_stages.shape[0], dtype=torch.int64, device=device)[:, None].expand(-1, max_stage + 1)[live]
    closure_widths = unranked.refinement_coordinate_widths.index_select(0, closure_owners)
    owner_stages = selected_stages.index_select(0, closure_owners)
    closure_coords = torch.bitwise_right_shift(
        unranked.refinement_coordinates.index_select(0, closure_owners),
        (torch.minimum(owner_stages[:, None], closure_widths) - torch.minimum(closure_stages[:, None], closure_widths)).clamp_min(0),
    )
    closure_keys, inverse = torch.unique(
        torch.cat((unranked.root_span_positions.index_select(0, closure_owners)[:, None], closure_stages[:, None], closure_coords), dim=1),
        dim=0, sorted=True, return_inverse=True,
    )
    closure_ranks = torch.full((closure_keys.shape[0],), torch.iinfo(torch.int64).max, dtype=torch.int64, device=device)
    closure_ranks.scatter_reduce_(0, inverse, prefix.race_ranks.index_select(0, closure_owners), reduce="amin", include_self=True)
    stage_order = torch.argsort(closure_keys[:, 1], stable=True)
    closure_keys = closure_keys.index_select(0, stage_order)
    closure_ranks = closure_ranks.index_select(0, stage_order)
    closure_roots = closure_keys[:, 0]

    parts: list[tuple[torch.Tensor, ...]] = []
    for doc_groups in compact.document_groups:
        for g in doc_groups:
            deltas = closure_roots - g.root_span_origin
            group_pos = torch.nonzero(
                deltas.ge(0) & torch.remainder(deltas, g.root_span_stride).eq(0)
                & torch.div(deltas, g.root_span_stride, rounding_mode="floor").lt(g.repeat_count)
            ).flatten()
            g_keys = closure_keys.index_select(0, group_pos)
            g_roots, g_coords = g_keys[:, 0], g_keys[:, 2:]
            g_ranks = closure_ranks.index_select(0, group_pos)
            stage_offsets = [*torch.searchsorted(g_keys[:, 1].contiguous(), stage_domain).to(device="cpu").tolist(), g_keys.shape[0]]
            for e_pos in range(g.emission_begin, g.emission_limit):
                e = emissions[e_pos]
                extents = layout.row_index.emissions.coordinate_extents[e_pos]
                s = slice(stage_offsets[e.stage], stage_offsets[e.stage + 1])
                e_roots, local_nodes, node_ranks = _compact_emission_closure_nodes(g, e, g_roots[s], g_coords[s], g_ranks[s], extents)
                if local_nodes.numel() == 0:
                    continue
                factor = e.within_node_row_count
                within = torch.arange(factor, dtype=torch.int64, device=device)
                root_local = torch.div(e_roots - g.root_span_origin, g.root_span_stride, rounding_mode="floor")
                node_addrs, node_coords = lower_compact_finite_product_emission_nodes(
                    e, local_nodes, g.node_address_origin + root_local * g.node_count_per_root + e.node_address_origin,
                    root_local, extents,
                )
                addrs = node_addrs.repeat_interleave(factor, dim=0)
                if e.within_node_address_extents.shape[0] > 0:
                    c0 = e.within_node_address_column
                    addrs[:, c0 : c0 + e.within_node_address_extents.shape[0]] = mixed_radix_coordinates(
                        within, e.within_node_address_extents,
                    ).repeat(local_nodes.shape[0], 1)
                local_rows = local_nodes[:, None] * factor + within[None, :]
                parts.append((
                    addrs, node_coords.repeat_interleave(factor, dim=0), e_roots.repeat_interleave(factor),
                    addrs.new_full((local_rows.numel(),), e.stage),
                    layout.document_row_offsets[g.document_position] + g.complete_row_origin
                    + root_local.repeat_interleave(factor) * g.row_count_per_root + e.generator_row_origin + local_rows.reshape(-1),
                    node_ranks.repeat_interleave(factor),
                ))
    addresses, coordinates, roots, stages, complete_positions, activation_ranks = (torch.cat(col) for col in zip(*parts, strict=True))
    doc_count = layout.document_row_offsets.shape[0] - 1
    documents = compact.root_spans.document_ids.index_select(0, roots)
    explicit = ExplicitCoefficientDocumentLayout(
        addresses=addresses,
        refinement_coordinate_values=coordinates.reshape(-1),
        refinement_coordinate_offsets=torch.arange(0, coordinates.numel() + 1, coordinates.shape[1], dtype=torch.int64, device=device),
        root_span_positions=roots,
        refinement_stages=stages,
        document_offsets=exclusive_prefix_offsets(torch.bincount(documents, minlength=doc_count)),
        runtime_scalar_counts=layout.runtime_scalar_counts,
        address_column_counts=layout.runtime_scalar_counts.new_full((doc_count,), addresses.shape[1]),
    )
    prepared = lower_declared_document_layout(explicit, compact.root_spans, layout.geometry)
    serialized_complete = complete_positions.index_select(0, prepared.serialized_input_row_positions)
    serialized_ranks = activation_ranks.index_select(0, prepared.serialized_input_row_positions)
    bounded = complete_task_basis_document_layout(prepared, stages.index_select(0, prepared.serialized_input_row_positions).eq(0))
    index = bounded.topology.index
    race_slots = prefix.race_ranks.shape[0]
    node_ranks = torch.full_like(index.node_stages, race_slots)
    node_ranks.scatter_reduce_(0, bounded.prepared.rows.refinement_node_positions, serialized_ranks.clamp_max(race_slots), reduce="amin", include_self=True)
    retained = select_activation_rank_node_budget(
        prefix.document_offsets, race_slots,
        index.root_spans.document_ids.index_select(0, index.node_root_span_positions),
        node_ranks, index.node_coefficient_offsets.diff(),
        close_refinement_node_mask(bounded.topology, torch.zeros_like(bounded.topology.node_mandatory)),
        coefficient_row_budgets,
    )
    selected = select_nodes(bounded, retained.nonzero().flatten())
    selected_complete = serialized_complete.index_select(0, selected.complete_row_storage_positions)
    return TaskBasisLayoutSelection(
        rows=selected.rows._replace(
            complete_row_positions=selected_complete - layout.document_row_offsets.index_select(0, selected.rows.document_ids),
            document_maximum_refinement_stages=layout.blocks.document_maximum_refinement_stages,
        ),
        complete_row_storage_positions=selected_complete,
    )


def _chirplet_analysis(analysis: FiniteProductStructure) -> FiniteProductChirpletAnalysisPlan:
    match analysis.analysis_plan:
        case FiniteProductChirpletAnalysisPlan() as chirplet:
            return chirplet
        case unsupported:
            raise TypeError(f"unsupported finite-product analysis {unsupported!r}")


def compile_finite_product_task_basis_value_request(
    analysis: FiniteProductStructure,
    coefficient_layout: CompactFiniteProductLayout,
    complete_row_storage_positions: torch.Tensor,
) -> FiniteProductValueRequest:
    """Lower arbitrary complete-row positions before source acquisition."""

    unranked = unrank_finite_product_rows(coefficient_layout, complete_row_storage_positions)
    chirplet = _chirplet_analysis(analysis)
    return FiniteProductValueRequest(
        unranked.storage_positions,
        compile_finite_product_value_plan(
            coefficient_layout.value_index, unranked.run_indices,
            unranked.coefficient_values.repeat_positions,
            unranked.coefficient_values.generator_row_positions,
            math.prod(chirplet.block_shape),
        ),
    )


def compile_finite_product_task_basis_source_blocks(
    plan: FiniteProductSourcePlan[tuple[SourceAuthorityT, ...], FiniteProductStructure],
    request: FiniteProductValueRequest,
) -> FiniteProductBlockRequest:
    """Lower one shared request through the fixed-block source support."""

    return compile_finite_product_source_blocks(
        _chirplet_analysis(plan.task_basis.analysis_plan), request.coefficient_values, plan.field_geometry,
    )


def materialize_requested_finite_product_task_basis_values(
    plan: FiniteProductSourcePlan[tuple[SourceAuthorityT, ...], FiniteProductStructure],
    request: FiniteProductValueRequest,
    source_blocks: FiniteProductBlockRequest,
    source_values: PackedSampledFields,
) -> torch.Tensor:
    """Return requested coefficient values in the caller's exact row order."""

    return analyze_selected_finite_product_chirplets(
        apply_finite_product_source_block_boundary(source_blocks, source_values),
        plan.task_basis.analysis_plan.analysis_plan,
        request.coefficient_values,
        source_blocks,
    )


def project_finite_product_target_rows(
    plan: FiniteProductSourcePlan[SourceAuthorityT, FiniteProductStructure],
    complete_row_storage_positions: torch.Tensor,
    target: PackedSampledFields,
) -> torch.Tensor:
    """Project one retained sampled field through requested finite blocks."""

    request = compile_finite_product_task_basis_value_request(
        plan.task_basis.analysis_plan, plan.task_basis.coefficient_layout, complete_row_storage_positions,
    )
    source_blocks = compile_finite_product_task_basis_source_blocks(plan, request)
    dev = target.values.device
    block_docs = source_blocks.block_document_positions.repeat_interleave(math.prod(source_blocks.block_extents)).to(dtype=torch.int64, device=dev)
    target_pos = target.geometry.document_offsets.to(device=dev).index_select(0, block_docs) + source_blocks.source_domain_ordinals.to(device=dev)
    return materialize_requested_finite_product_task_basis_values(
        plan, request, source_blocks, PackedSampledFields(target.values.index_select(0, target_pos), source_blocks.geometry),
    )


# --- Parametric chromatic motion (R=3, T=1) chirplet documents ---


MOTION_AXIS_COUNT = 3
MOTION_TEMPORAL_AXIS_COUNT = 1
MOTION_RUNTIME_SCALAR_COUNT = 3


class MotionChirpletConfig(NamedTuple):
    functional: FiniteProductChirpletFunctional


class MotionChirpletSource(NamedTuple):
    """Pure device-free procedural source configuration."""

    scene: ParametricSceneConfig
    support_extent_ranges: tuple[tuple[int, int], ...]
    temporal_root_block_extents: tuple[int]
    frame_rate: int


def motion_chirplet_config_from_mapping(
    values: Mapping[str, object],
) -> MotionChirpletConfig:
    return MotionChirpletConfig(
        finite_product_chirplet_functional_from_mapping(
            values,
            rank=MOTION_AXIS_COUNT,
            scope="motion chirplet",
        )
    )


def _motion_source_from_mapping(
    values: Mapping[str, object],
) -> MotionChirpletSource:
    def _ranges(raw: object) -> tuple[tuple[int, int], ...]:
        if not isinstance(raw, list) or len(raw) != MOTION_AXIS_COUNT:
            raise TypeError(f"motion support extent ranges must have rank three: {raw!r}")
        return tuple(integer_range(item) for item in raw)

    def _temporal_roots(raw: object) -> tuple[int]:
        if not isinstance(raw, list) or len(raw) != 1:
            raise TypeError(f"motion temporal root extents must have rank one: {raw!r}")
        return (literal_integer(raw[0], "motion temporal root block extent"),)

    return namedtuple_from_exact_mapping(
        MotionChirpletSource,
        values,
        tag=("case", "parametric_scene_motion_chirplet_v1"),
        validators={
            "scene": parametric_scene_config_from_mapping,
            "support_extent_ranges": _ranges,
            "temporal_root_block_extents": _temporal_roots,
            "frame_rate": lambda raw: literal_integer(raw, "motion frame rate"),
        },
        scope="motion source",
    )


def open_motion_chirplet_source(
    *,
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
) -> MotionChirpletSource:
    match dataset_configuration:
        case {
            "case": "procedural_source_v1",
            "identity": "parametric_scene_motion_v1",
            **remaining,
        } if not remaining:
            return _motion_source_from_mapping(source_configuration)
        case unsupported:
            raise TypeError(f"unsupported motion dataset {unsupported!r}")


def _motion_source_evaluation_byte_counts(
    geometry: PackedSampledFieldGeometry,
    coefficient_layout: CompactFiniteProductLayout,
) -> torch.Tensor:
    """Bound the packed renderer and counter-noise tensors per document."""

    rows = coefficient_layout.document_row_offsets.diff()
    scalar_counts = rows * geometry.runtime_scalar_counts.to(torch.int64)
    return sum_byte_terms(
        rows,
        (
            (rows, torch.int64, 5),
            (rows, torch.float64),
            (rows, torch.bool),
            (scalar_counts, torch.float32, 5),
            (scalar_counts, torch.int64, 2),
            (scalar_counts, torch.float64, 3),
        ),
    )


def _packed_motion_field_positions(
    scenes: PackedParametricSceneSamples,
    field_domain_extents: torch.Tensor,
    document_offsets: torch.Tensor,
    document_positions: torch.Tensor,
    field_positions: torch.Tensor,
) -> torch.Tensor:
    """Render the exact packed depth-max/bilinear acquisition functional."""

    positions = field_positions.to(dtype=torch.int64)
    selected_document_positions = document_positions.to(
        dtype=torch.int64,
        device=positions.device,
    )
    selected_document_offsets = document_offsets.to(
        dtype=torch.int64,
        device=positions.device,
    )
    field = render_packed_motion_depth_max(
        scenes,
        selected_document_offsets,
        selected_document_positions,
        positions,
        field_domain_extents,
    )
    active_documents = packed_owner_ids(selected_document_offsets)
    selected_documents = selected_document_positions.index_select(
        0, active_documents
    )
    lane_counters = (
        positions[:, None] * MOTION_RUNTIME_SCALAR_COUNT
        + torch.arange(
            MOTION_RUNTIME_SCALAR_COUNT,
            dtype=torch.int64,
            device=positions.device,
        )[None]
    )
    source_identities = scenes.source_identities.index_select(
        0, selected_documents
    )
    sampling_seeds = scenes.sampling_seeds.index_select(0, selected_documents)
    first_uniforms = counter_uniforms(
        source_identities[:, None],
        sampling_seeds[:, None],
        7407,
        lane_counters,
    )
    second_uniforms = counter_uniforms(
        source_identities[:, None],
        sampling_seeds[:, None],
        7408,
        lane_counters,
    )
    noise = box_muller_normal(
        first_uniforms,
        second_uniforms,
    ).to(field.dtype) * scenes.noise_standard_deviations.index_select(
        0, selected_documents
    )[:, None]
    receiver_live = counter_uniforms(
        source_identities,
        sampling_seeds,
        7409,
        positions,
    ).ge(
        scenes.receiver_dropout_probabilities.index_select(
            0, selected_documents
        )
    )
    return (field + noise).clamp(0.0, 1.0) * receiver_live[:, None]


def acquire_requested_motion_source_values(
    planned: FiniteProductSourcePlan[
        PackedParametricSceneSamples,
        FiniteProductStructure,
    ],
    relation: FiniteProductBlockRequest,
    device: torch.device,
) -> PackedSampledFields:
    """Render the request's packed block-local motion positions."""

    values = _packed_motion_field_positions(
        planned.source_authority,
        planned.field_geometry.domain_extents,
        relation.geometry.document_offsets,
        relation.document_positions,
        relation.source_domain_ordinals.to(device=device),
    )
    return PackedSampledFields(
        values=values,
        geometry=relation.geometry,
    )


def materialize_motion_evaluation_sampled_fields(
    planned: FiniteProductSourcePlan[
        PackedParametricSceneSamples,
        FiniteProductStructure,
    ],
    device: torch.device,
) -> PackedSampledFields:
    """Acquire the complete motion field at an explicit interpretation boundary."""

    document_positions = torch.arange(
        planned.field_geometry.domain_extents.shape[0],
        dtype=torch.int64,
        device=device,
    )
    documents = packed_owner_ids(planned.field_geometry.document_offsets)
    ordinals = packed_owner_local_positions(
        planned.field_geometry.document_offsets,
        documents,
    )
    values = _packed_motion_field_positions(
        planned.source_authority,
        planned.field_geometry.domain_extents,
        planned.field_geometry.document_offsets,
        document_positions,
        ordinals.to(device=device),
    )
    return PackedSampledFields(values, planned.field_geometry)


def plan_motion_chirplet_source(
    source: MotionChirpletSource,
    basis: MotionChirpletConfig,
    descriptor_width: int,
    sample_ids: Sequence[int],
    device: torch.device,
) -> FiniteProductSourcePlan[
    PackedParametricSceneSamples,
    FiniteProductStructure,
]:
    """Sample deterministic source authority and compile structure only."""

    samples = tuple(
        sample_parametric_scene(
            source.scene,
            source.support_extent_ranges,
            int(source_identity),
            device,
        )
        for source_identity in sample_ids
    )
    extents = torch.tensor(
        tuple(sample.support_extents for sample in samples),
        dtype=torch.int64,
        device=device,
    )
    geometry = packed_sampled_field_geometry(
        extents,
        extents.new_full(
            (extents.shape[0],),
            MOTION_RUNTIME_SCALAR_COUNT,
        ),
    )
    spacing_numerators, spacing_denominators = _motion_axis_spacings(
        geometry,
        source,
    )
    planning_operands = (
        geometry,
        basis.functional,
        MOTION_TEMPORAL_AXIS_COUNT,
        source.temporal_root_block_extents,
        spacing_numerators,
        spacing_denominators,
        empty_geometry_payload_rows(
            len(samples), geometry.domain_extents.device
        ),
    )
    task_basis = compile_compact_finite_product_task_basis_document_plan(
        *planning_operands, descriptor_width=descriptor_width
    )
    byte_phases = finite_product_byte_phases(
        geometry,
        task_basis.coefficient_layout,
    )
    return FiniteProductSourcePlan(
        source_authority=pack_parametric_scene_samples(
            samples,
            device,
            volume_depth_capacity=source.scene.volume_extent_ranges[0][1],
            background_count_capacity=(
                source.scene.background_scatterer_count_range[1]
            ),
        ),
        field_geometry=geometry,
        task_basis=task_basis,
        source_identities=torch.as_tensor(
            tuple(int(value) for value in sample_ids),
            dtype=torch.int64,
            device=device,
        ),
        value_scalar_capacity=MOTION_RUNTIME_SCALAR_COUNT * 2,
        acquisition_byte_counts=finite_product_acquisition_byte_counts(
            byte_phases.value_compiler,
            byte_phases.fixed_block_compiler,
            _motion_source_evaluation_byte_counts(
                geometry,
                task_basis.coefficient_layout,
            ) + byte_phases.retained_fixed_block_request,
            byte_phases.fixed_block_execution,
        ),
    )


def _motion_axis_spacings(
    geometry: PackedSampledFieldGeometry,
    source: MotionChirpletSource,
) -> tuple[torch.Tensor, torch.Tensor]:
    document_count = geometry.document_offsets.shape[0] - 1
    numerators = torch.ones(
        document_count,
        MOTION_AXIS_COUNT,
        dtype=torch.int64,
        device=geometry.domain_extents.device,
    )
    denominators = torch.stack(
        (
            torch.full(
                (document_count,),
                source.frame_rate,
                dtype=torch.int64,
                device=geometry.domain_extents.device,
            ),
            geometry.domain_extents[:, 1],
            geometry.domain_extents[:, 2],
        ),
        dim=1,
    )
    return numerators, denominators


__all__ = [
    "FiniteProductChirpletFunctional",
    "FiniteProductRowUnrank",
    "FiniteProductSourcePlan",
    "FiniteProductBytePhases",
    "FiniteProductValueRequest",
    "FiniteProductPlan",
    "CompactFiniteProductLayout",
    "MotionChirpletConfig",
    "MotionChirpletSource",
    "acquire_requested_motion_source_values",
    "compile_finite_product_task_basis_value_request",
    "compile_finite_product_task_basis_source_blocks",
    "compile_compact_finite_product_task_basis_document_plan",
    "compile_compact_finite_product_emission_layout",
    "finite_product_chirplet_functional_from_mapping",
    "finite_product_chirplet_coefficient_row_boundary",
    "finite_product_acquisition_byte_counts",
    "finite_product_byte_phases",
    "materialize_motion_evaluation_sampled_fields",
    "materialize_requested_finite_product_task_basis_values",
    "motion_chirplet_config_from_mapping",
    "open_motion_chirplet_source",
    "plan_motion_chirplet_source",
    "project_finite_product_target_rows",
    "select_compact_finite_product_task_basis_layout",
    "unrank_finite_product_rows",
]
