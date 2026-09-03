"""Rank-generic finite-product task-basis planning and requested values.

The value-free compiler owns implicit block grids, temporal root availability,
product schedules, literal geometry, causal lowering, and bounded topology.
After PDF-and-budget selection, one request lowering owns the selected pyramid
rows, active-root source support, terminal padding, and value attachment.
Sources own only evaluation of the request's packed domain coordinates; the
shared finite-product transform owns block restoration and coefficient analysis.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Generic, NamedTuple, TypeVar

import torch

from codec.literal_numeric import literal_integer, literal_real

from . import basis_geometry as geometry_schema
from .basis_geometry import stacked_axis_records
from .basis_rows import (
    PackedBasisRefinementTopology,
    PackedBasisRowLayout,
    TaskBasisLayoutSelection,
)
from .basis_rejection import (
    EdgeDomain,
    RacePrefix,
    PackedCompactCoefficientRowBlocks,
    PackedEdgeRowSegments,
    select_activation_rank_node_budget,
    select_nodes,
)
from .basis_refinement_graph import close_refinement_node_mask
from .coefficient_population_preconditioning import (
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
)
from .document_lowering import (
    CompleteTaskBasisDocumentLayout,
    ExplicitCoefficientDocumentLayout,
    PackedGeometryPayloadRows,
    TaskBasisGeometryLayout,
    complete_task_basis_document_layout,
    concatenate_geometry_payload_rows,
    lower_declared_document_layout,
)
from .finite_product_chirplet import (
    CHIRP_RATE_Q16_DENOMINATOR,
    FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD,
    FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD,
    PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY,
    FiniteProductChirpletAnalysisPlan,
    FiniteProductRowSelection,
    FiniteProductRootPlacement,
    AffineGeneratorRun,
    FiniteProductStructure,
    FiniteProductEmission,
    FiniteProductValuePlan,
    FiniteProductValueIndex,
    FiniteProductBlockRequest,
    PackedFiniteProductRootGeometry,
    analyze_selected_finite_product_chirplets,
    compile_finite_product_value_plan,
    compile_compact_finite_product_chirplet_structure,
    compile_finite_product_source_blocks,
    lower_compact_finite_product_emission_nodes,
    apply_finite_product_source_block_boundary,
)
from .product_refinement import (
    PackedCausalRootSpans,
    PackedProductRefinementSchedules,
    construct_product_refinement_index,
    dyadic_product_schedule,
    mixed_radix_coordinates,
    mixed_radix_ordinals,
    refinement_schedule_event_rows,
)
from .sampled_fields import PackedSampledFieldGeometry, PackedSampledFields
from .source_sampling import exclusive_prefix_offsets, packed_owner_ids


class FiniteProductChirpletFunctional(NamedTuple):
    """Shared finite-product analysis operands inside a distinct source case."""

    block_extents: tuple[int, ...]
    chirp_rates_cycles_per_block: tuple[float, ...]
    boundary_law: str
    support_rms_law: str


SourceAuthorityT = TypeVar("SourceAuthorityT")
AnalysisPlanT = TypeVar("AnalysisPlanT")


class FiniteProductPlan(
    NamedTuple,
    Generic[AnalysisPlanT],
):
    """One shared finite-product analysis and coefficient-row authority."""

    analysis_plan: AnalysisPlanT
    coefficient_layout: "CompactFiniteProductLayout"


class FiniteProductSourcePlan(
    NamedTuple,
    Generic[SourceAuthorityT, AnalysisPlanT],
):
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


def finite_product_acquisition_byte_counts(
    *phase_byte_counts: torch.Tensor,
) -> torch.Tensor:
    """Reduce the actual source-selected acquisition phases to one bound."""

    return torch.stack(phase_byte_counts).amax(0)


def finite_product_byte_phases(
    field_geometry: PackedSampledFieldGeometry,
    coefficient_layout: "CompactFiniteProductLayout",
) -> FiniteProductBytePhases:
    """Measure reusable common and fixed-block finite-product phases."""

    int_bytes = torch.int64.itemsize
    float_bytes = torch.float32.itemsize
    complex_bytes = torch.complex64.itemsize
    bool_bytes = torch.bool.itemsize
    runtime_scalar_counts = field_geometry.runtime_scalar_counts.to(torch.int64)
    sampled_scalar_counts = (
        field_geometry.document_offsets.diff() * runtime_scalar_counts
    )
    coefficient_row_counts = coefficient_layout.document_row_offsets.diff()
    coefficient_scalar_counts = coefficient_row_counts * runtime_scalar_counts

    runs = coefficient_layout.row_index.runs
    run_repeat_counts = torch.div(
        runs.row_ends - runs.row_origins,
        runs.rows_per_root,
        rounding_mode="floor",
    )
    run_leaf_shapes = coefficient_layout.value_index.run_leaf_shapes
    run_leaf_counts = run_leaf_shapes.prod(1)
    run_documents = coefficient_layout.value_index.run_document_ids
    run_frequency_counts = torch.div(
        runs.rows_per_root,
        runs.nodes_per_root,
        rounding_mode="floor",
    )
    document_generator_counts = coefficient_row_counts.new_zeros(
        coefficient_row_counts.shape
    ).index_add_(0, run_documents, run_repeat_counts)
    document_source_block_counts = coefficient_row_counts.new_zeros(
        coefficient_row_counts.shape
    ).index_add_(
        0,
        run_documents,
        run_repeat_counts * run_leaf_counts,
    )
    document_source_cell_counts = coefficient_row_counts.new_zeros(
        coefficient_row_counts.shape
    ).index_add_(
        0,
        run_documents,
        run_repeat_counts * run_leaf_counts * run_frequency_counts,
    )
    run_template_positions = coefficient_layout.value_index.run_template_positions
    template_count = len(coefficient_layout.value_index.pyramids)
    document_template_keys, run_template_groups = torch.unique(
        run_documents * template_count + run_template_positions,
        sorted=True,
        return_inverse=True,
    )
    template_generator_counts = run_repeat_counts.new_zeros(
        document_template_keys.shape[0]
    ).index_add_(0, run_template_groups, run_repeat_counts)
    template_block_counts = run_repeat_counts.new_zeros(
        document_template_keys.shape[0]
    ).index_add_(
        0,
        run_template_groups,
        run_repeat_counts * run_leaf_counts,
    )
    template_leaf_counts = torch.div(
        template_block_counts,
        template_generator_counts,
        rounding_mode="floor",
    )
    template_documents = torch.div(
        document_template_keys,
        template_count,
        rounding_mode="floor",
    )
    document_template_counts = coefficient_row_counts.new_zeros(
        coefficient_row_counts.shape
    ).index_add_(
        0,
        template_documents,
        torch.ones_like(template_documents),
    )
    maximum_template_generator_counts = coefficient_row_counts.new_zeros(
        coefficient_row_counts.shape
    ).scatter_reduce_(
        0,
        template_documents,
        template_generator_counts,
        reduce="amax",
    )
    maximum_template_block_counts = coefficient_row_counts.new_zeros(
        coefficient_row_counts.shape
    ).scatter_reduce_(
        0,
        template_documents,
        template_block_counts,
        reduce="amax",
    )
    maximum_template_leaf_counts = coefficient_row_counts.new_zeros(
        coefficient_row_counts.shape
    ).scatter_reduce_(
        0,
        template_documents,
        template_leaf_counts,
        reduce="amax",
    )
    unrank_coordinate_rank = (
        coefficient_layout.row_index.emissions.coordinate_extents.shape[1]
    )
    source_coordinate_rank = run_leaf_shapes.shape[1]

    row_unrank_storage_positions = coefficient_row_counts * int_bytes
    row_unrank_document_ids = coefficient_row_counts * int_bytes
    row_unrank_run_indices = coefficient_row_counts * int_bytes
    row_unrank_emission_positions = coefficient_row_counts * int_bytes
    row_unrank_root_positions = coefficient_row_counts * int_bytes
    row_unrank_local_node_positions = coefficient_row_counts * int_bytes
    row_unrank_within_node_positions = coefficient_row_counts * int_bytes
    row_unrank_stages = coefficient_row_counts * int_bytes
    row_unrank_generator_positions = coefficient_row_counts * int_bytes
    row_unrank_generator_rows = coefficient_row_counts * int_bytes
    row_unrank_run_positions = coefficient_row_counts * int_bytes
    row_unrank_repeat_positions = coefficient_row_counts * int_bytes
    row_unrank_axis_positions = (
        coefficient_row_counts * unrank_coordinate_rank * int_bytes
    )
    row_unrank_coordinates = (
        coefficient_row_counts * unrank_coordinate_rank * int_bytes
    )
    row_unrank_coordinate_widths = (
        coefficient_row_counts * unrank_coordinate_rank * int_bytes
    )
    retained_row_unrank = (
        row_unrank_storage_positions
        + row_unrank_document_ids
        + row_unrank_run_indices
        + row_unrank_emission_positions
        + row_unrank_root_positions
        + row_unrank_local_node_positions
        + row_unrank_within_node_positions
        + row_unrank_stages
        + row_unrank_generator_positions
        + row_unrank_generator_rows
        + row_unrank_run_positions
        + row_unrank_repeat_positions
        + row_unrank_axis_positions
        + row_unrank_coordinates
        + row_unrank_coordinate_widths
    )
    unrank_coordinate_extents = (
        coefficient_row_counts * unrank_coordinate_rank * int_bytes
    )
    unrank_run_rows = coefficient_row_counts * int_bytes
    unrank_rows_per_root = coefficient_row_counts * int_bytes
    unrank_emission_rows = coefficient_row_counts * int_bytes
    unrank_local_emission_rows = coefficient_row_counts * int_bytes
    unrank_row_factors = coefficient_row_counts * int_bytes
    unrank_coordinate_columns = (
        coefficient_row_counts * unrank_coordinate_rank * int_bytes
    )
    unrank_packed_axis_positions = (
        coefficient_row_counts * unrank_coordinate_rank * int_bytes
    )
    unrank_remaining_ordinals = coefficient_row_counts * int_bytes
    row_unrank_peak = (
        retained_row_unrank
        + unrank_run_rows
        + unrank_rows_per_root
        + unrank_emission_rows
        + unrank_local_emission_rows
        + unrank_row_factors
        + unrank_coordinate_extents
        + unrank_coordinate_columns
        + unrank_packed_axis_positions
        + unrank_remaining_ordinals
    )

    generator_key_rows = coefficient_row_counts * 2 * int_bytes
    generator_unique_sort_keys = coefficient_row_counts * 2 * int_bytes
    generator_unique_sort_positions = coefficient_row_counts * int_bytes
    unique_generator_keys = document_generator_counts * 2 * int_bytes
    request_generator_positions = coefficient_row_counts * int_bytes
    generator_unique_peak = (
        retained_row_unrank
        + generator_key_rows
        + generator_unique_sort_keys
        + generator_unique_sort_positions
        + unique_generator_keys
        + request_generator_positions
    )

    generator_documents = document_generator_counts * int_bytes
    generator_leaf_shapes = (
        document_generator_counts * source_coordinate_rank * int_bytes
    )
    generator_leaf_counts = document_generator_counts * int_bytes
    generator_leaf_offsets = document_generator_counts * int_bytes
    generator_leaf_offset_endpoints = torch.full_like(
        coefficient_row_counts,
        int_bytes,
    )
    generator_roots = document_generator_counts * int_bytes
    generator_templates = document_generator_counts * int_bytes
    generator_order = document_generator_counts * int_bytes
    ordered_generator_templates = document_generator_counts * int_bytes
    active_templates = document_template_counts * int_bytes
    active_template_generator_counts = document_template_counts * int_bytes
    active_template_generator_offsets = document_template_counts * int_bytes
    active_template_offset_endpoints = torch.full_like(
        coefficient_row_counts,
        int_bytes,
    )
    request_templates = coefficient_row_counts * int_bytes
    request_order = coefficient_row_counts * int_bytes
    ordered_request_templates = coefficient_row_counts * int_bytes
    template_request_begins = document_template_counts * int_bytes
    template_request_limits = document_template_counts * int_bytes
    active_template_spans_device = document_template_counts * 5 * int_bytes
    active_template_spans_host = document_template_counts * 5 * int_bytes
    sort_workspace = torch.maximum(
        document_generator_counts,
        coefficient_row_counts,
    ) * int_bytes
    batch_request_generator_positions = coefficient_row_counts * int_bytes
    batch_request_slot_positions = coefficient_row_counts * int_bytes
    batch_request_frequency_positions = coefficient_row_counts * int_bytes
    completed_value_plan = (
        unique_generator_keys
        + generator_documents
        + generator_roots
        + generator_leaf_offsets
        + generator_leaf_offset_endpoints
        + generator_order
        + request_order
        + batch_request_generator_positions
        + batch_request_slot_positions
        + batch_request_frequency_positions
    )
    value_plan_peak = (
        retained_row_unrank
        + unique_generator_keys
        + request_generator_positions
        + generator_documents
        + generator_leaf_shapes
        + generator_leaf_counts
        + generator_leaf_offsets
        + generator_leaf_offset_endpoints
        + generator_roots
        + generator_templates
        + generator_order
        + ordered_generator_templates
        + active_templates
        + active_template_generator_counts
        + active_template_generator_offsets
        + active_template_offset_endpoints
        + request_templates
        + request_order
        + ordered_request_templates
        + template_request_begins
        + template_request_limits
        + active_template_spans_device
        + active_template_spans_host
        + sort_workspace
        + batch_request_generator_positions
        + batch_request_slot_positions
        + batch_request_frequency_positions
    )
    request_compiler_peak = torch.maximum(
        row_unrank_peak,
        torch.maximum(generator_unique_peak, value_plan_peak),
    )

    retained_value_request = (
        coefficient_row_counts * int_bytes + completed_value_plan
    )
    requested_block_ordinals = document_source_block_counts * int_bytes
    requested_block_documents = document_source_block_counts * int_bytes
    generator_leaf_count_rows = document_generator_counts * int_bytes
    generator_document_positions = document_generator_counts * int_bytes
    active_document_positions = torch.full_like(
        coefficient_row_counts,
        int_bytes,
    )
    document_block_counts = torch.full_like(
        coefficient_row_counts,
        int_bytes,
    )
    request_block_offset_endpoints = torch.full_like(
        coefficient_row_counts,
        2 * int_bytes,
    )
    template_leaf_positions = maximum_template_block_counts * int_bytes
    local_leaf_coordinates = (
        maximum_template_leaf_counts * source_coordinate_rank * int_bytes
    )
    source_leaf_coordinates = (
        maximum_template_leaf_counts * source_coordinate_rank * int_bytes
    )
    block_origins = (
        maximum_template_generator_counts * source_coordinate_rank * int_bytes
    )
    template_coordinates = (
        maximum_template_block_counts * source_coordinate_rank * int_bytes
    )
    template_block_grid_extents = (
        maximum_template_block_counts * source_coordinate_rank * int_bytes
    )
    projected_domain_extents = torch.full_like(
        coefficient_row_counts,
        source_coordinate_rank * int_bytes,
    )
    mixed_radix_block_ordinals = maximum_template_block_counts * int_bytes
    source_domain_ordinals = document_source_cell_counts * int_bytes
    terminal_boundary_mask = document_source_cell_counts * bool_bytes
    document_value_counts = torch.full_like(
        coefficient_row_counts,
        int_bytes,
    )
    geometry_document_offset_endpoints = torch.full_like(
        coefficient_row_counts,
        2 * int_bytes,
    )
    projected_runtime_scalar_counts = torch.full_like(
        coefficient_row_counts,
        int_bytes,
    )
    retained_request_relations = (
        retained_value_request
        + requested_block_documents
        + active_document_positions
        + request_block_offset_endpoints
        + projected_domain_extents
        + geometry_document_offset_endpoints
        + projected_runtime_scalar_counts
        + source_domain_ordinals
        + terminal_boundary_mask
    )
    source_block_compiler_peak = (
        retained_value_request
        + requested_block_ordinals
        + requested_block_documents
        + generator_leaf_count_rows
        + generator_document_positions
        + active_document_positions
        + document_block_counts
        + request_block_offset_endpoints
        + template_leaf_positions
        + local_leaf_coordinates
        + source_leaf_coordinates
        + block_origins
        + template_coordinates
        + template_block_grid_extents
        + projected_domain_extents
        + mixed_radix_block_ordinals
        + source_domain_ordinals
        + terminal_boundary_mask
        + document_value_counts
        + geometry_document_offset_endpoints
        + projected_runtime_scalar_counts
    )
    pinned_sampled_fields = sampled_scalar_counts * float_bytes
    device_sampled_fields = sampled_scalar_counts * float_bytes
    request_source_values = coefficient_scalar_counts * float_bytes
    boundary_values = coefficient_scalar_counts * float_bytes
    phase_values = coefficient_row_counts * float_bytes
    modulations = coefficient_row_counts * complex_bytes

    spectral_inputs = coefficient_scalar_counts * complex_bytes
    spectral_partitions = coefficient_scalar_counts * complex_bytes
    spectral_branch_outputs = coefficient_scalar_counts * complex_bytes
    spectral_child_operands = coefficient_scalar_counts * complex_bytes
    spectral_butterfly_outputs = coefficient_scalar_counts * complex_bytes
    spectral_results = coefficient_scalar_counts * complex_bytes
    analysis_peak = (
        pinned_sampled_fields
        + device_sampled_fields
        + request_source_values
        + boundary_values
        + phase_values
        + modulations
        + spectral_inputs
        + spectral_partitions
        + spectral_branch_outputs
        + spectral_child_operands
        + spectral_butterfly_outputs
        + spectral_results
    )

    pyramid_inputs = coefficient_scalar_counts * complex_bytes
    pyramid_leaf_positions = maximum_template_block_counts * int_bytes
    gathered_pyramid_leaves = coefficient_scalar_counts * complex_bytes
    retained_pyramid_partitions = coefficient_scalar_counts * complex_bytes
    pyramid_branch_outputs = coefficient_scalar_counts * complex_bytes
    pyramid_child_operands = coefficient_scalar_counts * complex_bytes
    pyramid_butterfly_outputs = coefficient_scalar_counts * complex_bytes
    concatenated_pyramid_slots = coefficient_scalar_counts * complex_bytes
    request_order_results = coefficient_scalar_counts * complex_bytes
    pyramid_execution = (
        pyramid_inputs
        + pyramid_leaf_positions
        + gathered_pyramid_leaves
        + retained_pyramid_partitions
        + pyramid_branch_outputs
        + pyramid_child_operands
        + pyramid_butterfly_outputs
        + concatenated_pyramid_slots
        + request_order_results
    )
    fixed_block_pyramid_peak = (
        pinned_sampled_fields
        + device_sampled_fields
        + request_source_values
        + boundary_values
        + pyramid_execution
    )
    return FiniteProductBytePhases(
        value_compiler=request_compiler_peak,
        retained_value_request=retained_value_request,
        pyramid_execution=pyramid_execution,
        fixed_block_compiler=source_block_compiler_peak,
        retained_fixed_block_request=retained_request_relations,
        fixed_block_execution=(
            torch.maximum(analysis_peak, fixed_block_pyramid_peak)
            + retained_request_relations
        ),
    )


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


def _row_index(
    compact: FiniteProductStructure,
    document_row_counts: list[int],
    device: torch.device,
) -> _RowIndex:
    """Compile monotone run/emission intervals and packed axis gathers."""

    document_row_origins = []
    document_row_origin = 0
    for row_count in document_row_counts:
        document_row_origins.append(document_row_origin)
        document_row_origin += row_count

    run_row_origins = []
    run_row_ends = []
    run_documents = []
    run_positions = []
    run_generator_origins = []
    run_root_span_origins = []
    run_root_span_strides = []
    run_rows_per_root = []
    run_node_address_origins = []
    run_nodes_per_root = []
    run_emission_row_origins = []
    emission_row_origins = [0] * len(compact.emissions)
    emission_row_ends = [0] * len(compact.emissions)
    emission_row_origin = 0
    for document, groups in enumerate(compact.document_groups):
        for run_position, group in enumerate(groups):
            row_origin = (
                document_row_origins[document] + group.complete_row_origin
            )
            run_row_origins.append(row_origin)
            run_row_ends.append(
                row_origin + group.repeat_count * group.row_count_per_root
            )
            run_documents.append(document)
            run_positions.append(run_position)
            run_generator_origins.append(group.generator_origin)
            run_root_span_origins.append(group.root_span_origin)
            run_root_span_strides.append(group.root_span_stride)
            run_rows_per_root.append(group.row_count_per_root)
            run_node_address_origins.append(group.node_address_origin)
            run_nodes_per_root.append(group.node_count_per_root)
            run_emission_row_origins.append(emission_row_origin)
            for emission_position in range(
                group.emission_begin, group.emission_limit
            ):
                emission = compact.emissions[emission_position]
                origin = emission_row_origin + emission.generator_row_origin
                emission_row_origins[emission_position] = origin
                emission_row_ends[emission_position] = origin + (
                    math.prod(
                        axis.shape[0] for axis in emission.coordinate_axes
                    )
                    * emission.within_node_row_count
                )
            emission_row_origin += group.row_count_per_root

    coordinate_parts = []
    address_parts = []
    step_parts = []
    axis_value_offsets = []
    coordinate_extents = []
    axis_value_offset = 0
    for emission in compact.emissions:
        local_offsets = []
        local_extents = []
        for coordinate_axis, address_axis, address_step in zip(
            emission.coordinate_axes,
            emission.address_axes,
            emission.address_axis_steps,
            strict=True,
        ):
            local_offsets.append(axis_value_offset)
            extent = coordinate_axis.shape[0]
            local_extents.append(extent)
            axis_value_offset += extent
            coordinate_parts.append(coordinate_axis)
            address_parts.append(address_axis)
            step_parts.append(address_step)
        axis_value_offsets.append(local_offsets)
        coordinate_extents.append(local_extents)

    maximum_within_width = max(
        emission.within_node_address_extents.shape[0]
        for emission in compact.emissions
    )
    within_extents = torch.stack(
        tuple(
            torch.cat(
                (
                    emission.within_node_address_extents,
                    emission.within_node_address_extents.new_ones(
                        maximum_within_width
                        - emission.within_node_address_extents.shape[0]
                    ),
                )
            )
            for emission in compact.emissions
        )
    )
    integers = dict(dtype=torch.int64, device=device)
    return _RowIndex(
        row_count=document_row_origin,
        runs=_RunIndex(
            row_origins=torch.tensor(run_row_origins, **integers),
            row_ends=torch.tensor(run_row_ends, **integers),
            document_ids=torch.tensor(run_documents, **integers),
            positions=torch.tensor(run_positions, **integers),
            generator_origins=torch.tensor(run_generator_origins, **integers),
            root_span_origins=torch.tensor(run_root_span_origins, **integers),
            root_span_strides=torch.tensor(run_root_span_strides, **integers),
            rows_per_root=torch.tensor(run_rows_per_root, **integers),
            node_address_origins=torch.tensor(
                run_node_address_origins, **integers
            ),
            nodes_per_root=torch.tensor(run_nodes_per_root, **integers),
            emission_row_origins=torch.tensor(
                run_emission_row_origins, **integers
            ),
        ),
        emissions=_EmissionIndex(
            row_origins=torch.tensor(emission_row_origins, **integers),
            row_ends=torch.tensor(emission_row_ends, **integers),
            node_address_origins=torch.tensor(
                tuple(
                    emission.node_address_origin
                    for emission in compact.emissions
                ),
                **integers,
            ),
            stages=torch.tensor(
                tuple(emission.stage for emission in compact.emissions),
                **integers,
            ),
            row_factors=torch.tensor(
                tuple(
                    emission.within_node_row_count
                    for emission in compact.emissions
                ),
                **integers,
            ),
            axis_digit_counts=torch.stack(
                tuple(
                    emission.axis_digit_counts
                    for emission in compact.emissions
                )
            ),
            coordinate_extents=torch.tensor(coordinate_extents, **integers),
            axis_value_offsets=torch.tensor(axis_value_offsets, **integers),
            coordinate_values=torch.cat(tuple(coordinate_parts)),
            address_values=torch.cat(tuple(address_parts)),
            address_steps=torch.cat(tuple(step_parts)),
            node_addresses=torch.stack(
                tuple(emission.node_address for emission in compact.emissions)
            ),
            node_ordinal_columns=torch.tensor(
                tuple(
                    emission.node_ordinal_address_column
                    for emission in compact.emissions
                ),
                **integers,
            ),
            coordinate_address_columns=torch.tensor(
                tuple(
                    emission.coordinate_address_columns
                    for emission in compact.emissions
                ),
                **integers,
            ),
            within_address_columns=torch.tensor(
                tuple(
                    emission.within_node_address_column
                    for emission in compact.emissions
                ),
                **integers,
            ),
            within_widths=torch.tensor(
                tuple(
                    emission.within_node_address_extents.shape[0]
                    for emission in compact.emissions
                ),
                **integers,
            ),
            within_extents=within_extents,
        ),
    )


def _value_index(
    compact: FiniteProductStructure,
    device: torch.device,
) -> FiniteProductValueIndex:
    """Retain run placement and one copy of each exact pyramid template."""

    groups = tuple(
        group
        for document_groups in compact.document_groups
        for group in document_groups
    )
    pyramids_by_position = {
        group.pyramid_template_position: group.pyramid
        for group in groups
    }
    integers = dict(dtype=torch.int64, device=device)
    return FiniteProductValueIndex(
        run_document_ids=torch.tensor(
            tuple(group.document_position for group in groups), **integers
        ),
        run_root_span_origins=torch.tensor(
            tuple(group.root_span_origin for group in groups), **integers
        ),
        run_root_span_strides=torch.tensor(
            tuple(group.root_span_stride for group in groups), **integers
        ),
        run_leaf_shapes=torch.tensor(
            tuple(
                tuple(axis.shape[0] for axis in group.pyramid.source_leaf_axes)
                for group in groups
            ),
            **integers,
        ),
        run_template_positions=torch.tensor(
            tuple(group.pyramid_template_position for group in groups),
            **integers,
        ),
        pyramids=tuple(
            pyramids_by_position[position]
            for position in range(len(pyramids_by_position))
        ),
    )


def compile_compact_finite_product_emission_layout(
    compact: FiniteProductStructure,
    geometry: TaskBasisGeometryLayout,
    runtime_scalar_counts: torch.Tensor,
) -> CompactFiniteProductLayout:
    """Pack template emissions as algebraically repeated race segments."""

    device = runtime_scalar_counts.device
    document_count = runtime_scalar_counts.shape[0]
    groups = tuple(
        group
        for document_groups in compact.document_groups
        for group in document_groups
    )
    emissions = compact.emissions
    node_count_values = tuple(
        math.prod(axis.shape[0] for axis in emission.coordinate_axes)
        for emission in emissions
    )
    emission_row_count_values = tuple(
        node_count * emission.within_node_row_count
        for node_count, emission in zip(
            node_count_values,
            emissions,
            strict=True,
        )
    )
    document_row_count_values = [0] * document_count
    mandatory_row_count_values = [0] * document_count
    for group in groups:
        document_row_count_values[group.document_position] += (
            group.repeat_count * group.row_count_per_root
        )
        mandatory_row_count_values[group.document_position] += (
            group.repeat_count
            * sum(
                emission_row_count_values[emission_position]
                for emission_position in range(
                    group.emission_begin, group.emission_limit
                )
                if emissions[emission_position].stage == 0
            )
        )
    document_row_counts = torch.tensor(
        document_row_count_values,
        dtype=torch.int64,
        device=device,
    )
    mandatory_row_counts = torch.tensor(
        mandatory_row_count_values,
        dtype=torch.int64,
        device=device,
    )
    document_row_offsets = exclusive_prefix_offsets(document_row_counts)
    block_counts: list[int] = []
    block_documents: list[int] = []
    block_complete_origins: list[int] = []
    block_stages: list[int] = []
    block_repeat_counts: list[int] = []
    block_repeat_strides: list[int] = []
    document_maximum_refinement_stage_values = [0] * document_count
    for group in groups:
        for emission_position in range(
            group.emission_begin, group.emission_limit
        ):
            emission = emissions[emission_position]
            row_count = emission_row_count_values[emission_position]
            if row_count > 0:
                document_maximum_refinement_stage_values[
                    group.document_position
                ] = max(
                    document_maximum_refinement_stage_values[
                        group.document_position
                    ],
                    emission.stage,
                )
            origin = 0
            for bit in range(max(row_count.bit_length() - 1, 0), -1, -1):
                count = 1 << bit
                if row_count & count:
                    block_counts.append(count)
                    block_documents.append(group.document_position)
                    block_complete_origins.append(
                        group.complete_row_origin
                        + emission.generator_row_origin
                        + origin
                    )
                    block_stages.append(emission.stage)
                    block_repeat_counts.append(group.repeat_count)
                    block_repeat_strides.append(group.row_count_per_root)
                    origin += count
    block_documents_tensor = torch.tensor(
        block_documents, dtype=torch.int64, device=device
    )
    return CompactFiniteProductLayout(
        geometry=geometry,
        runtime_scalar_counts=runtime_scalar_counts,
        document_row_offsets=document_row_offsets,
        mandatory_row_counts=mandatory_row_counts,
        blocks=PackedCompactCoefficientRowBlocks(
            document_offsets=exclusive_prefix_offsets(torch.bincount(
                block_documents_tensor, minlength=document_count
            )),
            document_row_counts=document_row_counts,
            document_ids=block_documents_tensor,
            row_counts=torch.tensor(
                block_counts,
                dtype=torch.int64,
                device=device,
            ),
            complete_row_origins=torch.tensor(
                block_complete_origins,
                dtype=torch.int64,
                device=device,
            ),
            refinement_stages=torch.tensor(
                block_stages,
                dtype=torch.int64,
                device=device,
            ),
            repeat_counts=torch.tensor(
                block_repeat_counts,
                dtype=torch.int64,
                device=device,
            ),
            repeat_strides=torch.tensor(
                block_repeat_strides,
                dtype=torch.int64,
                device=device,
            ),
            document_maximum_refinement_stages=torch.tensor(
                document_maximum_refinement_stage_values,
                dtype=torch.int64,
                device=device,
            ),
        ),
        row_index=_row_index(
            compact,
            document_row_count_values,
            device,
        ),
        value_index=_value_index(compact, device),
    )


def finite_product_chirplet_functional_from_mapping(
    values: Mapping[str, object],
    *,
    rank: int,
    scope: str,
) -> FiniteProductChirpletFunctional:
    """Resolve the one admitted finite-product functional configuration."""

    match values:
        case {
            "block_extents": list() as block_extents,
            "chirp_rates_cycles_per_block": list() as chirp_rates,
            "boundary_law": (
                "periodic_block_zero_extended_terminal_v1" as boundary_law
            ),
            "support_rms_law": (
                "document_coefficient_row_l2_rms_v1" as support_rms_law
            ),
            **remaining,
        } if not remaining:
            pass
        case unsupported:
            raise TypeError(
                f"unsupported {scope} configuration {unsupported!r}"
            )
    extents = tuple(
        literal_integer(value, f"{scope} block extent")
        for value in block_extents
    )
    rates = tuple(
        literal_real(value, f"{scope} chirp rate") for value in chirp_rates
    )
    match len(extents), len(rates):
        case retained_extent_rank, retained_rate_rank if (
            retained_extent_rank == rank and retained_rate_rank == rank
        ):
            return FiniteProductChirpletFunctional(
                extents,
                rates,
                boundary_law,
                support_rms_law,
            )
        case malformed:
            raise TypeError(
                f"{scope} block extents and chirp rates must both have "
                f"rank {rank}: {malformed!r}"
            )


def finite_product_chirplet_coefficient_row_boundary(
    rows: PackedBasisRowLayout,
) -> PackedCoefficientRowBoundary:
    """Declare the source-owned single finite-product population coordinate.

    Motion and pulse echo each select their own population table before this
    shared reduction.  Their common literal coordinate ``(0, 0)`` therefore
    does not merge their populations or infer a source from graph stage.
    """

    zeros = rows.addresses.new_zeros(rows.addresses.shape[0])
    return PackedCoefficientRowBoundary(
        statistical_coordinates=PackedCoefficientRowStatisticalCoordinates(
            statistical_class_ids=zeros,
            resolution_band_ids=zeros,
        ),
        scale_covariant_factors=torch.ones_like(zeros, dtype=torch.float64),
    )


def _finite_product_synthesis_geometry(
    block_extents: torch.Tensor,
    temporal_axis_count: int,
    additional_synthesis_geometry: PackedGeometryPayloadRows,
) -> PackedGeometryPayloadRows:
    """Prepend decoded domain/block operands; chirp remains a row coordinate."""

    document_count = additional_synthesis_geometry.document_offsets.shape[0] - 1
    rank = block_extents.shape[0]
    row_width = 4
    headers = torch.zeros(
        document_count,
        1,
        row_width,
        dtype=torch.int64,
        device=block_extents.device,
    )
    headers[:, 0, 0] = FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD
    headers[:, 0, 1] = PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY
    headers[:, 0, 2] = rank
    headers[:, 0, 3] = temporal_axis_count
    axes = torch.zeros(
        document_count,
        rank,
        row_width,
        dtype=torch.int64,
        device=block_extents.device,
    )
    axes[:, :, 0] = FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD
    axes[:, :, 1] = torch.arange(
        rank,
        dtype=torch.int64,
        device=block_extents.device,
    )[None]
    axes[:, :, 2] = block_extents[None]
    functional = torch.cat((headers, axes), dim=1)
    return concatenate_geometry_payload_rows(
        (
            PackedGeometryPayloadRows(
                values=functional.reshape(-1, row_width),
                document_offsets=torch.arange(
                    0,
                    document_count * (rank + 1) + 1,
                    rank + 1,
                    dtype=torch.int64,
                    device=block_extents.device,
                ),
            ),
            additional_synthesis_geometry,
        )
    )


def _finite_product_roots(
    geometry: PackedSampledFieldGeometry,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor,
    temporal_axis_count: int,
    temporal_root_block_extents: torch.Tensor,
) -> PackedFiniteProductRootGeometry:
    """Author root spans without lowering their complete block products."""

    grid_extents = torch.div(
        geometry.domain_extents + block_extents[None] - 1,
        block_extents[None],
        rounding_mode="floor",
    )
    key_parts: list[torch.Tensor] = []
    root_coordinate_parts: list[torch.Tensor] = []
    root_ordinal_parts: list[torch.Tensor] = []
    root_document_parts: list[torch.Tensor] = []
    root_counts: list[int] = []
    root_extent_parts: list[torch.Tensor] = []
    document_count = geometry.document_offsets.shape[0] - 1
    for document in range(document_count):
        local_grid = grid_extents[document]
        match temporal_axis_count:
            case 0:
                root_count = 1
                root_keys = local_grid.new_empty((1, 0))
                root_coordinates = local_grid.new_empty((1, 0))
                root_extents = local_grid
            case _:
                temporal_grid = local_grid[:temporal_axis_count]
                buffered_temporal_extents = torch.minimum(
                    temporal_root_block_extents,
                    temporal_grid,
                )
                root_grid = torch.div(
                    temporal_grid + buffered_temporal_extents - 1,
                    buffered_temporal_extents,
                    rounding_mode="floor",
                )
                root_count = int(torch.prod(root_grid))
                root_coordinates = mixed_radix_coordinates(
                    torch.arange(
                        root_count,
                        dtype=torch.int64,
                        device=root_grid.device,
                    ),
                    root_grid,
                )
                root_keys = torch.minimum(
                    (
                        (root_coordinates + 1)
                        * buffered_temporal_extents
                        * block_extents[:temporal_axis_count]
                    ),
                    geometry.domain_extents[
                        document,
                        :temporal_axis_count,
                    ],
                )
                root_extents = torch.cat(
                    (
                        buffered_temporal_extents,
                        local_grid[temporal_axis_count:],
                    )
                )
        root_ordinals = torch.arange(
            root_count,
            dtype=torch.int64,
            device=geometry.domain_extents.device,
        )
        key_parts.append(root_keys.reshape(-1))
        root_coordinate_parts.append(root_coordinates)
        root_ordinal_parts.append(root_ordinals)
        root_document_parts.append(torch.full_like(root_ordinals, document))
        root_counts.append(root_count)
        root_extent_parts.append(root_extents)
    root_count_tensor = torch.tensor(
        root_counts,
        dtype=torch.int64,
        device=geometry.domain_extents.device,
    )
    temporal_keys = torch.cat(key_parts)
    total_root_count = sum(root_counts)
    match temporal_axis_count:
        case 0:
            key_offsets = root_count_tensor.new_zeros(total_root_count + 1)
        case _:
            key_offsets = torch.arange(
                0,
                total_root_count * temporal_axis_count + 1,
                temporal_axis_count,
                dtype=torch.int64,
                device=geometry.domain_extents.device,
            )
    return PackedFiniteProductRootGeometry(
        root_spans=PackedCausalRootSpans(
            temporal_precedence_key_values=temporal_keys,
            temporal_precedence_key_offsets=key_offsets,
            source_root_ordinals=torch.cat(root_ordinal_parts),
            document_ids=torch.cat(root_document_parts),
            document_offsets=exclusive_prefix_offsets(root_count_tensor),
        ),
        placement=FiniteProductRootPlacement(
            root_temporal_coordinates=torch.cat(root_coordinate_parts),
            document_block_grid_extents=grid_extents,
            document_root_block_extents=torch.stack(root_extent_parts),
            document_chirp_rates_q16=chirp_rates_q16,
        ),
    )


def _axis_geometry(
    geometry: PackedSampledFieldGeometry,
    root_extents: torch.Tensor,
    axis_digit_counts: tuple[torch.Tensor, ...],
    spacing_numerators: torch.Tensor,
    spacing_denominators: torch.Tensor,
) -> PackedGeometryPayloadRows:
    document_count, rank = geometry.domain_extents.shape
    parts: list[torch.Tensor] = []
    for document in range(document_count):
        axis_ordinals = torch.arange(
            rank,
            dtype=torch.int64,
            device=geometry.domain_extents.device,
        )
        parts.append(
            stacked_axis_records(
                (
                    axis_ordinals,
                    geometry.domain_extents[document],
                    root_extents[document],
                    torch.zeros_like(axis_ordinals),
                    torch.ones_like(axis_ordinals),
                    spacing_numerators[document],
                    spacing_denominators[document],
                    torch.full_like(
                        axis_ordinals,
                        PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY,
                    ),
                    axis_digit_counts[document],
                )
            )
        )
    return PackedGeometryPayloadRows(
        values=torch.cat(parts),
        document_offsets=torch.arange(
            0,
            document_count * rank + 1,
            rank,
            dtype=torch.int64,
            device=geometry.domain_extents.device,
        ),
    )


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
            block_extents,
            chirp_rates_cycles_per_block,
            "periodic_block_zero_extended_terminal_v1",
            "document_coefficient_row_l2_rms_v1",
        ):
            pass
        case unsupported:
            raise TypeError(
                f"unsupported finite-product functional {unsupported!r}"
            )
    geometry_device = field_geometry.domain_extents.device
    extents = torch.tensor(
        block_extents,
        dtype=torch.int64,
        device=geometry_device,
    )
    rates = torch.round(
        torch.tensor(
            chirp_rates_cycles_per_block,
            dtype=torch.float32,
            device=geometry_device,
        )
        * CHIRP_RATE_Q16_DENOMINATOR
    ).to(torch.int64)
    document_count = field_geometry.document_offsets.shape[0] - 1
    rates = rates[None].expand(document_count, -1)
    root_block_extents = torch.tensor(
        temporal_root_block_extents,
        dtype=torch.int64,
        device=geometry_device,
    )
    roots = _finite_product_roots(
        field_geometry,
        extents,
        rates,
        temporal_axis_count,
        root_block_extents,
    )
    root_extents = roots.placement.document_root_block_extents
    schedules = []
    event_parts: list[torch.Tensor] = []
    event_counts: list[int] = []
    stage_counts: list[int] = []
    digit_counts: list[torch.Tensor] = []
    for document in range(document_count):
        schedule = dyadic_product_schedule(
            root_extents[document],
            temporal_axis_count,
        )
        schedules.append(schedule)
        events = refinement_schedule_event_rows(schedule)
        event_parts.append(events)
        event_counts.append(events.shape[0])
        stage_counts.append(schedule.stage_event_offsets.shape[0] - 1)
        digit_counts.append(
            torch.bincount(
                schedule.stage_event_axis_ids,
                minlength=field_geometry.domain_extents.shape[1],
            )
        )
    structure = compile_compact_finite_product_chirplet_structure(
        field_geometry,
        roots,
        extents,
        tuple(schedules),
        temporal_axis_count,
    )
    geometry = TaskBasisGeometryLayout(
        temporal_axis_counts=torch.full(
            (document_count,), temporal_axis_count,
            dtype=torch.int64, device=geometry_device,
        ),
        axis_geometry=_axis_geometry(
            field_geometry, root_extents, tuple(digit_counts),
            axis_spacing_numerators, axis_spacing_denominators,
        ),
        refinement_stage_counts=torch.tensor(
            stage_counts, dtype=torch.int64, device=geometry_device,
        ),
        refinement_schedule=PackedGeometryPayloadRows(
            values=torch.cat(event_parts),
            document_offsets=exclusive_prefix_offsets(torch.tensor(
                event_counts, dtype=torch.int64, device=geometry_device,
            )),
        ),
        source_geometry=_finite_product_synthesis_geometry(
            extents, temporal_axis_count, additional_synthesis_geometry,
        ),
        descriptor_width=descriptor_width,
    )
    return FiniteProductPlan(
        analysis_plan=structure,
        coefficient_layout=compile_compact_finite_product_emission_layout(
            structure,
            geometry,
            field_geometry.runtime_scalar_counts * 2,
        ),
    )


def _row_columns(
    layout: CompactFiniteProductLayout,
    storage_positions: torch.Tensor,
) -> tuple[FiniteProductRowUnrank, torch.Tensor]:
    """Unrank rows and lower their exact shared address columns once."""

    unranked = unrank_finite_product_rows(layout, storage_positions)
    row_index = layout.row_index
    emission_positions = unranked.emission_positions
    emission_index = row_index.emissions
    addresses = emission_index.node_addresses.index_select(
        0, emission_positions
    ).clone()
    node_columns = emission_index.node_ordinal_columns.index_select(
        0, emission_positions
    )
    node_column_positions = node_columns.clamp_min(0)[:, None]
    node_deltas = (
        row_index.runs.node_address_origins.index_select(
            0, unranked.run_indices
        )
        + unranked.coefficient_values.repeat_positions
        * row_index.runs.nodes_per_root.index_select(
            0, unranked.run_indices
        )
        + emission_index.node_address_origins.index_select(
            0, emission_positions
        )
        + unranked.local_node_positions
    )
    addresses.scatter_add_(
        1,
        node_column_positions,
        torch.where(
            node_columns.ge(0), node_deltas, torch.zeros_like(node_deltas)
        )[:, None],
    )

    axis_offsets = emission_index.axis_value_offsets.index_select(
        0, emission_positions
    )
    packed_axis_positions = axis_offsets + unranked.axis_positions
    address_values = emission_index.address_values.index_select(
        0, packed_axis_positions.reshape(-1)
    ).reshape_as(packed_axis_positions)
    address_steps = emission_index.address_steps.index_select(
        0, packed_axis_positions.reshape(-1)
    ).reshape_as(packed_axis_positions)
    coordinate_columns = (
        emission_index.coordinate_address_columns.index_select(
            0, emission_positions
        )
    )
    coordinate_column_positions = coordinate_columns.clamp_min(0)
    previous_coordinate_values = addresses.gather(
        1, coordinate_column_positions
    )
    desired_coordinate_values = (
        address_values
        + unranked.coefficient_values.repeat_positions[:, None] * address_steps
    )
    addresses.scatter_add_(
        1,
        coordinate_column_positions,
        torch.where(
            coordinate_columns.ge(0),
            desired_coordinate_values - previous_coordinate_values,
            torch.zeros_like(desired_coordinate_values),
        ),
    )

    within_width = emission_index.within_extents.shape[1]
    if within_width > 0:
        within_axes = torch.arange(
            within_width,
            dtype=torch.int64,
            device=storage_positions.device,
        )[None]
        within_extents = emission_index.within_extents.index_select(
            0, emission_positions
        )
        within_positions = mixed_radix_coordinates(
            unranked.within_node_positions,
            within_extents,
        )
        within_columns = (
            emission_index.within_address_columns.index_select(
                0, emission_positions
            )[:, None]
            + within_axes
        ).clamp(0, addresses.shape[1] - 1)
        within_present = within_axes.lt(
            emission_index.within_widths.index_select(
                0, emission_positions
            )[:, None]
        )
        previous_within_values = addresses.gather(1, within_columns)
        addresses.scatter_add_(
            1,
            within_columns,
            torch.where(
                within_present,
                within_positions - previous_within_values,
                torch.zeros_like(within_positions),
            ),
        )
    return unranked, addresses


def _explicit_rows(
    layout: CompactFiniteProductLayout,
) -> ExplicitCoefficientDocumentLayout:
    """Expand canonical identities only for the explicit layout consumer."""

    storage_positions = torch.arange(
        layout.row_index.row_count,
        dtype=torch.int64,
        device=layout.document_row_offsets.device,
    )
    unranked, addresses = _row_columns(layout, storage_positions)
    coordinates = unranked.refinement_coordinates
    rank = coordinates.shape[1]
    return ExplicitCoefficientDocumentLayout(
        addresses=addresses,
        refinement_coordinate_values=coordinates.reshape(-1),
        refinement_coordinate_offsets=torch.arange(
            0,
            coordinates.numel() + 1,
            rank,
            dtype=torch.int64,
            device=storage_positions.device,
        ),
        root_span_positions=unranked.root_span_positions,
        refinement_stages=unranked.refinement_stages,
        document_offsets=layout.document_row_offsets,
        runtime_scalar_counts=layout.runtime_scalar_counts,
        address_column_counts=torch.full(
            (layout.runtime_scalar_counts.shape[0],),
            addresses.shape[1],
            dtype=torch.int64,
            device=storage_positions.device,
        ),
    )


def explicit_finite_product_layout(
    compact: FiniteProductStructure,
    layout: CompactFiniteProductLayout,
) -> CompleteTaskBasisDocumentLayout:
    """Expand one compact authority for decoder targets and metrics."""

    prepared = lower_declared_document_layout(
        _explicit_rows(layout),
        compact.root_spans,
        layout.geometry,
    )
    return complete_task_basis_document_layout(
        prepared,
        torch.zeros(
            prepared.rows.document_ids.shape[0],
            dtype=torch.bool,
            device=prepared.rows.addresses.device,
        ),
    )


def _compact_emission_closure_nodes(
    group: AffineGeneratorRun,
    emission: FiniteProductEmission,
    closure_roots: torch.Tensor,
    closure_stages: torch.Tensor,
    closure_coordinates: torch.Tensor,
    closure_activation_ranks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve bounded ancestor coordinates inside one Cartesian emission."""

    node_count = math.prod(axis.shape[0] for axis in emission.coordinate_axes)
    match emission.stage:
        case 0:
            roots = torch.arange(
                group.repeat_count,
                dtype=torch.int64,
                device=closure_coordinates.device,
            ) * group.root_span_stride + group.root_span_origin
            nodes = torch.arange(
                node_count,
                dtype=torch.int64,
                device=closure_coordinates.device,
            )
            root_positions = roots.repeat_interleave(node_count)
            return (
                root_positions,
                nodes.repeat(group.repeat_count),
                torch.full_like(
                    root_positions, torch.iinfo(torch.int64).max
                ),
            )
        case stage:
            root_deltas = closure_roots - group.root_span_origin
            candidate_positions = torch.nonzero(
                root_deltas.ge(0)
                & torch.remainder(root_deltas, group.root_span_stride).eq(0)
                & torch.div(
                    root_deltas,
                    group.root_span_stride,
                    rounding_mode="floor",
                ).lt(group.repeat_count)
                & closure_stages.eq(stage)
            ).flatten()
    local_coordinate_parts: list[torch.Tensor] = []
    present = torch.ones(
        candidate_positions.shape[0],
        dtype=torch.bool,
        device=closure_coordinates.device,
    )
    for axis_position, axis in enumerate(emission.coordinate_axes):
        requested_axis = closure_coordinates[:, axis_position].index_select(
            0,
            candidate_positions,
        )
        insertions = torch.searchsorted(axis, requested_axis)
        present &= insertions.lt(axis.shape[0]) & axis.index_select(
            0,
            insertions.clamp_max(axis.shape[0] - 1),
        ).eq(requested_axis)
        local_coordinate_parts.append(insertions)
    local_coordinates = torch.stack(tuple(local_coordinate_parts), dim=1)
    local_ordinals = mixed_radix_ordinals(
        local_coordinates,
        local_coordinates.new_tensor(
            tuple(axis.shape[0] for axis in emission.coordinate_axes)
        ),
    )
    root_local_nodes, inverse = torch.unique(
        torch.stack(
            (
                closure_roots.index_select(0, candidate_positions)[present],
                local_ordinals[present],
            ),
            dim=1,
        ),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    activation_ranks = torch.full(
        (root_local_nodes.shape[0],),
        torch.iinfo(torch.int64).max,
        dtype=torch.int64,
        device=closure_coordinates.device,
    )
    activation_ranks.scatter_reduce_(
        0,
        inverse,
        closure_activation_ranks.index_select(0, candidate_positions)[present],
        reduce="amin",
        include_self=True,
    )
    return root_local_nodes[:, 0], root_local_nodes[:, 1], activation_ranks


def unrank_finite_product_rows(
    coefficient_layout: CompactFiniteProductLayout,
    complete_row_storage_positions: torch.Tensor,
) -> FiniteProductRowUnrank:
    """Project stored complete rows once and unrank their canonical identities."""

    match coefficient_layout:
        case CompactFiniteProductLayout() as compact_layout:
            storage_positions = complete_row_storage_positions.to(
                dtype=torch.int64,
                device=compact_layout.document_row_offsets.device,
            )
        case unsupported:
            raise TypeError(
                f"unsupported finite-product coefficient layout {unsupported!r}"
            )
    row_index = compact_layout.row_index
    runs = row_index.runs
    emissions = row_index.emissions
    run_indices = torch.searchsorted(
        runs.row_ends, storage_positions, right=True
    )
    documents = runs.document_ids.index_select(0, run_indices)
    run_rows = storage_positions - runs.row_origins.index_select(
        0, run_indices
    )
    rows_per_root = runs.rows_per_root.index_select(0, run_indices)
    repeat_positions = torch.div(
        run_rows, rows_per_root, rounding_mode="floor"
    )
    generator_rows = torch.remainder(run_rows, rows_per_root)
    emission_rows = (
        runs.emission_row_origins.index_select(0, run_indices)
        + generator_rows
    )
    emission_positions = torch.searchsorted(
        emissions.row_ends, emission_rows, right=True
    )
    local_emission_rows = emission_rows - emissions.row_origins.index_select(
        0, emission_positions
    )
    row_factors = emissions.row_factors.index_select(0, emission_positions)
    local_node_positions = torch.div(
        local_emission_rows, row_factors, rounding_mode="floor"
    )
    within_node_positions = torch.remainder(
        local_emission_rows, row_factors
    )
    coordinate_extents = emissions.coordinate_extents.index_select(
        0, emission_positions
    )
    axis_positions = mixed_radix_coordinates(
        local_node_positions,
        coordinate_extents,
    )
    packed_axis_positions = (
        emissions.axis_value_offsets.index_select(0, emission_positions)
        + axis_positions
    )
    coordinates = emissions.coordinate_values.index_select(
        0, packed_axis_positions.reshape(-1)
    ).reshape_as(packed_axis_positions)
    return FiniteProductRowUnrank(
        storage_positions=storage_positions,
        document_ids=documents,
        run_indices=run_indices,
        emission_positions=emission_positions,
        root_span_positions=(
            repeat_positions
            * runs.root_span_strides.index_select(0, run_indices)
            + runs.root_span_origins.index_select(0, run_indices)
        ),
        local_node_positions=local_node_positions,
        within_node_positions=within_node_positions,
        axis_positions=axis_positions,
        refinement_coordinates=coordinates,
        refinement_coordinate_widths=emissions.axis_digit_counts.index_select(
            0, emission_positions
        ),
        refinement_stages=emissions.stages.index_select(
            0, emission_positions
        ),
        coefficient_values=FiniteProductRowSelection(
            generator_positions=(
                repeat_positions
                + runs.generator_origins.index_select(0, run_indices)
            ),
            generator_row_positions=generator_rows,
            run_positions=runs.positions.index_select(0, run_indices),
            repeat_positions=repeat_positions,
        ),
    )


def finite_product_rows(
    layout: CompactFiniteProductLayout,
    storage_positions: torch.Tensor,
) -> TaskBasisLayoutSelection:
    """Lower requested canonical identities to the shared row boundary."""

    unranked, addresses = _row_columns(layout, storage_positions)
    documents = unranked.document_ids
    document_count = layout.runtime_scalar_counts.shape[0]
    return TaskBasisLayoutSelection(
        rows=PackedBasisRowLayout(
            addresses=addresses,
            root_span_positions=unranked.root_span_positions,
            refinement_stages=unranked.refinement_stages,
            refinement_node_positions=unranked.storage_positions,
            complete_row_positions=(
                unranked.storage_positions
                - layout.document_row_offsets.index_select(0, documents)
            ),
            valid_counts=layout.runtime_scalar_counts.index_select(0, documents),
            document_ids=documents,
            document_offsets=exclusive_prefix_offsets(torch.bincount(
                documents, minlength=document_count
            )),
            document_maximum_refinement_stages=(
                layout.blocks.document_maximum_refinement_stages
            ),
        ),
        complete_row_storage_positions=unranked.storage_positions,
    )


def compile_finite_product_edge_domain(
    compact: FiniteProductStructure,
    layout: CompactFiniteProductLayout,
) -> EdgeDomain:
    """Compile the all-present finite-product graph only for epsilon policy."""

    device = layout.document_row_offsets.device
    representative_document_parts: list[torch.Tensor] = []
    representative_row_parts: list[torch.Tensor] = []
    representative_row_count_parts: list[torch.Tensor] = []
    for document_groups in compact.document_groups:
        for group in document_groups:
            repeats = torch.arange(
                group.repeat_count,
                dtype=torch.int64,
                device=device,
            )
            for emission_position in range(
                group.emission_begin, group.emission_limit
            ):
                emission = compact.emissions[emission_position]
                node_count = math.prod(
                    axis.shape[0] for axis in emission.coordinate_axes
                )
                local_nodes = torch.arange(
                    node_count,
                    dtype=torch.int64,
                    device=device,
                )
                row_origins = (
                    group.complete_row_origin
                    + repeats[:, None] * group.row_count_per_root
                    + emission.generator_row_origin
                    + local_nodes[None] * emission.within_node_row_count
                ).reshape(-1)
                representative_document_parts.append(
                    row_origins.new_full(
                        (row_origins.shape[0],), group.document_position
                    )
                )
                representative_row_parts.append(row_origins)
                representative_row_count_parts.append(
                    row_origins.new_full(
                        (row_origins.shape[0],),
                        emission.within_node_row_count,
                    )
                )
    representative_documents = torch.cat(representative_document_parts)
    representative_rows = torch.cat(representative_row_parts)
    representative_row_counts = torch.cat(
        representative_row_count_parts
    )
    unranked = unrank_finite_product_rows(
        layout,
        layout.document_row_offsets.index_select(
            0, representative_documents
        ) + representative_rows,
    )
    event_rows = layout.geometry.refinement_schedule
    events = event_rows.values.to(dtype=torch.int64, device=device)
    schedules = PackedProductRefinementSchedules(
        event_stages=events[
            :, geometry_schema.REFINEMENT_STAGE_EVENT_VALUE_STAGE
        ],
        event_axis_ids=events[
            :, geometry_schema.REFINEMENT_STAGE_EVENT_VALUE_AXIS_ORDINAL
        ],
        event_axis_digit_ordinals=events[
            :,
            geometry_schema.REFINEMENT_STAGE_EVENT_VALUE_AXIS_DIGIT_ORDINAL,
        ],
        event_radices=events[
            :, geometry_schema.REFINEMENT_STAGE_EVENT_VALUE_RADIX
        ],
        document_event_offsets=event_rows.document_offsets.to(
            dtype=torch.int64,
            device=device,
        ),
    )
    coordinates = unranked.refinement_coordinates
    coordinate_rank = coordinates.shape[1]
    index = construct_product_refinement_index(
        unranked.root_span_positions,
        compact.root_spans,
        coordinates.reshape(-1),
        torch.arange(
            0,
            coordinates.numel() + 1,
            coordinate_rank,
            dtype=torch.int64,
            device=device,
        ),
        unranked.refinement_stages,
        schedules,
        layout.geometry.axis_geometry.document_offsets.diff(),
        layout.geometry.refinement_stage_counts,
    )

    representative_order = index.coefficient_row_positions
    serialized_node_positions = index.coefficient_node_positions
    serialized_documents = representative_documents.index_select(
        0, representative_order
    )
    serialized_row_origins = representative_rows.index_select(
        0, representative_order
    )
    serialized_row_counts = representative_row_counts.index_select(
        0, representative_order
    )
    coefficient_segments = torch.repeat_interleave(
        torch.arange(
            serialized_row_counts.shape[0],
            dtype=torch.int64,
            device=device,
        ),
        serialized_row_counts,
    )
    coefficient_segment_offsets = exclusive_prefix_offsets(
        serialized_row_counts
    )
    coefficient_local_positions = (
        torch.arange(
            coefficient_segments.shape[0],
            dtype=torch.int64,
            device=device,
        )
        - coefficient_segment_offsets.index_select(
            0, coefficient_segments
        )
    )
    coefficient_row_positions = (
        layout.document_row_offsets.index_select(
            0,
            serialized_documents.index_select(0, coefficient_segments),
        )
        + serialized_row_origins.index_select(0, coefficient_segments)
        + coefficient_local_positions
    )
    coefficient_node_positions = torch.repeat_interleave(
        serialized_node_positions,
        serialized_row_counts,
    )
    index = index._replace(
        coefficient_row_positions=coefficient_row_positions,
        coefficient_node_positions=coefficient_node_positions,
        node_coefficient_offsets=exclusive_prefix_offsets(torch.bincount(
            coefficient_node_positions,
            minlength=index.node_stages.shape[0],
        )),
    )
    topology = PackedBasisRefinementTopology(
        index=index,
        node_mandatory=index.node_stages.eq(0),
    )

    edge_count = index.child_positions.shape[0]
    node_edge_positions = torch.full_like(index.node_stages, -1)
    node_edge_positions.index_copy_(
        0,
        index.child_positions,
        torch.arange(edge_count, dtype=torch.int64, device=device),
    )
    nonroot_segments = index.node_stages.index_select(
        0, serialized_node_positions
    ).gt(0)
    segment_positions = torch.nonzero(nonroot_segments).flatten()
    edge_root_spans = index.node_root_span_positions.index_select(
        0, index.child_positions
    )
    edge_documents = index.root_spans.document_ids.index_select(
        0, edge_root_spans
    )
    segment_row_counts = serialized_row_counts.index_select(
        0, segment_positions
    )
    row_count = sum(
        group.repeat_count * group.row_count_per_root
        for document_groups in compact.document_groups
        for group in document_groups
    )
    return EdgeDomain(
        topology=topology,
        geometry=layout.geometry,
        row_segments=PackedEdgeRowSegments(
            row_count=row_count,
            document_row_offsets=layout.document_row_offsets,
            edge_document_ids=edge_documents,
            edge_positions=node_edge_positions.index_select(
                0,
                serialized_node_positions.index_select(
                    0, segment_positions
                ),
            ),
            row_origins=serialized_row_origins.index_select(
                0, segment_positions
            ),
            row_counts=segment_row_counts,
            repeat_counts=torch.ones_like(segment_row_counts),
            repeat_strides=segment_row_counts,
        ),
        runtime_scalar_counts=layout.runtime_scalar_counts,
        address_column_counts=layout.runtime_scalar_counts.new_full(
            (layout.runtime_scalar_counts.shape[0],),
            compact.emissions[0].node_address.shape[0],
        ),
    )


def select_compact_finite_product_task_basis_layout(
    compact: FiniteProductStructure,
    layout: CompactFiniteProductLayout,
    prefix: RacePrefix,
    coefficient_row_budgets: torch.Tensor,
) -> TaskBasisLayoutSelection:
    """Materialize only activated nodes and apply the shared exact budget cut."""

    device = layout.document_row_offsets.device
    unranked = unrank_finite_product_rows(
        layout,
        layout.document_row_offsets.index_select(0, prefix.document_ids)
        + prefix.complete_row_positions,
    )
    emission_positions = unranked.emission_positions
    selected_roots = unranked.root_span_positions
    selected_local_nodes = unranked.local_node_positions
    emissions = compact.emissions
    selected_coordinates = unranked.refinement_coordinates
    selected_widths = unranked.refinement_coordinate_widths
    selected_stages = unranked.refinement_stages

    maximum_stage = max(emission.stage for emission in emissions)
    stage_domain = torch.arange(
        maximum_stage + 1,
        dtype=torch.int64,
        device=device,
    )
    live_ancestors = stage_domain[None] <= selected_stages[:, None]
    closure_stages = stage_domain[None].expand(
        selected_stages.shape[0], -1
    )[live_ancestors]
    closure_owners = torch.arange(
        selected_stages.shape[0],
        dtype=torch.int64,
        device=device,
    )[:, None].expand(-1, maximum_stage + 1)[live_ancestors]
    closure_roots = selected_roots.index_select(0, closure_owners)
    closure_widths = selected_widths.index_select(0, closure_owners)
    owner_stages = selected_stages.index_select(0, closure_owners)
    # Coordinates carry exactly the digits present at their authored stage.
    # Removing the selected-to-ancestor suffix therefore depends on both
    # stages; shifting by the declared width alone would erase a coarse row's
    # already-valid prefix a second time.
    closure_coordinates = torch.bitwise_right_shift(
        selected_coordinates.index_select(0, closure_owners),
        (
            torch.minimum(owner_stages[:, None], closure_widths)
            - torch.minimum(closure_stages[:, None], closure_widths)
        ).clamp_min(0),
    )
    closure_keys, closure_inverse = torch.unique(
        torch.cat(
            (
                closure_roots[:, None],
                closure_stages[:, None],
                closure_coordinates,
            ),
            dim=1,
        ),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    closure_activation_ranks = torch.full(
        (closure_keys.shape[0],),
        torch.iinfo(torch.int64).max,
        dtype=torch.int64,
        device=device,
    )
    closure_activation_ranks.scatter_reduce_(
        0,
        closure_inverse,
        prefix.race_ranks.index_select(0, closure_owners),
        reduce="amin",
        include_self=True,
    )
    closure_roots = closure_keys[:, 0]
    closure_stages = closure_keys[:, 1]
    closure_coordinates = closure_keys[:, 2:]

    address_parts: list[torch.Tensor] = []
    coordinate_parts: list[torch.Tensor] = []
    root_parts: list[torch.Tensor] = []
    stage_parts: list[torch.Tensor] = []
    complete_parts: list[torch.Tensor] = []
    activation_rank_parts: list[torch.Tensor] = []
    for document_groups in compact.document_groups:
        for group in document_groups:
            for emission_position in range(
                group.emission_begin, group.emission_limit
            ):
                emission = emissions[emission_position]
                (
                    emission_roots,
                    local_nodes,
                    node_activation_ranks,
                ) = _compact_emission_closure_nodes(
                    group,
                    emission,
                    closure_roots,
                    closure_stages,
                    closure_coordinates,
                    closure_activation_ranks,
                )
                factor = emission.within_node_row_count
                within = torch.arange(
                    factor, dtype=torch.int64, device=device
                )
                root_local = torch.div(
                    emission_roots - group.root_span_origin,
                    group.root_span_stride,
                    rounding_mode="floor",
                )
                node_address_origins = (
                    group.node_address_origin
                    + root_local * group.node_count_per_root
                    + emission.node_address_origin
                )
                node_addresses, node_coordinates = (
                    lower_compact_finite_product_emission_nodes(
                        emission,
                        local_nodes,
                        node_address_origins,
                        root_local,
                    )
                )
                addresses = node_addresses.repeat_interleave(factor, dim=0)
                if emission.within_node_address_extents.shape[0] > 0:
                    address_begin = emission.within_node_address_column
                    address_end = (
                        address_begin
                        + emission.within_node_address_extents.shape[0]
                    )
                    addresses[
                        :, address_begin:address_end
                    ] = mixed_radix_coordinates(
                        within, emission.within_node_address_extents
                    ).repeat(local_nodes.shape[0], 1)
                local_rows = local_nodes[:, None] * factor + within[None, :]
                row_count = local_rows.numel()
                address_parts.append(addresses)
                coordinate_parts.append(
                    node_coordinates.repeat_interleave(factor, dim=0)
                )
                root_parts.append(
                    emission_roots.repeat_interleave(factor)
                )
                stage_parts.append(
                    addresses.new_full((row_count,), emission.stage)
                )
                activation_rank_parts.append(
                    node_activation_ranks.repeat_interleave(factor)
                )
                complete_parts.append(
                    layout.document_row_offsets[group.document_position]
                    + group.complete_row_origin
                    + root_local.repeat_interleave(factor)
                    * group.row_count_per_root
                    + emission.generator_row_origin
                    + local_rows.reshape(-1)
                )
    addresses = torch.cat(address_parts)
    coordinates = torch.cat(coordinate_parts)
    roots = torch.cat(root_parts)
    stages = torch.cat(stage_parts)
    complete_positions = torch.cat(complete_parts)
    activation_ranks = torch.cat(activation_rank_parts)
    root_spans = compact.root_spans
    documents = root_spans.document_ids.index_select(0, roots)
    document_count = layout.document_row_offsets.shape[0] - 1
    explicit = ExplicitCoefficientDocumentLayout(
        addresses=addresses,
        refinement_coordinate_values=coordinates.reshape(-1),
        refinement_coordinate_offsets=torch.arange(
            0, coordinates.numel() + 1, coordinates.shape[1],
            dtype=torch.int64, device=device,
        ),
        root_span_positions=roots,
        refinement_stages=stages,
        document_offsets=exclusive_prefix_offsets(torch.bincount(
            documents, minlength=document_count
        )),
        runtime_scalar_counts=layout.runtime_scalar_counts,
        address_column_counts=layout.runtime_scalar_counts.new_full(
            (document_count,), addresses.shape[1]
        ),
    )
    prepared = lower_declared_document_layout(
        explicit, root_spans, layout.geometry
    )
    serialized_complete_positions = complete_positions.index_select(
        0, prepared.serialized_input_row_positions
    )
    serialized_ranks = activation_ranks.index_select(
        0, prepared.serialized_input_row_positions
    )
    bounded = complete_task_basis_document_layout(
        prepared,
        stages.index_select(0, prepared.serialized_input_row_positions).eq(0),
    )
    topology = bounded.topology
    index = topology.index
    race_slot_count = prefix.race_ranks.shape[0]
    node_activation_ranks = torch.full_like(
        index.node_stages, race_slot_count
    )
    node_activation_ranks.scatter_reduce_(
        0,
        bounded.prepared.rows.refinement_node_positions,
        serialized_ranks.clamp_max(race_slot_count),
        reduce="amin",
        include_self=True,
    )
    minimum_retained_nodes = close_refinement_node_mask(
        topology,
        torch.zeros_like(topology.node_mandatory),
    )
    node_documents = index.root_spans.document_ids.index_select(
        0, index.node_root_span_positions
    )
    retained_nodes = select_activation_rank_node_budget(
        prefix.document_offsets,
        race_slot_count,
        node_documents,
        node_activation_ranks,
        index.node_coefficient_offsets.diff(),
        minimum_retained_nodes,
        coefficient_row_budgets,
    )
    selected = select_nodes(bounded, retained_nodes)
    selected_complete = serialized_complete_positions.index_select(
        0, selected.complete_row_storage_positions
    )
    selected_documents = selected.rows.document_ids
    return TaskBasisLayoutSelection(
        rows=selected.rows._replace(
            complete_row_positions=(
                selected_complete
                - layout.document_row_offsets.index_select(
                    0, selected_documents
                )
            ),
            document_maximum_refinement_stages=(
                layout.blocks.document_maximum_refinement_stages
            ),
        ),
        complete_row_storage_positions=selected_complete,
    )


def compile_finite_product_task_basis_value_request(
    analysis: FiniteProductStructure,
    coefficient_layout: CompactFiniteProductLayout,
    complete_row_storage_positions: torch.Tensor,
) -> FiniteProductValueRequest:
    """Lower arbitrary complete-row positions before source acquisition.

    Stable canonical storage positions enter the plan's sole compact row index.
    One packed generator key relation then supplies complete active-root support,
    shared block analysis, distinct-template pyramid batches, and the original
    request-order projection. Conditioning selections and decoder-owned target
    spans use this same request.
    """

    unranked = unrank_finite_product_rows(
        coefficient_layout,
        complete_row_storage_positions,
    )
    match analysis.analysis_plan:
        case FiniteProductChirpletAnalysisPlan() as chirplet:
            pass
        case unsupported:
            raise TypeError(
                f"unsupported finite-product analysis {unsupported!r}"
            )
    return FiniteProductValueRequest(
        complete_row_storage_positions=unranked.storage_positions,
        coefficient_values=compile_finite_product_value_plan(
            coefficient_layout.value_index,
            unranked.run_indices,
            unranked.coefficient_values.repeat_positions,
            unranked.coefficient_values.generator_row_positions,
            math.prod(chirplet.block_shape),
        ),
    )


def compile_finite_product_task_basis_source_blocks(
    plan: FiniteProductSourcePlan[
        tuple[SourceAuthorityT, ...],
        FiniteProductStructure,
    ],
    request: FiniteProductValueRequest,
) -> FiniteProductBlockRequest:
    """Lower one shared request through the fixed-block source support."""

    match plan.task_basis.analysis_plan:
        case FiniteProductStructure(
            analysis_plan=FiniteProductChirpletAnalysisPlan() as chirplet,
        ):
            pass
        case unsupported:
            raise TypeError(
                f"unsupported finite-product analysis {unsupported!r}"
            )
    return compile_finite_product_source_blocks(
        chirplet,
        request.coefficient_values,
        plan.field_geometry,
    )


def materialize_requested_finite_product_task_basis_values(
    plan: FiniteProductSourcePlan[
        tuple[SourceAuthorityT, ...],
        FiniteProductStructure,
    ],
    request: FiniteProductValueRequest,
    source_blocks: FiniteProductBlockRequest,
    source_values: PackedSampledFields,
) -> torch.Tensor:
    """Return requested coefficient values in the caller's exact row order."""

    block_values = apply_finite_product_source_block_boundary(
        source_blocks,
        source_values,
    )
    return analyze_selected_finite_product_chirplets(
        block_values,
        plan.task_basis.analysis_plan.analysis_plan,
        request.coefficient_values,
        source_blocks,
    )


def project_finite_product_target_rows(
    plan: FiniteProductSourcePlan[
        SourceAuthorityT,
        FiniteProductStructure,
    ],
    complete_row_storage_positions: torch.Tensor,
    target: PackedSampledFields,
) -> torch.Tensor:
    """Project one retained sampled field through requested finite blocks."""

    request = compile_finite_product_task_basis_value_request(
        plan.task_basis.analysis_plan,
        plan.task_basis.coefficient_layout,
        complete_row_storage_positions,
    )
    source_blocks = compile_finite_product_task_basis_source_blocks(
        plan,
        request,
    )
    block_value_count = math.prod(source_blocks.block_extents)
    block_documents = source_blocks.block_document_positions.repeat_interleave(
        block_value_count
    ).to(dtype=torch.int64, device=target.values.device)
    target_positions = (
        target.geometry.document_offsets.to(device=target.values.device)
        .index_select(0, block_documents)
        + source_blocks.source_domain_ordinals.to(device=target.values.device)
    )
    source_values = PackedSampledFields(
        target.values.index_select(0, target_positions),
        source_blocks.geometry,
    )
    return materialize_requested_finite_product_task_basis_values(
        plan,
        request,
        source_blocks,
        source_values,
    )


__all__ = [
    "FiniteProductChirpletFunctional",
    "FiniteProductRowUnrank",
    "FiniteProductSourcePlan",
    "FiniteProductBytePhases",
    "FiniteProductValueRequest",
    "FiniteProductPlan",
    "CompactFiniteProductLayout",
    "compile_finite_product_task_basis_value_request",
    "compile_finite_product_task_basis_source_blocks",
    "compile_compact_finite_product_task_basis_document_plan",
    "compile_compact_finite_product_emission_layout",
    "compile_finite_product_edge_domain",
    "finite_product_chirplet_functional_from_mapping",
    "finite_product_chirplet_coefficient_row_boundary",
    "finite_product_rows",
    "explicit_finite_product_layout",
    "finite_product_acquisition_byte_counts",
    "finite_product_byte_phases",
    "materialize_requested_finite_product_task_basis_values",
    "project_finite_product_target_rows",
    "select_compact_finite_product_task_basis_layout",
    "unrank_finite_product_rows",
]
