"""Rank-generic finite-product task-basis planning and requested values.

The value-free compiler owns implicit block grids, temporal root availability,
product schedules, literal geometry, causal lowering, and bounded topology.
After PDF-and-budget selection, one request lowering owns the selected pyramid
rows, deduplicated source support, terminal padding, and value attachment.
Sources own only evaluation of the request's unique domain coordinates; the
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
    PackedCompactCoefficientRacePrefix,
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
    FiniteProductChirpletDocumentValueSelection,
    FiniteProductRootPlacement,
    AffineGeneratorRun,
    CompactFiniteProductChirpletStructure,
    CompactFiniteProductCoefficientEmission,
    FiniteProductChirpletRequestedValuePlan,
    PackedFiniteProductRequestedSourceBlockPlan,
    PackedFiniteProductRootGeometry,
    analyze_selected_finite_product_chirplets,
    compile_finite_product_chirplet_requested_values,
    compile_compact_finite_product_chirplet_structure,
    finite_product_requested_source_block_plan,
    lower_compact_finite_product_emission_nodes,
    materialize_compact_finite_product_complete_rows,
    apply_finite_product_source_block_boundary,
    unrank_compact_finite_product_emission_coordinates,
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


class FiniteProductTaskBasisDocumentPlan(
    NamedTuple,
    Generic[AnalysisPlanT],
):
    """One shared finite-product analysis and coefficient-row authority."""

    analysis_plan: AnalysisPlanT
    coefficient_layout: "PackedCompactFiniteProductTaskBasisLayout"


class FiniteProductSourceDocumentPlan(
    NamedTuple,
    Generic[SourceAuthorityT, AnalysisPlanT],
):
    """Source acquisition authority plus one value-free shared plan."""

    source_authority: SourceAuthorityT
    field_geometry: PackedSampledFieldGeometry
    task_basis: FiniteProductTaskBasisDocumentPlan[AnalysisPlanT]
    source_identities: torch.Tensor
    value_scalar_capacity: int


class FiniteProductTaskBasisValueRequest(NamedTuple):
    """One source-neutral finite-product coefficient request."""

    complete_row_storage_positions: torch.Tensor
    coefficient_values: FiniteProductChirpletRequestedValuePlan
    grouped_request_positions: torch.Tensor


class PackedCompactFiniteProductTaskBasisLayout(NamedTuple):
    """Implicit emission spans and their bounded row-race intervals."""

    geometry: TaskBasisGeometryLayout
    runtime_scalar_counts: torch.Tensor
    document_row_offsets: torch.Tensor
    mandatory_row_counts: torch.Tensor
    blocks: PackedCompactCoefficientRowBlocks


class FiniteProductRowUnrank(NamedTuple):
    """One canonical finite-product row lowering shared by every consumer."""

    storage_positions: torch.Tensor
    document_ids: torch.Tensor
    emission_positions: torch.Tensor
    root_span_positions: torch.Tensor
    local_node_positions: torch.Tensor
    refinement_coordinates: torch.Tensor
    refinement_coordinate_widths: torch.Tensor
    refinement_stages: torch.Tensor
    coefficient_values: FiniteProductChirpletDocumentValueSelection


class _FiniteProductTaskBasisPlanAuthority(NamedTuple):
    """Common compact analysis and literal metadata operands."""

    compact: CompactFiniteProductChirpletStructure
    geometry: TaskBasisGeometryLayout


def compile_compact_finite_product_emission_layout(
    compact: CompactFiniteProductChirpletStructure,
    geometry: TaskBasisGeometryLayout,
    runtime_scalar_counts: torch.Tensor,
) -> PackedCompactFiniteProductTaskBasisLayout:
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
    return PackedCompactFiniteProductTaskBasisLayout(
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


def _compile_finite_product_task_basis_plan_authority(
    field_geometry: PackedSampledFieldGeometry,
    functional: FiniteProductChirpletFunctional,
    temporal_axis_count: int,
    temporal_root_block_extents: tuple[int, ...],
    axis_spacing_numerators: torch.Tensor,
    axis_spacing_denominators: torch.Tensor,
    additional_synthesis_geometry: PackedGeometryPayloadRows,
    *,
    descriptor_width: int,
) -> _FiniteProductTaskBasisPlanAuthority:
    """Compile the one shared compact generator and metadata authority."""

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
    return _FiniteProductTaskBasisPlanAuthority(
        compact=structure,
        geometry=TaskBasisGeometryLayout(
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
) -> FiniteProductTaskBasisDocumentPlan:
    """Retain implicit emission spans without complete row/topology lowering."""

    authority = _compile_finite_product_task_basis_plan_authority(
        field_geometry,
        functional,
        temporal_axis_count,
        temporal_root_block_extents,
        axis_spacing_numerators,
        axis_spacing_denominators,
        additional_synthesis_geometry,
        descriptor_width=descriptor_width,
    )
    return FiniteProductTaskBasisDocumentPlan(
        analysis_plan=authority.compact,
        coefficient_layout=compile_compact_finite_product_emission_layout(
            authority.compact,
            authority.geometry,
            field_geometry.runtime_scalar_counts * 2,
        ),
    )


def explicit_finite_product_layout(
    field_geometry: PackedSampledFieldGeometry,
    compact: CompactFiniteProductChirpletStructure,
    layout: PackedCompactFiniteProductTaskBasisLayout,
) -> CompleteTaskBasisDocumentLayout:
    """Expand one compact authority for decoder targets and metrics."""

    prepared = lower_declared_document_layout(
        materialize_compact_finite_product_complete_rows(
            field_geometry,
            compact,
        ),
        compact.root_spans,
        layout.geometry,
    )
    return complete_task_basis_document_layout(
        prepared,
        torch.zeros(
            prepared.rows.document_ids.shape[0],
            dtype=torch.bool,
            device=field_geometry.domain_extents.device,
        ),
    )


def _compact_emission_closure_nodes(
    group: AffineGeneratorRun,
    emission: CompactFiniteProductCoefficientEmission,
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
    compact: CompactFiniteProductChirpletStructure,
    coefficient_layout: (
        CompleteTaskBasisDocumentLayout
        | PackedCompactFiniteProductTaskBasisLayout
    ),
    complete_row_storage_positions: torch.Tensor,
) -> FiniteProductRowUnrank:
    """Project stored complete rows once and unrank their canonical identities."""

    match coefficient_layout:
        case CompleteTaskBasisDocumentLayout() as complete_layout:
            prepared = complete_layout.prepared
            storage_positions = complete_row_storage_positions.to(
                dtype=torch.int64,
                device=prepared.rows.addresses.device,
            )
            source_positions = prepared.serialized_input_row_positions.index_select(
                0, storage_positions
            )
            documents = prepared.rows.document_ids.index_select(
                0, storage_positions
            )
            document_row_offsets = prepared.rows.document_offsets
        case PackedCompactFiniteProductTaskBasisLayout() as compact_layout:
            storage_positions = complete_row_storage_positions.to(
                dtype=torch.int64,
                device=compact_layout.document_row_offsets.device,
            )
            documents = torch.searchsorted(
                compact_layout.document_row_offsets[1:],
                storage_positions,
                right=True,
            )
            source_positions = storage_positions
            document_row_offsets = compact_layout.document_row_offsets
        case unsupported:
            raise TypeError(
                f"unsupported finite-product coefficient layout {unsupported!r}"
            )
    document_local_rows = source_positions - document_row_offsets.index_select(
        0, documents
    )

    emissions = compact.emissions
    coordinate_rank = len(emissions[0].coordinate_axes)
    emission_positions = torch.empty_like(document_local_rows)
    root_span_positions = torch.empty_like(document_local_rows)
    local_node_positions = torch.empty_like(document_local_rows)
    coordinates = torch.empty(
        (document_local_rows.shape[0], coordinate_rank),
        dtype=torch.int64,
        device=document_local_rows.device,
    )
    coordinate_widths = torch.empty_like(coordinates)
    stages = torch.empty_like(document_local_rows)
    generator_positions = torch.empty_like(document_local_rows)
    generator_rows = torch.empty_like(document_local_rows)
    run_positions = torch.empty_like(document_local_rows)
    repeat_positions = torch.empty_like(document_local_rows)
    for document, document_groups in enumerate(compact.document_groups):
        for run_position, group in enumerate(document_groups):
            group_row_limit = (
                group.complete_row_origin
                + group.repeat_count * group.row_count_per_root
            )
            positions = torch.nonzero(
                documents.eq(document)
                & document_local_rows.ge(group.complete_row_origin)
                & document_local_rows.lt(group_row_limit)
            ).flatten()
            group_rows = (
                document_local_rows.index_select(0, positions)
                - group.complete_row_origin
            )
            repeats = torch.div(
                group_rows,
                group.row_count_per_root,
                rounding_mode="floor",
            )
            rows_in_root = torch.remainder(
                group_rows, group.row_count_per_root
            )
            root_span_positions.index_copy_(
                0,
                positions,
                repeats * group.root_span_stride + group.root_span_origin,
            )
            generator_positions.index_copy_(
                0, positions, repeats + group.generator_origin
            )
            generator_rows.index_copy_(0, positions, rows_in_root)
            run_positions.index_fill_(0, positions, run_position)
            repeat_positions.index_copy_(0, positions, repeats)
            for emission_position in range(
                group.emission_begin, group.emission_limit
            ):
                emission = emissions[emission_position]
                factor = emission.within_node_row_count
                emission_row_count = (
                    math.prod(
                        axis.shape[0] for axis in emission.coordinate_axes
                    )
                    * factor
                )
                local_positions = torch.nonzero(
                    rows_in_root.ge(emission.generator_row_origin)
                    & rows_in_root.lt(
                        emission.generator_row_origin + emission_row_count
                    )
                ).flatten()
                destinations = positions.index_select(0, local_positions)
                local_emission_rows = (
                    rows_in_root.index_select(0, local_positions)
                    - emission.generator_row_origin
                )
                local_nodes = torch.div(
                    local_emission_rows,
                    factor,
                    rounding_mode="floor",
                )
                emission_positions.index_fill_(
                    0, destinations, emission_position
                )
                local_node_positions.index_copy_(
                    0, destinations, local_nodes
                )
                coordinates.index_copy_(
                    0,
                    destinations,
                    unrank_compact_finite_product_emission_coordinates(
                        emission,
                        local_nodes,
                    ),
                )
                coordinate_widths.index_copy_(
                    0,
                    destinations,
                    emission.axis_digit_counts[None].expand(
                        destinations.shape[0], -1
                    ),
                )
                stages.index_fill_(0, destinations, emission.stage)
    return FiniteProductRowUnrank(
        storage_positions=storage_positions,
        document_ids=documents,
        emission_positions=emission_positions,
        root_span_positions=root_span_positions,
        local_node_positions=local_node_positions,
        refinement_coordinates=coordinates,
        refinement_coordinate_widths=coordinate_widths,
        refinement_stages=stages,
        coefficient_values=FiniteProductChirpletDocumentValueSelection(
            generator_positions=generator_positions,
            generator_row_positions=generator_rows,
            run_positions=run_positions,
            repeat_positions=repeat_positions,
        ),
    )


def finite_product_rows(
    compact: CompactFiniteProductChirpletStructure,
    layout: PackedCompactFiniteProductTaskBasisLayout,
    storage_positions: torch.Tensor,
) -> TaskBasisLayoutSelection:
    """Lower requested canonical identities to the shared row boundary."""

    unranked = unrank_finite_product_rows(compact, layout, storage_positions)
    addresses = unranked.refinement_coordinates.new_empty(
        (storage_positions.shape[0], compact.emissions[0].node_address.shape[0])
    )
    for document, groups in enumerate(compact.document_groups):
        for run_position, group in enumerate(groups):
            for emission_position in range(
                group.emission_begin, group.emission_limit
            ):
                emission = compact.emissions[emission_position]
                positions = torch.nonzero(
                    unranked.document_ids.eq(document)
                    & unranked.coefficient_values.run_positions.eq(run_position)
                    & unranked.emission_positions.eq(emission_position)
                ).flatten()
                repeats = unranked.coefficient_values.repeat_positions.index_select(
                    0, positions
                )
                node_addresses, _ = lower_compact_finite_product_emission_nodes(
                    emission,
                    unranked.local_node_positions.index_select(0, positions),
                    group.node_address_origin
                    + repeats * group.node_count_per_root
                    + emission.node_address_origin,
                    repeats,
                )
                factor = emission.within_node_row_count
                within = torch.remainder(
                    unranked.coefficient_values.generator_row_positions.index_select(
                        0, positions
                    ) - emission.generator_row_origin,
                    factor,
                )
                if emission.within_node_address_extents.shape[0] > 0:
                    begin = emission.within_node_address_column
                    limit = begin + emission.within_node_address_extents.shape[0]
                    node_addresses[:, begin:limit] = mixed_radix_coordinates(
                        within,
                        emission.within_node_address_extents,
                    )
                addresses.index_copy_(0, positions, node_addresses)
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
    compact: CompactFiniteProductChirpletStructure,
    layout: PackedCompactFiniteProductTaskBasisLayout,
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
        compact,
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
    compact: CompactFiniteProductChirpletStructure,
    layout: PackedCompactFiniteProductTaskBasisLayout,
    prefix: PackedCompactCoefficientRacePrefix,
    coefficient_row_budgets: torch.Tensor,
) -> TaskBasisLayoutSelection:
    """Materialize only activated nodes and apply the shared exact budget cut."""

    device = layout.document_row_offsets.device
    unranked = unrank_finite_product_rows(
        compact,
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
    analysis: CompactFiniteProductChirpletStructure,
    coefficient_layout: (
        CompleteTaskBasisDocumentLayout
        | PackedCompactFiniteProductTaskBasisLayout
    ),
    complete_row_storage_positions: torch.Tensor,
) -> FiniteProductTaskBasisValueRequest:
    """Lower arbitrary complete-row positions before source acquisition.

    Stable complete storage positions cross the plan's sole serialization
    permutation exactly once. The request projects only its active documents;
    the shared chirplet compiler then projects only their active generators.
    The resulting request owns both the selected pyramid rows and their
    deduplicated source-domain support; neither motion nor pulse acquisition
    recomputes block coordinates or terminal padding. Conditioning selections
    and decoder-owned target spans use this same request without manufacturing
    one another's carrier products.
    """

    unranked = unrank_finite_product_rows(
        analysis,
        coefficient_layout,
        complete_row_storage_positions,
    )
    storage_positions = unranked.storage_positions
    request_document_ids = unranked.document_ids
    document_positions, request_document_positions = torch.unique(
        request_document_ids,
        sorted=True,
        return_inverse=True,
    )
    active_document_count = document_positions.shape[0]
    document_request_counts = torch.bincount(
        request_document_positions,
        minlength=active_document_count,
    )
    document_request_offsets = exclusive_prefix_offsets(
        document_request_counts
    )
    grouped_request_positions = torch.argsort(
        request_document_positions,
        stable=True,
    )
    selections = []
    for active_document in range(active_document_count):
        request_positions = grouped_request_positions[
            document_request_offsets[active_document]:document_request_offsets[
                active_document + 1
            ]
        ]
        selections.append(
            FiniteProductChirpletDocumentValueSelection(
                *(
                    value.index_select(0, request_positions)
                    for value in unranked.coefficient_values
                )
            )
        )
    coefficient_values = compile_finite_product_chirplet_requested_values(
        analysis,
        document_positions,
        tuple(selections),
    )
    return FiniteProductTaskBasisValueRequest(
        complete_row_storage_positions=storage_positions,
        coefficient_values=coefficient_values,
        grouped_request_positions=grouped_request_positions,
    )


def compile_finite_product_task_basis_source_blocks(
    plan: FiniteProductSourceDocumentPlan[
        tuple[SourceAuthorityT, ...],
        CompactFiniteProductChirpletStructure,
    ],
    request: FiniteProductTaskBasisValueRequest,
) -> PackedFiniteProductRequestedSourceBlockPlan:
    """Lower one shared request through the fixed-block source support."""

    match plan.task_basis.analysis_plan:
        case CompactFiniteProductChirpletStructure(
            analysis_plan=FiniteProductChirpletAnalysisPlan(
                block_extents=block_extents,
            ),
        ):
            pass
        case unsupported:
            raise TypeError(
                f"unsupported finite-product analysis {unsupported!r}"
            )
    return finite_product_requested_source_block_plan(
        request.coefficient_values.block_positions,
        request.coefficient_values.block_offsets,
        request.coefficient_values.document_positions,
        plan.field_geometry,
        block_extents,
    )


def materialize_requested_finite_product_task_basis_values(
    plan: FiniteProductSourceDocumentPlan[
        tuple[SourceAuthorityT, ...],
        CompactFiniteProductChirpletStructure,
    ],
    request: FiniteProductTaskBasisValueRequest,
    source_blocks: PackedFiniteProductRequestedSourceBlockPlan,
    source_values: PackedSampledFields,
) -> torch.Tensor:
    """Return requested coefficient values in the caller's exact row order."""

    block_values = apply_finite_product_source_block_boundary(
        source_blocks,
        source_values,
    )
    grouped_values = analyze_selected_finite_product_chirplets(
        block_values,
        source_blocks.request_block_offsets,
        plan.task_basis.analysis_plan,
        request.coefficient_values,
        request.complete_row_storage_positions.shape[0],
    )
    scalar_capacity = plan.value_scalar_capacity
    values = grouped_values.new_empty(
        request.complete_row_storage_positions.shape[0],
        scalar_capacity,
    )
    values.index_copy_(
        0,
        request.grouped_request_positions,
        torch.nn.functional.pad(
            grouped_values,
            (0, scalar_capacity - grouped_values.shape[1]),
        ),
    )
    return values


__all__ = [
    "FiniteProductChirpletFunctional",
    "FiniteProductRowUnrank",
    "FiniteProductSourceDocumentPlan",
    "FiniteProductTaskBasisValueRequest",
    "FiniteProductTaskBasisDocumentPlan",
    "PackedCompactFiniteProductTaskBasisLayout",
    "compile_finite_product_task_basis_value_request",
    "compile_finite_product_task_basis_source_blocks",
    "compile_compact_finite_product_task_basis_document_plan",
    "compile_compact_finite_product_emission_layout",
    "compile_finite_product_edge_domain",
    "finite_product_chirplet_functional_from_mapping",
    "finite_product_chirplet_coefficient_row_boundary",
    "finite_product_rows",
    "explicit_finite_product_layout",
    "materialize_requested_finite_product_task_basis_values",
    "select_compact_finite_product_task_basis_layout",
    "unrank_finite_product_rows",
]
