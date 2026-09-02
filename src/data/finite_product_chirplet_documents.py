"""Rank-generic finite-product task-basis planning and requested values.

The value-free compiler owns block coordinates, temporal root availability,
product schedules, literal geometry, causal lowering, and occupied topology.
After PDF-and-budget selection, one request lowering owns the selected pyramid
rows, deduplicated source support, terminal padding, and value attachment.
Sources own only evaluation of the request's unique domain coordinates; the
shared finite-product transform owns block restoration and coefficient analysis.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Generic, NamedTuple, TypeVar

import torch

from codec.literal_numeric import literal_integer, literal_real

from .basis_geometry import stacked_axis_records
from .basis_rows import PackedBasisRowLayout
from .coefficient_population_preconditioning import (
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
)
from .document_lowering import (
    CompleteTaskBasisDocumentLayout,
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
    FiniteProductChirpletRequestedValuePlan,
    PackedFiniteProductRequestedSourceBlockRelation,
    PackedFiniteProductBlockCoordinates,
    analyze_selected_finite_product_chirplets,
    compile_finite_product_chirplet_requested_values,
    compile_finite_product_chirplet_structure,
    finite_product_requested_source_block_relation,
    restore_finite_product_requested_source_blocks,
)
from .product_refinement import (
    PackedCausalRootSpans,
    dyadic_product_schedule,
    mixed_radix_coordinates,
    mixed_radix_ordinals,
    refinement_schedule_event_rows,
)
from .sampled_fields import PackedSampledFieldGeometry, PackedSampledFields
from .source_sampling import exclusive_prefix_offsets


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
    """One shared finite-product analysis and complete row relation."""

    analysis_plan: AnalysisPlanT
    complete_layout: CompleteTaskBasisDocumentLayout


class FiniteProductSourceDocumentPlan(
    NamedTuple,
    Generic[SourceAuthorityT, AnalysisPlanT],
):
    """Source acquisition authority plus one value-free shared plan."""

    source_authority: SourceAuthorityT
    field_geometry: PackedSampledFieldGeometry
    task_basis: FiniteProductTaskBasisDocumentPlan[AnalysisPlanT]
    source_identities: torch.Tensor


class FiniteProductTaskBasisValueRequest(NamedTuple):
    """One source-neutral finite-product coefficient request."""

    complete_row_storage_positions: torch.Tensor
    coefficient_values: FiniteProductChirpletRequestedValuePlan
    grouped_request_positions: torch.Tensor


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


def _analysis_blocks_and_roots(
    geometry: PackedSampledFieldGeometry,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor,
    temporal_axis_count: int,
    temporal_root_block_extents: torch.Tensor,
) -> tuple[
    PackedFiniteProductBlockCoordinates,
    PackedCausalRootSpans,
    torch.Tensor,
]:
    grid_extents = torch.div(
        geometry.domain_extents + block_extents[None] - 1,
        block_extents[None],
        rounding_mode="floor",
    )
    refinement_parts: list[torch.Tensor] = []
    block_root_parts: list[torch.Tensor] = []
    block_counts: list[int] = []
    key_parts: list[torch.Tensor] = []
    key_offset_parts: list[torch.Tensor] = []
    root_ordinal_parts: list[torch.Tensor] = []
    root_document_parts: list[torch.Tensor] = []
    root_counts: list[int] = []
    root_extent_parts: list[torch.Tensor] = []
    root_base = 0
    key_base = 0
    document_count = geometry.document_offsets.shape[0] - 1
    for document in range(document_count):
        local_grid = grid_extents[document]
        block_count = int(torch.prod(local_grid))
        coordinates = mixed_radix_coordinates(
            torch.arange(
                block_count,
                dtype=torch.int64,
                device=local_grid.device,
            ),
            local_grid,
        )
        match temporal_axis_count:
            case 0:
                root_count = 1
                root_keys = coordinates.new_empty((1, 0))
                local_roots = coordinates.new_zeros(block_count)
                refinement_coordinates = coordinates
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
                temporal_epochs = torch.div(
                    coordinates[:, :temporal_axis_count],
                    buffered_temporal_extents,
                    rounding_mode="floor",
                )
                local_temporal = torch.remainder(
                    coordinates[:, :temporal_axis_count],
                    buffered_temporal_extents,
                )
                refinement_coordinates = torch.cat(
                    (
                        local_temporal,
                        coordinates[:, temporal_axis_count:],
                    ),
                    dim=1,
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
                local_roots = mixed_radix_ordinals(
                    temporal_epochs,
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
        refinement_parts.append(refinement_coordinates)
        block_root_parts.append(local_roots + root_base)
        block_counts.append(block_count)
        key_parts.append(root_keys.reshape(-1))
        match temporal_axis_count:
            case 0:
                key_offset_parts.append(
                    torch.zeros(
                        root_count + 1,
                        dtype=torch.int64,
                        device=geometry.domain_extents.device,
                    )
                )
            case _:
                key_offset_parts.append(
                    torch.arange(
                        0,
                        root_count * temporal_axis_count + 1,
                        temporal_axis_count,
                        dtype=torch.int64,
                        device=geometry.domain_extents.device,
                    )
                    + key_base
                )
        root_ordinal_parts.append(root_ordinals)
        root_document_parts.append(torch.full_like(root_ordinals, document))
        root_counts.append(root_count)
        root_extent_parts.append(root_extents)
        root_base += root_count
        key_base += root_count * temporal_axis_count
    root_count_tensor = torch.tensor(
        root_counts,
        dtype=torch.int64,
        device=geometry.domain_extents.device,
    )
    temporal_keys = torch.cat(key_parts)
    match temporal_axis_count:
        case 0:
            key_offsets = root_count_tensor.new_zeros(int(root_count_tensor.sum()) + 1)
        case _:
            key_offsets = torch.cat(
                tuple(
                    offsets[:-1]
                    for offsets in key_offset_parts
                )
                + (key_offset_parts[-1][-1:],)
            )
    return (
        PackedFiniteProductBlockCoordinates(
            root_span_positions=torch.cat(block_root_parts),
            refinement_coordinates=torch.cat(refinement_parts),
            document_chirp_rates_q16=chirp_rates_q16,
            document_offsets=exclusive_prefix_offsets(
                torch.tensor(
                    block_counts,
                    dtype=torch.int64,
                    device=geometry.domain_extents.device,
                )
            ),
        ),
        PackedCausalRootSpans(
            temporal_precedence_key_values=temporal_keys,
            temporal_precedence_key_offsets=key_offsets,
            source_root_ordinals=torch.cat(root_ordinal_parts),
            document_ids=torch.cat(root_document_parts),
            document_offsets=exclusive_prefix_offsets(root_count_tensor),
        ),
        torch.stack(root_extent_parts),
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


def compile_finite_product_task_basis_document_plan(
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
    """Compile one complete task-basis structure without sampled values."""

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
    blocks, root_spans, root_extents = _analysis_blocks_and_roots(
        field_geometry,
        extents,
        rates,
        temporal_axis_count,
        root_block_extents,
    )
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
    structure = compile_finite_product_chirplet_structure(
        field_geometry,
        blocks,
        extents,
        tuple(schedules),
        temporal_axis_count,
    )
    prepared_layout = lower_declared_document_layout(
        structure.layout,
        root_spans,
        TaskBasisGeometryLayout(
            temporal_axis_counts=torch.full(
                (document_count,),
                temporal_axis_count,
                dtype=torch.int64,
                device=geometry_device,
            ),
            axis_geometry=_axis_geometry(
                field_geometry,
                root_extents,
                tuple(digit_counts),
                axis_spacing_numerators,
                axis_spacing_denominators,
            ),
            refinement_stage_counts=torch.tensor(
                stage_counts,
                dtype=torch.int64,
                device=geometry_device,
            ),
            refinement_schedule=PackedGeometryPayloadRows(
                values=torch.cat(event_parts),
                document_offsets=exclusive_prefix_offsets(
                    torch.tensor(
                        event_counts,
                        dtype=torch.int64,
                        device=geometry_device,
                    )
                ),
            ),
            source_geometry=_finite_product_synthesis_geometry(
                extents,
                temporal_axis_count,
                additional_synthesis_geometry,
            ),
            descriptor_width=descriptor_width,
        ),
    )
    complete_layout = complete_task_basis_document_layout(
        prepared_layout,
        torch.zeros(
            prepared_layout.rows.document_ids.shape[0],
            dtype=torch.bool,
            device=geometry_device,
        ),
    )
    return FiniteProductTaskBasisDocumentPlan(
        analysis_plan=structure.analysis_plan,
        complete_layout=complete_layout,
    )


def compile_requested_finite_product_task_basis_values(
    plan: FiniteProductSourceDocumentPlan[
        tuple[SourceAuthorityT, ...],
        FiniteProductChirpletAnalysisPlan,
    ],
    complete_row_storage_positions: torch.Tensor,
) -> FiniteProductTaskBasisValueRequest:
    return compile_finite_product_task_basis_value_request(
        plan.task_basis.analysis_plan,
        plan.task_basis.complete_layout,
        complete_row_storage_positions,
    )


def compile_finite_product_task_basis_value_request(
    analysis: FiniteProductChirpletAnalysisPlan,
    complete_layout: CompleteTaskBasisDocumentLayout,
    complete_row_storage_positions: torch.Tensor,
) -> FiniteProductTaskBasisValueRequest:
    """Lower arbitrary complete-row positions before source acquisition.

    Stable complete storage positions cross the plan's sole serialization
    permutation exactly once.  The resulting request owns both the selected
    pyramid rows and their deduplicated source-domain support; neither motion
    nor pulse acquisition recomputes block coordinates or terminal padding.
    Conditioning selections and decoder-owned target spans use this same
    request without manufacturing one another's carrier products.
    """

    prepared = complete_layout.prepared
    storage_positions = complete_row_storage_positions.to(
        dtype=torch.int64,
        device=prepared.rows.addresses.device,
    )
    source_positions = prepared.serialized_input_row_positions.index_select(
        0,
        storage_positions,
    )
    request_document_ids = prepared.rows.document_ids.index_select(
        0,
        storage_positions,
    )
    document_count = prepared.rows.document_offsets.shape[0] - 1
    document_request_counts = torch.bincount(
        request_document_ids,
        minlength=document_count,
    )
    document_request_offsets = exclusive_prefix_offsets(
        document_request_counts
    )
    grouped_request_positions = torch.argsort(
        request_document_ids,
        stable=True,
    )
    selections = []
    for document in range(document_count):
        request_positions = grouped_request_positions[
            document_request_offsets[document]:document_request_offsets[
                document + 1
            ]
        ]
        local_source_positions = source_positions.index_select(
            0,
            request_positions,
        ) - prepared.rows.document_offsets[document]
        generator_offset_start = (
            analysis.document_generator_offset_offsets[document]
        )
        generator_offset_stop = (
            analysis.document_generator_offset_offsets[document + 1]
        )
        generator_offsets = analysis.generator_row_offsets[
            generator_offset_start:generator_offset_stop
        ]
        generator_positions = torch.searchsorted(
            generator_offsets[1:],
            local_source_positions,
            right=True,
        )
        selections.append(
            FiniteProductChirpletDocumentValueSelection(
                generator_positions=generator_positions,
                generator_row_positions=(
                    local_source_positions
                    - generator_offsets.index_select(
                        0,
                        generator_positions,
                    )
                ),
            )
        )
    coefficient_values = compile_finite_product_chirplet_requested_values(
        analysis,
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
        FiniteProductChirpletAnalysisPlan,
    ],
    request: FiniteProductTaskBasisValueRequest,
) -> PackedFiniteProductRequestedSourceBlockRelation:
    """Lower one shared request through the fixed-block source support."""

    analysis = plan.task_basis.analysis_plan
    return finite_product_requested_source_block_relation(
        request.coefficient_values.block_positions,
        request.coefficient_values.block_offsets,
        plan.field_geometry.domain_extents,
        analysis.block_extents,
    )


def materialize_requested_finite_product_task_basis_values(
    plan: FiniteProductSourceDocumentPlan[
        tuple[SourceAuthorityT, ...],
        FiniteProductChirpletAnalysisPlan,
    ],
    request: FiniteProductTaskBasisValueRequest,
    source_blocks: PackedFiniteProductRequestedSourceBlockRelation,
    unique_source_values: PackedSampledFields,
) -> torch.Tensor:
    """Return requested coefficient values in the caller's exact row order."""

    block_values, document_block_offsets = (
        restore_finite_product_requested_source_blocks(
            source_blocks,
            unique_source_values,
        )
    )
    grouped_values = analyze_selected_finite_product_chirplets(
        block_values,
        document_block_offsets,
        plan.task_basis.analysis_plan,
        request.coefficient_values,
        request.complete_row_storage_positions.shape[0],
    )
    scalar_capacity = int(plan.field_geometry.runtime_scalar_counts.max()) * 2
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
    "FiniteProductSourceDocumentPlan",
    "FiniteProductTaskBasisValueRequest",
    "FiniteProductTaskBasisDocumentPlan",
    "compile_finite_product_task_basis_value_request",
    "compile_finite_product_task_basis_source_blocks",
    "compile_requested_finite_product_task_basis_values",
    "compile_finite_product_task_basis_document_plan",
    "finite_product_chirplet_functional_from_mapping",
    "finite_product_chirplet_coefficient_row_boundary",
    "materialize_requested_finite_product_task_basis_values",
]
