"""Rank-generic complete finite-product chirplet document construction.

This source-side reduction is shared by every finite-product field.  It owns
ragged block coordinates, temporal root availability, per-document product
schedules, literal axis geometry, complete chirplet analysis, causal lowering,
and the intrinsic occupied graph.  Source modules provide only sampled fields,
axis spacings, analysis operands, and any additional exact-dual operand rows.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_refinement_graph import refinement_graph
from .basis_rows import (
    PackedBasisRefinementGraph,
    PackedBasisRows,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
)
from .coefficient_population_preconditioning import (
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
)
from .chirplet_source_documents import (
    PackedGeometryPayloadRows,
    concatenate_geometry_payload_rows,
    lower_declared_chirplet_documents,
)
from .finite_product_chirplet import (
    FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD,
    FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD,
    PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY,
    PackedFiniteProductBlockCoordinates,
    PackedFiniteProductFields,
    analyze_finite_product_chirplets,
    explicit_finite_product_chirplet_documents,
)
from .product_refinement import (
    PackedCausalRootSpans,
    dyadic_product_schedule,
    refinement_schedule_event_rows,
)
from .source_sampling import exclusive_prefix_offsets
from .task_metric_relation import sum_by


class PackedFiniteProductChirpletDocuments(NamedTuple):
    rows: PackedBasisRows
    geometry: object
    intrinsic_graph: PackedBasisRefinementGraph
    address_column_counts: torch.Tensor
    blocks: PackedFiniteProductBlockCoordinates
    block_extents: torch.Tensor
    domain_extents: torch.Tensor
    padded_domain_extents: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    complete_coefficient_counts: torch.Tensor
    complete_coefficient_energy: torch.Tensor
    support_rms: torch.Tensor


def finite_product_chirplet_coefficient_row_boundary(
    rows: PackedBasisRows,
) -> PackedCoefficientRowBoundary:
    """Declare the current single finite-product analysis population band."""

    zeros = rows.addresses.new_zeros(rows.values.shape[0])
    return PackedCoefficientRowBoundary(
        coordinate_law="declared_finite_product_analysis_band",
        projection_family_ids=torch.full_like(
            zeros,
            REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
        ),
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


def _mixed_radix_coordinates(
    count: int,
    extents: torch.Tensor,
) -> torch.Tensor:
    remaining = torch.arange(count, dtype=torch.int64, device=extents.device)
    parts: list[torch.Tensor] = []
    for axis in reversed(range(extents.shape[0])):
        parts.append(torch.remainder(remaining, extents[axis]))
        remaining = torch.div(remaining, extents[axis], rounding_mode="floor")
    return torch.stack(tuple(reversed(parts)), dim=1)


def _mixed_radix_ordinals(
    coordinates: torch.Tensor,
    extents: torch.Tensor,
) -> torch.Tensor:
    ordinals = coordinates.new_zeros(coordinates.shape[0])
    for axis in range(extents.shape[0]):
        ordinals = ordinals * extents[axis] + coordinates[:, axis]
    return ordinals


def _analysis_blocks_and_roots(
    fields: PackedFiniteProductFields,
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
        fields.domain_extents + block_extents[None] - 1,
        block_extents[None],
        rounding_mode="floor",
    )
    refinement_parts: list[torch.Tensor] = []
    rate_parts: list[torch.Tensor] = []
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
    document_count = fields.document_offsets.shape[0] - 1
    for document in range(document_count):
        local_grid = grid_extents[document]
        block_count = int(torch.prod(local_grid))
        coordinates = _mixed_radix_coordinates(block_count, local_grid)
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
                root_coordinates = _mixed_radix_coordinates(
                    root_count,
                    root_grid,
                )
                local_roots = _mixed_radix_ordinals(
                    temporal_epochs,
                    root_grid,
                )
                root_keys = torch.minimum(
                    (
                        (root_coordinates + 1)
                        * buffered_temporal_extents
                        * block_extents[:temporal_axis_count]
                    ),
                    fields.domain_extents[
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
            device=fields.values.device,
        )
        refinement_parts.append(refinement_coordinates)
        rate_parts.append(
            chirp_rates_q16[document][None].expand(block_count, -1)
        )
        block_root_parts.append(local_roots + root_base)
        block_counts.append(block_count)
        key_parts.append(root_keys.reshape(-1))
        match temporal_axis_count:
            case 0:
                key_offset_parts.append(
                    torch.zeros(
                        root_count + 1,
                        dtype=torch.int64,
                        device=fields.values.device,
                    )
                )
            case _:
                key_offset_parts.append(
                    torch.arange(
                        0,
                        root_count * temporal_axis_count + 1,
                        temporal_axis_count,
                        dtype=torch.int64,
                        device=fields.values.device,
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
        device=fields.values.device,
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
            chirp_rates_q16=torch.cat(rate_parts),
            document_offsets=exclusive_prefix_offsets(
                torch.tensor(
                    block_counts,
                    dtype=torch.int64,
                    device=fields.values.device,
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
    fields: PackedFiniteProductFields,
    root_extents: torch.Tensor,
    axis_digit_counts: tuple[torch.Tensor, ...],
    spacing_numerators: torch.Tensor,
    spacing_denominators: torch.Tensor,
) -> PackedGeometryPayloadRows:
    document_count, rank = fields.domain_extents.shape
    parts: list[torch.Tensor] = []
    for document in range(document_count):
        axis_ordinals = torch.arange(
            rank,
            dtype=torch.int64,
            device=fields.values.device,
        )
        parts.append(
            torch.stack(
                (
                    axis_ordinals,
                    fields.domain_extents[document],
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
                ),
                dim=1,
            )
        )
    return PackedGeometryPayloadRows(
        values=torch.cat(parts),
        document_offsets=torch.arange(
            0,
            document_count * rank + 1,
            rank,
            dtype=torch.int64,
            device=fields.values.device,
        ),
    )


def _source_order_values(
    serialized_values: torch.Tensor,
    serialized_source_positions: torch.Tensor,
) -> torch.Tensor:
    source_values = torch.empty_like(serialized_values)
    source_values.index_copy_(
        0,
        serialized_source_positions,
        serialized_values,
    )
    return source_values


def prepare_complete_finite_product_chirplet_documents(
    fields: PackedFiniteProductFields,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor,
    temporal_axis_count: int,
    temporal_root_block_extents: torch.Tensor,
    address_column_count: int,
    axis_spacing_numerators: torch.Tensor,
    axis_spacing_denominators: torch.Tensor,
    additional_synthesis_geometry: PackedGeometryPayloadRows,
    *,
    support_rms_law: str,
    descriptor_width: int,
) -> PackedFiniteProductChirpletDocuments:
    """Apply one support-RMS-bound finite-product analysis/lowering."""

    extents = block_extents.to(dtype=torch.int64, device=fields.values.device)
    rates = chirp_rates_q16.to(dtype=torch.int64, device=fields.values.device)
    document_count = fields.document_offsets.shape[0] - 1
    match rates.ndim:
        case 1:
            rates = rates[None].expand(document_count, -1)
        case 2:
            pass
        case unsupported:
            raise TypeError(f"chirp-rate relation must have rank one or two, got {unsupported}")
    root_block_extents = temporal_root_block_extents.to(
        dtype=torch.int64,
        device=fields.values.device,
    )
    blocks, root_spans, root_extents = _analysis_blocks_and_roots(
        fields,
        extents,
        rates,
        temporal_axis_count,
        root_block_extents,
    )
    match support_rms_law:
        case "document_coefficient_row_l2_rms_v1":
            analyzed = analyze_finite_product_chirplets(fields, blocks, extents)
        case unsupported:
            raise TypeError(
                "unsupported finite-product support RMS law "
                f"{unsupported!r}"
            )
    event_parts: list[torch.Tensor] = []
    event_counts: list[int] = []
    stage_counts: list[int] = []
    digit_counts: list[torch.Tensor] = []
    for document in range(document_count):
        schedule = dyadic_product_schedule(
            root_extents[document],
            temporal_axis_count,
        )
        events = refinement_schedule_event_rows(schedule)
        event_parts.append(events)
        event_counts.append(events.shape[0])
        stage_counts.append(schedule.stage_event_offsets.shape[0] - 1)
        digit_counts.append(
            torch.bincount(
                schedule.stage_event_axis_ids,
                minlength=fields.domain_extents.shape[1],
            )
        )
    stage_count_tensor = torch.tensor(
        stage_counts,
        dtype=torch.int64,
        device=fields.values.device,
    )
    row_documents = torch.repeat_interleave(
        torch.arange(document_count, device=fields.values.device),
        analyzed.document_offsets.diff(),
    )
    explicit = explicit_finite_product_chirplet_documents(
        analyzed,
        fields.runtime_scalar_counts * 2,
        stage_count_tensor.index_select(0, row_documents),
        address_column_count,
    )
    prepared = lower_declared_chirplet_documents(
        explicit,
        root_spans,
        torch.full(
            (document_count,),
            temporal_axis_count,
            dtype=torch.int64,
            device=fields.values.device,
        ),
        _axis_geometry(
            fields,
            root_extents,
            tuple(digit_counts),
            axis_spacing_numerators,
            axis_spacing_denominators,
        ),
        stage_count_tensor,
        PackedGeometryPayloadRows(
            values=torch.cat(event_parts),
            document_offsets=exclusive_prefix_offsets(
                torch.tensor(
                    event_counts,
                    dtype=torch.int64,
                    device=fields.values.device,
                )
            ),
        ),
        _finite_product_synthesis_geometry(
            extents,
            temporal_axis_count,
            additional_synthesis_geometry,
        ),
        descriptor_width=descriptor_width,
    )
    rows = prepared.rows
    live = (
        torch.arange(rows.values.shape[1], device=rows.values.device)[None]
        < rows.valid_counts[:, None]
    )
    row_energy = (
        rows.values.to(torch.float32).square() * live.to(torch.float32)
    ).sum(1)
    complete_energy = sum_by(row_energy, rows.document_ids, document_count)
    complete_counts = rows.document_offsets.diff()
    # Express each row's epsilon/ZTC support against the complete-document RMS
    # of row L2 norms. Complex quadrature and runtime channels are value lanes,
    # so 2C cannot rescale the shared epsilon coordinate.
    support_rms = analyzed.support_rms
    serialized_log_epsilon = torch.log(
        (
            row_energy.sqrt()
            / support_rms.index_select(0, rows.document_ids)
        ).clamp_min(torch.finfo(torch.float32).tiny)
    )
    intrinsic_graph = refinement_graph(
        index=prepared.refinement_index,
        coefficient_mandatory=torch.zeros_like(
            serialized_log_epsilon,
            dtype=torch.bool,
        ),
        coefficient_own_log_epsilon=_source_order_values(
            serialized_log_epsilon,
            prepared.refinement_index.coefficient_row_positions,
        ),
        coefficient_child_log_priority=_source_order_values(
            serialized_log_epsilon,
            prepared.refinement_index.coefficient_row_positions,
        ),
    )
    return PackedFiniteProductChirpletDocuments(
        rows=rows,
        geometry=prepared.geometry,
        intrinsic_graph=intrinsic_graph,
        address_column_counts=torch.full(
            (document_count,),
            address_column_count,
            dtype=torch.int64,
            device=fields.values.device,
        ),
        blocks=blocks,
        block_extents=extents,
        domain_extents=fields.domain_extents,
        padded_domain_extents=analyzed.padded_domain_extents,
        runtime_scalar_counts=fields.runtime_scalar_counts,
        complete_coefficient_counts=complete_counts,
        complete_coefficient_energy=complete_energy,
        support_rms=support_rms,
    )


__all__ = [
    "PackedFiniteProductChirpletDocuments",
    "finite_product_chirplet_coefficient_row_boundary",
    "prepare_complete_finite_product_chirplet_documents",
]
