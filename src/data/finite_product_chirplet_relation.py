"""Invariant task-space measurements for finite-product chirplet sources."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .finite_product_chirplet import (
    FiniteProductChirpletSynthesisAccumulator,
    accumulate_finite_product_chirplet_synthesis_span_,
    allocate_finite_product_chirplet_synthesis_accumulator,
    finite_product_block_coordinates,
)
from .finite_product_chirplet_documents import (
    FiniteProductSourceDocumentPlan,
)
from .basis_rows import (
    PackedBasisLayout,
)
from .product_refinement import (
    mixed_radix_coordinates,
    mixed_radix_ordinals,
)
from .sampled_fields import (
    PackedSampledFieldGeometry,
    PackedSampledFields,
)
from .source_sampling import (
    exclusive_prefix_offsets,
    packed_owner_ids,
)
from .task_metric_relation import (
    BasisCoefficientMetricCover,
    NormalizedGroupHistogramCounts,
    TaskBasisCoefficientMetricSummary,
    TaskMetricRelation,
    TaskMetricTable,
    accumulate_normalized_group_histogram_counts_,
    allocate_normalized_group_histogram_counts,
    finalize_normalized_group_histogram_kl,
    task_basis_coordinate_metric_relation,
)


class FiniteProductChirpletEvaluationAccumulator(NamedTuple):
    """One source-neutral decoder-span consumer for every finite product."""

    source_plan: FiniteProductSourceDocumentPlan
    block_extents: torch.Tensor
    temporal_axis_names: tuple[str, ...]
    temporal_extents: torch.Tensor
    group_offsets: torch.Tensor
    group_documents: torch.Tensor
    group_temporal_blocks: torch.Tensor
    scalar_counts: torch.Tensor
    squared_error: torch.Tensor
    histogram_counts: NormalizedGroupHistogramCounts
    synthesis: FiniteProductChirpletSynthesisAccumulator


class FiniteProductChirpletEvaluationSummary(NamedTuple):
    """Final source-local products of one decoder span sweep."""

    coefficient_time: TaskMetricTable
    reconstruction: PackedSampledFields


def finite_product_chirplet_metric_coordinate_scales(
    layout: PackedBasisLayout,
) -> torch.Tensor:
    document_count = layout.rows.document_offsets.shape[0] - 1
    scales = torch.zeros(
        document_count,
        layout.rows.addresses.shape[1],
        dtype=torch.float64,
        device=layout.rows.addresses.device,
    )
    for begin in range(0, layout.rows.addresses.shape[0], 65536):
        row_slice = slice(
            begin,
            min(begin + 65536, layout.rows.addresses.shape[0]),
        )
        coordinates = layout.rows.addresses[row_slice].to(torch.float64)
        document_ids = layout.rows.document_ids[row_slice]
        scales = scales.scatter_reduce(
            0,
            document_ids[:, None].expand_as(coordinates),
            coordinates.abs(),
            reduce="amax",
            include_self=True,
        )
    return scales.clamp_min(1.0)


def _temporal_group_relation(
    field_geometry: PackedSampledFieldGeometry,
    block_extents: torch.Tensor,
    temporal_axis_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compile the compact document/time-block relation in C-order."""

    temporal_extents = torch.div(
        field_geometry.domain_extents[:, :temporal_axis_count]
        + block_extents[:, :temporal_axis_count]
        - 1,
        block_extents[:, :temporal_axis_count],
        rounding_mode="floor",
    )
    match temporal_axis_count:
        case 0:
            group_counts = torch.ones(
                field_geometry.domain_extents.shape[0],
                dtype=torch.int64,
                device=block_extents.device,
            )
        case _:
            group_counts = temporal_extents.prod(1)
    group_offsets = exclusive_prefix_offsets(group_counts)
    document_ids = packed_owner_ids(group_offsets)
    local_ordinals = (
        torch.arange(
            document_ids.shape[0],
            dtype=torch.int64,
            device=block_extents.device,
        )
        - group_offsets.index_select(0, document_ids)
    )
    temporal_blocks = mixed_radix_coordinates(
        local_ordinals,
        temporal_extents.index_select(0, document_ids),
    )
    return temporal_extents, group_offsets, document_ids, temporal_blocks


def _temporal_groups_for_rows(
    temporal_blocks: torch.Tensor,
    document_ids: torch.Tensor,
    temporal_extents: torch.Tensor,
    group_offsets: torch.Tensor,
) -> torch.Tensor:
    local_ordinals = mixed_radix_ordinals(
        temporal_blocks,
        temporal_extents.index_select(0, document_ids),
    )
    return group_offsets.index_select(0, document_ids) + local_ordinals


def allocate_finite_product_chirplet_evaluation_accumulator(
    source_plan: FiniteProductSourceDocumentPlan,
    complete_layout: PackedBasisLayout,
    decoded_geometry: object,
    *,
    temporal_axis_names: tuple[str, ...],
) -> FiniteProductChirpletEvaluationAccumulator:
    """Allocate compact temporal metrics and the required sampled-field state.

    Block ordinals are resolved through the source-declared finite-product
    support relation.  Consequently ``T=1`` and ``T=2`` differ only in the
    number of temporal coordinate columns.  No motion or pulse branch enters
    either accumulation law.
    """

    synthesis = allocate_finite_product_chirplet_synthesis_accumulator(
        decoded_geometry,
        complete_layout,
    )
    functional = synthesis.functional
    block_extents = torch.stack(
        tuple(
            functional.block_extent_values[
                int(functional.axis_document_offsets[document]) : int(
                    functional.axis_document_offsets[document + 1]
                )
            ]
            for document in range(
                functional.axis_document_offsets.shape[0] - 1
            )
        )
    )
    temporal_axis_count = len(temporal_axis_names)
    (
        temporal_extents,
        group_offsets,
        group_documents,
        group_temporal_blocks,
    ) = _temporal_group_relation(
        source_plan.field_geometry,
        block_extents,
        temporal_axis_count,
    )
    group_count = group_documents.shape[0]
    scalar_counts = torch.zeros(
        group_count,
        dtype=torch.int64,
        device=complete_layout.rows.addresses.device,
    )
    return FiniteProductChirpletEvaluationAccumulator(
        source_plan=source_plan,
        block_extents=block_extents,
        temporal_axis_names=temporal_axis_names,
        temporal_extents=temporal_extents,
        group_offsets=group_offsets,
        group_documents=group_documents,
        group_temporal_blocks=group_temporal_blocks,
        scalar_counts=scalar_counts,
        squared_error=torch.zeros(
            group_count,
            dtype=torch.float64,
            device=complete_layout.rows.addresses.device,
        ),
        histogram_counts=allocate_normalized_group_histogram_counts(
            complete_layout.rows.addresses,
            group_count,
        ),
        synthesis=synthesis,
    )


def accumulate_finite_product_chirplet_evaluation_span_(
    accumulator: FiniteProductChirpletEvaluationAccumulator,
    cover: BasisCoefficientMetricCover,
) -> None:
    """Consume one decoder-owned coefficient span exactly once."""

    match cover.layout:
        case PackedBasisLayout(rows=rows):
            pass
    temporal_axis_count = len(accumulator.temporal_axis_names)
    temporal_blocks = finite_product_block_coordinates(
        rows.addresses[:, 0],
        rows.document_ids,
        accumulator.source_plan.field_geometry.domain_extents,
        accumulator.block_extents,
    )[:, :temporal_axis_count]
    groups = _temporal_groups_for_rows(
        temporal_blocks,
        rows.document_ids,
        accumulator.temporal_extents,
        accumulator.group_offsets,
    )
    accumulator.scalar_counts.index_add_(0, groups, rows.valid_counts)
    accumulator.squared_error.index_add_(0, groups, cover.squared_error)
    lanes = torch.arange(
        cover.target_values.shape[1],
        dtype=torch.int64,
        device=cover.target_values.device,
    )
    live = lanes[None] < rows.valid_counts[:, None]
    accumulate_normalized_group_histogram_counts_(
        accumulator.histogram_counts,
        cover.target_values[live],
        cover.reconstruction_values[live],
        groups[:, None].expand_as(live)[live],
        cover.population_sigmas[:, None].expand_as(live)[live],
    )
    accumulate_finite_product_chirplet_synthesis_span_(
        accumulator.synthesis,
        cover.reconstruction_values,
        cover.layout,
    )


def merge_finite_product_chirplet_evaluation_accumulator_(
    destination: FiniteProductChirpletEvaluationAccumulator,
    source: FiniteProductChirpletEvaluationAccumulator,
) -> None:
    """Merge two disjoint decoder-span folds without replaying their rows."""

    destination.scalar_counts.add_(source.scalar_counts)
    destination.squared_error.add_(source.squared_error)
    destination.histogram_counts.target.add_(source.histogram_counts.target)
    destination.histogram_counts.reconstruction.add_(
        source.histogram_counts.reconstruction
    )
    destination.synthesis.reconstructed.values.add_(
        source.synthesis.reconstructed.values
    )


def finalize_finite_product_chirplet_evaluation_accumulator(
    accumulator: FiniteProductChirpletEvaluationAccumulator,
) -> FiniteProductChirpletEvaluationSummary:
    """Finalize coefficient-time state and return the synthesized field."""

    scalar_counts = accumulator.scalar_counts
    squared_error = accumulator.squared_error
    occupied = scalar_counts > 0
    scalar_counts = scalar_counts[occupied]
    squared_error = squared_error[occupied]
    histogram_kl = finalize_normalized_group_histogram_kl(
        accumulator.histogram_counts
    )[occupied]
    scalar_counts_float = scalar_counts.to(torch.float64)
    group_documents = accumulator.group_documents[occupied]
    temporal_samples = (
        accumulator.group_temporal_blocks[occupied]
        * accumulator.block_extents.index_select(
            0,
            group_documents,
        )[:, : len(accumulator.temporal_axis_names)]
    )
    return FiniteProductChirpletEvaluationSummary(
        coefficient_time=TaskMetricTable(
            name="coefficient_time",
            axis_names=("source_identity",) + accumulator.temporal_axis_names,
            axis_coordinates=torch.cat(
                (
                    accumulator.source_plan.source_identities.index_select(
                        0,
                        group_documents,
                    )[:, None],
                    temporal_samples,
                ),
                dim=1,
            ),
            metric_names=(
                "decoder_present_coefficient_mse",
                "decoder_present_coefficient_histogram_kl",
            ),
            metric_columns=torch.stack(
                (
                    squared_error / scalar_counts_float.clamp_min(1.0),
                    histogram_kl,
                ),
                dim=1,
            ),
        ),
        reconstruction=accumulator.synthesis.reconstructed,
    )


def finite_product_chirplet_task_metric_relation(
    source_identities: torch.Tensor,
    coefficient_summary: TaskBasisCoefficientMetricSummary,
    evaluation_summary: FiniteProductChirpletEvaluationSummary,
    *,
    basis_name: str,
    retained_population_tables: tuple[str, ...] = (
        "document",
        "coefficient_error_covariance",
        "coefficient_component_histogram",
    ),
) -> TaskMetricRelation:
    """Apply one support/value/rate relation to every finite-product basis.

    Sources own the meaning and names of their explicit address columns.  The
    support algebra, selection/autoencoding decomposition, normalized component
    histogram, and error covariance are otherwise identical for every domain
    rank and every temporal-axis count.
    """

    return task_basis_coordinate_metric_relation(
        coefficient_summary,
        source_identities,
        basis_name=basis_name,
        scalar_axis_name="scalar_lane",
        retained_population_tables=retained_population_tables,
        additional_tables=(evaluation_summary.coefficient_time,),
    )


__all__ = [
    "FiniteProductChirpletEvaluationAccumulator",
    "FiniteProductChirpletEvaluationSummary",
    "accumulate_finite_product_chirplet_evaluation_span_",
    "allocate_finite_product_chirplet_evaluation_accumulator",
    "finalize_finite_product_chirplet_evaluation_accumulator",
    "finite_product_chirplet_metric_coordinate_scales",
    "finite_product_chirplet_task_metric_relation",
    "merge_finite_product_chirplet_evaluation_accumulator_",
]
