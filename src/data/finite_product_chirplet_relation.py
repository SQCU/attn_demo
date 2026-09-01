"""Invariant task-space measurements for finite-product chirplet sources."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .finite_product_chirplet import (
    FiniteProductChirpletSynthesisAccumulator,
    accumulate_finite_product_chirplet_synthesis_span_,
    allocate_finite_product_chirplet_synthesis_accumulator,
)
from .basis_rows import (
    PackedBasisLayout,
)
from .sampled_fields import (
    PackedSampledFields,
)
from .source_sampling import (
    exclusive_prefix_offsets,
    packed_owner_ids,
    packed_owner_local_positions,
)
from .task_metric_relation import (
    BasisCoefficientMetricCover,
    GroupedCoefficientCoverMetricAccumulator,
    PackedTaskMetricCoordinateRows,
    TaskBasisCoefficientMetricSummary,
    TaskMetricRelation,
    TaskMetricTable,
    accumulate_grouped_coefficient_cover_metric_,
    allocate_grouped_coefficient_cover_metric_accumulator,
    finalize_grouped_coefficient_cover_metric_accumulator,
    mixed_radix_ordinals_from_task_metric_coordinate_rows,
    prepend_packed_task_metric_coordinate_column,
    select_packed_task_metric_coordinate_rows,
    task_basis_coordinate_metric_relation,
    task_metric_coordinate_rows_from_mixed_radix_ordinals,
)


class FiniteProductChirpletEvaluationAccumulator(NamedTuple):
    """One source-neutral decoder-span consumer for every finite product."""

    source_identities: torch.Tensor
    support_axis_names: tuple[str, ...]
    temporal_axis_names: tuple[str, ...]
    axis_grid_extent_values: torch.Tensor
    axis_document_offsets: torch.Tensor
    axis_counts: torch.Tensor
    temporal_axis_counts: torch.Tensor
    group_offsets: torch.Tensor
    group_documents: torch.Tensor
    group_temporal_samples: PackedTaskMetricCoordinateRows
    metric: GroupedCoefficientCoverMetricAccumulator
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


def allocate_finite_product_chirplet_evaluation_accumulator(
    source_identities: torch.Tensor,
    complete_layout: PackedBasisLayout,
    decoded_geometry: object,
    *,
    support_axis_names: tuple[str, ...],
    temporal_axis_names: tuple[str, ...],
) -> FiniteProductChirpletEvaluationAccumulator:
    """Allocate compact temporal metrics and the required sampled-field state.

    Block ordinals are resolved through the source-declared ragged axis
    relation. Different per-document ``R`` and ``T`` values change only the
    packed coordinate counts; no dense axis row, padding, or source branch
    enters the accumulation law.
    """

    synthesis = allocate_finite_product_chirplet_synthesis_accumulator(
        decoded_geometry,
        complete_layout,
    )
    functional = synthesis.functional
    axis_offsets = functional.axis_document_offsets
    axis_counts = axis_offsets.diff()
    axis_documents = packed_owner_ids(axis_offsets)
    axis_local_positions = packed_owner_local_positions(
        axis_offsets,
        axis_documents,
    )
    axis_grid_extent_values = torch.div(
        functional.domain_extent_values
        + functional.block_extent_values
        - 1,
        functional.block_extent_values,
        rounding_mode="floor",
    )
    temporal_axes = axis_local_positions < (
        functional.temporal_axis_counts.index_select(0, axis_documents)
    )
    group_counts = torch.ones(
        axis_counts.shape[0],
        dtype=torch.int64,
        device=axis_counts.device,
    ).scatter_reduce(
        0,
        axis_documents[temporal_axes],
        axis_grid_extent_values[temporal_axes],
        reduce="prod",
        include_self=True,
    )
    group_offsets = exclusive_prefix_offsets(group_counts)
    group_documents = packed_owner_ids(group_offsets)
    group_ordinals = packed_owner_local_positions(
        group_offsets,
        group_documents,
    )
    group_temporal_blocks = task_metric_coordinate_rows_from_mixed_radix_ordinals(
        group_ordinals,
        group_documents,
        axis_grid_extent_values,
        axis_offsets,
        functional.temporal_axis_counts,
        functional.temporal_axis_counts,
        len(support_axis_names),
    )
    group_coordinate_rows = packed_owner_ids(
        group_temporal_blocks.row_offsets
    )
    group_coordinate_documents = group_documents.index_select(
        0,
        group_coordinate_rows,
    )
    group_axis_positions = group_temporal_blocks.axis_positions
    group_temporal_samples = group_temporal_blocks._replace(
        values=(
            group_temporal_blocks.values
            * functional.block_extent_values.index_select(
                0,
                axis_offsets.index_select(0, group_coordinate_documents)
                + group_axis_positions,
            )
        )
    )
    group_count = group_documents.shape[0]
    return FiniteProductChirpletEvaluationAccumulator(
        source_identities=source_identities,
        support_axis_names=support_axis_names,
        temporal_axis_names=temporal_axis_names,
        axis_grid_extent_values=axis_grid_extent_values,
        axis_document_offsets=axis_offsets,
        axis_counts=axis_counts,
        temporal_axis_counts=functional.temporal_axis_counts,
        group_offsets=group_offsets,
        group_documents=group_documents,
        group_temporal_samples=group_temporal_samples,
        metric=allocate_grouped_coefficient_cover_metric_accumulator(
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
    block_coordinates = task_metric_coordinate_rows_from_mixed_radix_ordinals(
        rows.addresses[:, 0],
        rows.document_ids,
        accumulator.axis_grid_extent_values,
        accumulator.axis_document_offsets,
        accumulator.axis_counts,
        accumulator.temporal_axis_counts,
        len(accumulator.support_axis_names),
    )
    groups = accumulator.group_offsets.index_select(
        0,
        rows.document_ids,
    ) + mixed_radix_ordinals_from_task_metric_coordinate_rows(
        block_coordinates,
        rows.document_ids,
        accumulator.axis_grid_extent_values,
        accumulator.axis_document_offsets,
        len(accumulator.support_axis_names),
    )
    accumulate_grouped_coefficient_cover_metric_(
        accumulator.metric,
        cover,
        groups,
    )
    accumulate_finite_product_chirplet_synthesis_span_(
        accumulator.synthesis,
        cover.reconstruction_values,
        cover.layout,
    )


def finalize_finite_product_chirplet_evaluation_accumulator(
    accumulator: FiniteProductChirpletEvaluationAccumulator,
) -> FiniteProductChirpletEvaluationSummary:
    """Finalize coefficient-time state and return the synthesized field."""

    metric = finalize_grouped_coefficient_cover_metric_accumulator(
        accumulator.metric
    )
    group_positions = metric.group_positions
    group_documents = accumulator.group_documents.index_select(
        0,
        group_positions,
    )
    temporal_samples = select_packed_task_metric_coordinate_rows(
        accumulator.group_temporal_samples,
        group_positions,
    )
    return FiniteProductChirpletEvaluationSummary(
        coefficient_time=TaskMetricTable(
            name="coefficient_time",
            axis_names=("source_identity",) + accumulator.temporal_axis_names,
            axis_coordinates=prepend_packed_task_metric_coordinate_column(
                accumulator.source_identities.index_select(
                    0,
                    group_documents,
                ),
                temporal_samples,
            ),
            metric_names=(
                "decoder_present_coefficient_mse",
                "decoder_present_coefficient_histogram_kl",
            ),
            metric_columns=torch.stack(
                (
                    metric.decoder_present_coefficient_mse,
                    metric.decoder_present_coefficient_histogram_kl,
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
]
