"""Invariant task-space measurements for finite-product chirplet sources."""

from __future__ import annotations

import torch

from .finite_product_chirplet_documents import (
    FiniteProductChirpletSourceEvidence,
)
from .header import (
    PackedBasisLayout,
    PackedBasisRows,
    SelectedTaskBasisDocuments,
    TaskMetricRelation,
    TaskMetricTable,
    basis_coefficient_union,
    basis_row_group_histogram_kl,
    basis_scalar_histogram_kl,
    finite_product_block_coordinates,
    primary_task_basis_document_metrics,
    sum_by,
    weighted_grouped_coordinate_covariance,
)


def _document_coordinate_scales(
    coordinates: torch.Tensor,
    document_ids: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    scales = torch.zeros(
        document_count,
        coordinates.shape[1],
        dtype=torch.float32,
        device=coordinates.device,
    )
    return scales.scatter_reduce(
        0,
        document_ids[:, None].expand_as(coordinates),
        coordinates.to(torch.float32).abs(),
        reduce="amax",
        include_self=True,
    ).clamp_min(1.0)


def finite_product_chirplet_temporal_metric_table(
    source_evidence: FiniteProductChirpletSourceEvidence,
    source_identities: torch.Tensor,
    task_target_rows: PackedBasisRows,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
    *,
    temporal_axis_names: tuple[str, ...],
) -> TaskMetricTable:
    """Measure coefficient quality over every declared temporal coordinate.

    Block ordinals are resolved through the source-declared finite-product
    support relation.  Consequently ``T=1`` and ``T=2`` differ only in the
    number of retained temporal coordinate columns; channel lanes never enter
    this grouping relation.
    """

    scalar_capacity = task_target_rows.values.shape[1]
    union = basis_coefficient_union(
        task_target_rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    temporal_axis_count = len(temporal_axis_names)
    temporal_blocks = finite_product_block_coordinates(
        union.addresses[:, 0],
        union.document_ids,
        source_evidence.field_geometry.domain_extents,
        source_evidence.block_extents,
    )[:, :temporal_axis_count]
    temporal_samples = (
        temporal_blocks
        * source_evidence.block_extents[None, :temporal_axis_count]
    )
    group_coordinates, groups = torch.unique(
        torch.cat((union.document_ids[:, None], temporal_samples), dim=1),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    group_count = group_coordinates.shape[0]
    target_present = union.target_present.to(torch.int64)
    reconstruction_present = union.reconstruction_present.to(torch.int64)
    matched_present = (
        union.target_present & union.reconstruction_present
    ).to(torch.int64)
    target_rows = sum_by(target_present, groups, group_count)
    reconstruction_rows = sum_by(
        reconstruction_present,
        groups,
        group_count,
    )
    matched_rows = sum_by(matched_present, groups, group_count)
    scalar_counts = sum_by(
        union.scalar_counts,
        groups,
        group_count,
    )
    histogram_kl = basis_row_group_histogram_kl(
        union,
        complete_layout,
        groups,
        group_count=group_count,
    )
    target_rows_float = target_rows.to(torch.float64)
    reconstruction_rows_float = reconstruction_rows.to(torch.float64)
    matched_rows_float = matched_rows.to(torch.float64)
    scalar_counts_float = scalar_counts.to(torch.float64)
    group_documents = group_coordinates[:, 0]
    return TaskMetricTable(
        name="coefficient_time",
        axis_names=("source_identity",) + temporal_axis_names,
        axis_coordinates=torch.cat(
            (
                source_identities.index_select(
                    0,
                    group_documents,
                )[:, None],
                group_coordinates[:, 1:],
            ),
            dim=1,
        ),
        metric_names=(
            "autoencoding_coefficient_mse",
            "support_recall",
            "support_precision",
            "coefficient_histogram_kl",
        ),
        metric_columns=torch.stack(
            (
                sum_by(union.squared_error, groups, group_count)
                / scalar_counts_float.clamp_min(1.0),
                matched_rows_float / target_rows_float.clamp_min(1.0),
                matched_rows_float
                / reconstruction_rows_float.clamp_min(1.0),
                histogram_kl,
            ),
            dim=1,
        ),
    )


def finite_product_chirplet_task_metric_relation(
    source_evidence: FiniteProductChirpletSourceEvidence,
    source_identities: torch.Tensor,
    target: SelectedTaskBasisDocuments,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
    *,
    basis_name: str,
    address_names: tuple[str, ...],
    retained_population_tables: tuple[str, ...] = (
        "document",
        "coefficient_error_covariance",
        "coefficient_component_histogram",
    ),
    additional_tables: tuple[TaskMetricTable, ...] = (),
) -> TaskMetricRelation:
    """Apply one support/value/rate relation to every finite-product basis.

    Sources own the meaning and names of their explicit address columns.  The
    support union, selection/autoencoding decomposition, normalized component
    histogram, and error covariance are otherwise identical for every domain
    rank and every temporal-axis count.
    """

    scalar_capacity = conditioning_rows.values.shape[1]
    document_count = source_identities.shape[0]
    active_scalar_counts = source_evidence.field_geometry.runtime_scalar_counts * 2
    complete_scalar_counts = (
        target.complete.coefficient_counts * active_scalar_counts
    )
    primary_metrics = primary_task_basis_document_metrics(
        target,
        conditioning_rows,
        conditioning_energy,
        reconstruction,
        complete_layout,
        complete_scalar_counts,
    )
    task_union = primary_metrics.task_union
    coordinate_scales = _document_coordinate_scales(
        task_union.addresses,
        task_union.document_ids,
        document_count,
    )
    covariance_names, covariance = weighted_grouped_coordinate_covariance(
        task_union.squared_error,
        task_union.document_ids,
        task_union.addresses.to(torch.float32)
        / coordinate_scales.index_select(0, task_union.document_ids),
        address_names,
        group_count=document_count,
        metric_name_prefix="coefficient_error_covariance_",
    )
    histogram_documents, histogram_lanes, histogram_kl = (
        basis_scalar_histogram_kl(
            task_union,
            complete_layout,
            active_scalar_counts,
            scalar_capacity=scalar_capacity,
        )
    )
    return TaskMetricRelation(
        basis_name=basis_name,
        retained_population_tables=retained_population_tables,
        tables=(
            TaskMetricTable(
                name="document",
                axis_names=("source_identity",),
                axis_coordinates=source_identities[:, None],
                metric_names=primary_metrics.metric_names,
                metric_columns=primary_metrics.metric_columns,
            ),
            TaskMetricTable(
                name="coefficient_error_covariance",
                axis_names=("source_identity",),
                axis_coordinates=source_identities[:, None],
                metric_names=covariance_names,
                metric_columns=covariance,
            ),
            TaskMetricTable(
                name="coefficient_component_histogram",
                axis_names=("source_identity", "scalar_lane"),
                axis_coordinates=torch.stack(
                    (
                        source_identities.index_select(
                            0,
                            histogram_documents,
                        ),
                        histogram_lanes,
                    ),
                    dim=1,
                ),
                metric_names=("coefficient_histogram_kl",),
                metric_columns=histogram_kl[:, None],
            ),
        )
        + additional_tables,
    )


__all__ = [
    "finite_product_chirplet_task_metric_relation",
    "finite_product_chirplet_temporal_metric_table",
]
