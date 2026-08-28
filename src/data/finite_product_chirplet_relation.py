"""Invariant task-space measurements for finite-product chirplet sources."""

from __future__ import annotations

import torch

from .basis_rows import PackedBasisLayout, PackedBasisRows
from .finite_product_chirplet import finite_product_block_coordinates
from .task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
    basis_coefficient_document_metrics,
    basis_coefficient_union,
    basis_coefficient_union_population_sigmas,
    basis_coordinate_error_covariance,
    basis_scalar_histogram_kl,
    normalized_group_histogram_kl,
    sum_by,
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
    target,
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
        target.domain_extents,
        target.block_extents,
    )[:, :temporal_axis_count]
    temporal_samples = (
        temporal_blocks
        * target.block_extents[None, :temporal_axis_count]
    )
    group_coordinates, groups = torch.unique(
        torch.cat((union.document_ids[:, None], temporal_samples), dim=1),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    group_count = group_coordinates.shape[0]
    target_present = union.target_present.to(torch.float32)
    reconstruction_present = union.reconstruction_present.to(torch.float32)
    matched_present = (
        union.target_present & union.reconstruction_present
    ).to(torch.float32)
    target_rows = sum_by(target_present, groups, group_count)
    reconstruction_rows = sum_by(
        reconstruction_present,
        groups,
        group_count,
    )
    matched_rows = sum_by(matched_present, groups, group_count)
    scalar_counts = sum_by(
        union.scalar_counts.to(torch.float32),
        groups,
        group_count,
    )
    lanes = torch.arange(scalar_capacity, device=union.target_values.device)
    live = lanes[None] < union.scalar_counts[:, None]
    scalar_groups = groups[:, None].expand_as(live)[live]
    row_sigmas = basis_coefficient_union_population_sigmas(
        union,
        complete_layout,
    )
    histogram_kl = normalized_group_histogram_kl(
        union.target_values[:, :scalar_capacity][live],
        union.reconstruction_values[:, :scalar_capacity][live],
        scalar_groups,
        row_sigmas[:, None].expand_as(live)[live],
        group_count=group_count,
    )
    group_documents = group_coordinates[:, 0]
    return TaskMetricTable(
        name="coefficient_time",
        axis_names=("source_identity",) + temporal_axis_names,
        axis_coordinates=torch.cat(
            (
                target.source_identities.index_select(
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
                / scalar_counts.clamp_min(1.0),
                matched_rows / target_rows.clamp_min(1.0),
                matched_rows / reconstruction_rows.clamp_min(1.0),
                histogram_kl,
            ),
            dim=1,
        ),
    )


def finite_product_chirplet_task_metric_relation(
    target,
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
    support union, policy/autoencoding decomposition, normalized component
    histogram, and error covariance are otherwise identical for every domain
    rank and every temporal-axis count.
    """

    scalar_capacity = conditioning_rows.values.shape[1]
    conditioning_union = basis_coefficient_union(
        conditioning_rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    document_count = target.source_identities.shape[0]
    task_union = basis_coefficient_union(
        target.complete_rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    total_squared_error = sum_by(
        task_union.squared_error,
        task_union.document_ids,
        document_count,
    )
    task_population_sigmas = basis_coefficient_union_population_sigmas(
        task_union,
        complete_layout,
    )
    population_normalized_total_squared_error = sum_by(
        task_union.squared_error / task_population_sigmas.square(),
        task_union.document_ids,
        document_count,
    )
    conditioning_reconstruction_squared_error = sum_by(
        conditioning_union.squared_error,
        conditioning_union.document_ids,
        document_count,
    )
    retained_coefficient_rows = torch.bincount(
        conditioning_rows.document_ids,
        minlength=document_count,
    )
    retained_scalar_counts = sum_by(
        conditioning_rows.valid_counts.to(torch.float32),
        conditioning_rows.document_ids,
        document_count,
    )
    policy_rejection_squared_error = (
        target.complete_coefficient_energy
        - conditioning_energy
    )
    active_scalar_counts = target.runtime_scalar_counts * 2
    complete_scalar_counts = (
        target.complete_coefficient_counts * active_scalar_counts
    ).to(torch.float32)
    document_names, document_columns, _ = (
        basis_coefficient_document_metrics(
            task_union,
            document_count=document_count,
            complete_coefficient_rows=target.complete_coefficient_counts,
            complete_scalar_counts=complete_scalar_counts,
            retained_coefficient_rows=retained_coefficient_rows,
            retained_scalar_counts=retained_scalar_counts,
            conditioning_reconstruction_squared_error=(
                conditioning_reconstruction_squared_error
            ),
            policy_rejection_squared_error=policy_rejection_squared_error,
            total_squared_error=total_squared_error,
            population_normalized_total_squared_error=(
                population_normalized_total_squared_error
            ),
        )
    )
    coordinate_scales = _document_coordinate_scales(
        task_union.addresses,
        task_union.document_ids,
        document_count,
    )
    covariance_names, covariance = basis_coordinate_error_covariance(
        task_union,
        task_union.addresses.to(torch.float32)
        / coordinate_scales.index_select(0, task_union.document_ids),
        address_names,
        document_count=document_count,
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
                axis_coordinates=target.source_identities[:, None],
                metric_names=document_names,
                metric_columns=document_columns,
            ),
            TaskMetricTable(
                name="coefficient_error_covariance",
                axis_names=("source_identity",),
                axis_coordinates=target.source_identities[:, None],
                metric_names=covariance_names,
                metric_columns=covariance,
            ),
            TaskMetricTable(
                name="coefficient_component_histogram",
                axis_names=("source_identity", "scalar_lane"),
                axis_coordinates=torch.stack(
                    (
                        target.source_identities.index_select(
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
            TaskMetricTable(
                name="coefficient_union",
                axis_names=(
                    "source_identity",
                    "causal_root_span_position",
                )
                + address_names,
                axis_coordinates=torch.cat(
                    (
                        target.source_identities.index_select(
                            0,
                            task_union.document_ids,
                        )[:, None],
                        task_union.root_span_positions[:, None],
                        task_union.addresses,
                    ),
                    dim=1,
                ),
                metric_names=(
                    "target_present",
                    "reconstruction_present",
                    "squared_error",
                ),
                metric_columns=torch.stack(
                    (
                        task_union.target_present.to(torch.float32),
                        task_union.reconstruction_present.to(torch.float32),
                        task_union.squared_error,
                    ),
                    dim=1,
                ),
            ),
        )
        + additional_tables,
    )


__all__ = [
    "finite_product_chirplet_task_metric_relation",
    "finite_product_chirplet_temporal_metric_table",
]
