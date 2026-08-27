"""Invariant task-space measurements for finite-product chirplet sources."""

from __future__ import annotations

import torch

from .basis_rows import PackedBasisRows
from .task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
    basis_coefficient_document_metrics,
    basis_coefficient_union,
    basis_coordinate_error_covariance,
    basis_scalar_histogram_kl,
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


def finite_product_chirplet_task_metric_relation(
    target,
    metric_target_rows: PackedBasisRows,
    metric_target_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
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

    scalar_capacity = metric_target_rows.values.shape[1]
    union = basis_coefficient_union(
        metric_target_rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    document_count = target.source_identities.shape[0]
    complete_union = basis_coefficient_union(
        target.complete_rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    total_squared_error = sum_by(
        complete_union.squared_error,
        complete_union.document_ids,
        document_count,
    )
    policy_rejection_squared_error = (
        target.complete_coefficient_energy
        - metric_target_energy
    )
    active_scalar_counts = target.runtime_scalar_counts * 2
    complete_scalar_counts = (
        target.complete_coefficient_counts * active_scalar_counts
    ).to(torch.float32)
    document_names, document_columns, _ = (
        basis_coefficient_document_metrics(
            union,
            document_count=document_count,
            complete_coefficient_rows=target.complete_coefficient_counts,
            complete_scalar_counts=complete_scalar_counts,
            policy_rejection_squared_error=policy_rejection_squared_error,
            total_squared_error=total_squared_error,
        )
    )
    coordinate_scales = _document_coordinate_scales(
        union.addresses,
        union.document_ids,
        document_count,
    )
    covariance_names, covariance = basis_coordinate_error_covariance(
        union,
        union.addresses.to(torch.float32)
        / coordinate_scales.index_select(0, union.document_ids),
        address_names,
        document_count=document_count,
    )
    histogram_documents, histogram_lanes, histogram_kl = (
        basis_scalar_histogram_kl(
            union,
            target.coefficient_rms,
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
                            union.document_ids,
                        )[:, None],
                        union.root_span_positions[:, None],
                        union.addresses,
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
                        union.target_present.to(torch.float32),
                        union.reconstruction_present.to(torch.float32),
                        union.squared_error,
                    ),
                    dim=1,
                ),
            ),
        )
        + additional_tables,
    )


__all__ = ["finite_product_chirplet_task_metric_relation"]
