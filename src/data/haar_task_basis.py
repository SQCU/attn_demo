"""Atomic Haar coefficient documents lowered through the shared task basis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
import wavelets

from .basis_rows import (
    BasisRejectionPolicy,
    PackedBasisRows,
)
from .haar_coefficient_policy import reject_haar_coefficients
from .haar_coefficient_source import coefficient_batch_haar_relation
from .haar_coefficient_types import PackedHaarDocuments
from .image_serialization import ImageCoefficientSerialization
from .model_tensor_packets import (
    empty_basis_rate_observations,
    task_basis_encoder_packet,
)
from .sources.dragon import (
    open_source as open_dragon_source,
    prepare as prepare_dragon_source,
)
from .task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
    basis_coefficient_document_metrics,
    basis_coefficient_union,
    basis_coordinate_error_covariance,
    basis_scalar_histogram_kl,
    sum_by,
)
from .task_basis_types import PreparedTaskBasisAutoencoding


class HaarTaskBasisConfig(NamedTuple):
    transform: str
    levels: int
    cells_per_brick: int
    ordering: str


def haar_task_basis_config_from_mapping(
    values: Mapping[str, object],
) -> HaarTaskBasisConfig:
    return HaarTaskBasisConfig(
        transform=str(values["transform"]),
        levels=int(values["levels"]),
        cells_per_brick=int(values["cells_per_brick"]),
        ordering=str(values["ordering"]),
    )


def haar_task_metric_relation(
    prepared: PreparedTaskBasisAutoencoding,
    metric_target_rows: PackedBasisRows,
    metric_target_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    union = basis_coefficient_union(
        metric_target_rows,
        reconstruction,
        scalar_capacity=target.channel_capacity,
    )
    document_count = target.heights.shape[0]
    complete_union = basis_coefficient_union(
        target.complete_rows,
        reconstruction,
        scalar_capacity=target.channel_capacity,
    )
    total_error = sum_by(
        complete_union.squared_error,
        complete_union.document_ids,
        document_count,
    )
    rejected = target.complete_coefficient_energy - metric_target_energy
    complete_scalars = (
        target.complete_coefficient_counts * target.channel_counts
    ).to(torch.float32)
    document_names, document_columns, _ = basis_coefficient_document_metrics(
        union,
        document_count=document_count,
        complete_coefficient_rows=target.complete_coefficient_counts,
        complete_scalar_counts=complete_scalars,
        policy_rejection_squared_error=rejected,
        total_squared_error=total_error,
    )
    normalized_coordinates = torch.stack(
        (
            union.addresses[:, 0].to(torch.float32)
            / target.levels.index_select(0, union.document_ids).clamp_min(1),
            union.addresses[:, 1].to(torch.float32)
            / target.heights.index_select(0, union.document_ids).clamp_min(1),
            union.addresses[:, 2].to(torch.float32)
            / target.widths.index_select(0, union.document_ids).clamp_min(1),
            union.addresses[:, 3].to(torch.float32) / 3.0,
        ),
        dim=1,
    )
    covariance_names, covariance = basis_coordinate_error_covariance(
        union,
        normalized_coordinates,
        ("basis_round", "row", "column", "orientation"),
        document_count=document_count,
    )
    histogram_documents, histogram_channels, histogram_kl = (
        basis_scalar_histogram_kl(
            union,
            target.coefficient_rms,
            target.channel_counts,
            scalar_capacity=target.channel_capacity,
        )
    )
    return TaskMetricRelation(
        basis_name="orthonormal_haar_2d_v1",
        retained_population_tables=(
            "document",
            "coefficient_error_covariance",
            "coefficient_component_histogram",
        ),
        tables=(
            TaskMetricTable(
                name="document",
                axis_names=("source_identity",),
                axis_coordinates=target.sample_ids[:, None],
                metric_names=document_names,
                metric_columns=document_columns,
            ),
            TaskMetricTable(
                name="coefficient_error_covariance",
                axis_names=("source_identity",),
                axis_coordinates=target.sample_ids[:, None],
                metric_names=covariance_names,
                metric_columns=covariance,
            ),
            TaskMetricTable(
                name="coefficient_component_histogram",
                axis_names=("source_identity", "channel"),
                axis_coordinates=torch.stack(
                    (
                        target.sample_ids.index_select(0, histogram_documents),
                        histogram_channels,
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
                    "basis_round",
                    "row_ordinal",
                    "column_ordinal",
                    "orientation",
                ),
                axis_coordinates=torch.cat(
                    (
                        target.sample_ids[union.document_ids, None],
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
        ),
    )


def open_haar_task_basis_source(
    task_basis: HaarTaskBasisConfig,
    *,
    model_configuration: Mapping[str, object],
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) :
    match dataset_configuration:
        case {
            "case": "procedural_source_v1",
            "identity": "procedural_dragon_v1",
        }:
            pass
        case values:
            raise TypeError(f"unsupported Haar dataset configuration {values!r}")
    serialization = ImageCoefficientSerialization(
        transform=task_basis.transform,
        levels=task_basis.levels,
        cells_per_brick=task_basis.cells_per_brick,
        ordering=task_basis.ordering,
        variable_depth=False,
    )
    match source_configuration:
        case {
            "case": "dragon_haar_v1",
            "parameters": Mapping() as source_values,
        }:
            source = open_dragon_source(
                config=source_values,
                device=device,
                serialization=serialization,
            )
        case values:
            raise TypeError(f"unsupported Haar source configuration {values!r}")
    return source


def sample_haar_task_basis_source(source, sample_ids: Sequence[int]) -> CoefficientBatch:
    return prepare_dragon_source(
        source,
        tuple(int(value) for value in sample_ids),
    )


def prepare_haar_task_basis_autoencoding(
    source,
    task_basis: HaarTaskBasisConfig,
    model_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    policy: BasisRejectionPolicy,
) -> PreparedTaskBasisAutoencoding:
    identities = tuple(int(value) for value in sample_ids)
    metadata = model_configuration["metadata_rvq"]
    target = reject_haar_coefficients(
        coefficient_batch_haar_relation(
            sample_haar_task_basis_source(source, identities),
            identities,
            descriptor_width=int(metadata["descriptor_width"]),
        ),
        policy,
    )
    return PreparedTaskBasisAutoencoding(
        source_reference=target.complete_rows,
        target=target,
        encoder=task_basis_encoder_packet(
            target,
            empty_basis_rate_observations(
                target.intrinsic_graph.critical_log_epsilon
            ),
        ),
        policy=policy,
    )


def haar_task_basis_source_metrics(source) -> Mapping[str, float | int]:
    """This source is local and reports no transport counters.

    Moved here (2026-08-26) from the deleted shared dispatcher
    ``src/data/task_basis_autoencoding.py``; the empty relation is a
    source-owned fact, not a shared-code special case.
    """

    return {}


__all__ = [
    "HaarTaskBasisConfig",
    "PackedHaarDocuments",
    "haar_task_basis_config_from_mapping",
    "haar_task_basis_source_metrics",
    "haar_task_metric_relation",
    "open_haar_task_basis_source",
    "prepare_haar_task_basis_autoencoding",
    "sample_haar_task_basis_source",
]
