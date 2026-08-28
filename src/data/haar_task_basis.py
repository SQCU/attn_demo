"""Atomic Haar coefficient documents lowered through the shared task basis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
import wavelets

from .basis_rows import (
    BasisRejectionPolicy,
    COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
    PackedBasisRows,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
)
from .coefficient_population_preconditioning import (
    CoefficientPopulationPreconditioning,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
    bind_configured_coefficient_preconditioning,
)
from .haar_coefficient_policy import reject_haar_coefficients
from .haar_coefficient_source import coefficient_batch_haar_relation
from .haar_coefficient_types import HaarCoefficientRelation, PackedHaarDocuments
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
    basis_coefficient_union_population_sigmas,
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
    support_rms_law: str


def haar_coefficient_row_boundary(
    rows: PackedBasisRows,
) -> PackedCoefficientRowBoundary:
    """Declare Haar projection family, statistical class, and octave."""

    basis_rounds = rows.addresses[:, 0].to(torch.int64)
    refined = basis_rounds.ne(0)
    return PackedCoefficientRowBoundary(
        coordinate_law="basis_round_address_column_0",
        projection_family_ids=torch.where(
            refined,
            basis_rounds.new_full(
                basis_rounds.shape,
                REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
            ),
            basis_rounds.new_full(
                basis_rounds.shape,
                COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
            ),
        ),
        statistical_coordinates=PackedCoefficientRowStatisticalCoordinates(
            statistical_class_ids=refined.to(torch.int64),
            resolution_band_ids=basis_rounds,
        ),
    )


def haar_task_basis_config_from_mapping(
    values: Mapping[str, object],
) -> HaarTaskBasisConfig:
    match values:
        case {
            "transform": "haar" as transform,
            "levels": int() as levels,
            "cells_per_brick": int() as cells_per_brick,
            "ordering": "refinement_stage_major_morton_minor" as ordering,
            "support_rms_law": (
                "document_coefficient_row_l2_rms_v1" as support_rms_law
            ),
            **remaining,
        }:
            match tuple(remaining):
                case ():
                    return HaarTaskBasisConfig(
                        transform=transform,
                        levels=levels,
                        cells_per_brick=cells_per_brick,
                        ordering=ordering,
                        support_rms_law=support_rms_law,
                    )
                case unsupported:
                    raise TypeError(
                        f"unsupported Haar task-basis operands {unsupported!r}"
                    )
        case unsupported:
            raise TypeError(
                f"unsupported Haar task-basis configuration {unsupported!r}"
            )


def haar_task_metric_relation(
    prepared: PreparedTaskBasisAutoencoding,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    conditioning_union = basis_coefficient_union(
        conditioning_rows,
        reconstruction,
        scalar_capacity=target.channel_capacity,
    )
    document_count = target.heights.shape[0]
    task_union = basis_coefficient_union(
        target.complete_rows,
        reconstruction,
        scalar_capacity=target.channel_capacity,
    )
    total_error = sum_by(
        task_union.squared_error,
        task_union.document_ids,
        document_count,
    )
    task_population_sigmas = basis_coefficient_union_population_sigmas(
        task_union,
        prepared.encoder.complete_layout,
    )
    population_normalized_total_error = sum_by(
        task_union.squared_error / task_population_sigmas.square(),
        task_union.document_ids,
        document_count,
    )
    conditioning_error = sum_by(
        conditioning_union.squared_error,
        conditioning_union.document_ids,
        document_count,
    )
    retained_rows = torch.bincount(
        conditioning_rows.document_ids,
        minlength=document_count,
    )
    retained_scalars = sum_by(
        conditioning_rows.valid_counts.to(torch.float32),
        conditioning_rows.document_ids,
        document_count,
    )
    rejected = target.complete_coefficient_energy - conditioning_energy
    complete_scalars = (
        target.complete_coefficient_counts * target.channel_counts
    ).to(torch.float32)
    document_names, document_columns, _ = basis_coefficient_document_metrics(
        task_union,
        document_count=document_count,
        complete_coefficient_rows=target.complete_coefficient_counts,
        complete_scalar_counts=complete_scalars,
        retained_coefficient_rows=retained_rows,
        retained_scalar_counts=retained_scalars,
        conditioning_reconstruction_squared_error=conditioning_error,
        policy_rejection_squared_error=rejected,
        total_squared_error=total_error,
        population_normalized_total_squared_error=(
            population_normalized_total_error
        ),
    )
    normalized_coordinates = torch.stack(
        (
            task_union.addresses[:, 0].to(torch.float32)
            / target.levels.index_select(0, task_union.document_ids).clamp_min(1),
            task_union.addresses[:, 1].to(torch.float32)
            / target.heights.index_select(0, task_union.document_ids).clamp_min(1),
            task_union.addresses[:, 2].to(torch.float32)
            / target.widths.index_select(0, task_union.document_ids).clamp_min(1),
            task_union.addresses[:, 3].to(torch.float32) / 3.0,
        ),
        dim=1,
    )
    covariance_names, covariance = basis_coordinate_error_covariance(
        task_union,
        normalized_coordinates,
        ("basis_round", "row", "column", "orientation"),
        document_count=document_count,
    )
    histogram_documents, histogram_channels, histogram_kl = (
        basis_scalar_histogram_kl(
            task_union,
            prepared.encoder.complete_layout,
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
                        target.sample_ids[task_union.document_ids, None],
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


def analyze_haar_task_basis_source(
    source,
    task_basis: HaarTaskBasisConfig,
    model_configuration: Mapping[str, object],
    sample_ids: Sequence[int],
) -> HaarCoefficientRelation:
    identities = tuple(int(value) for value in sample_ids)
    metadata = model_configuration["metadata_rvq"]
    return coefficient_batch_haar_relation(
        sample_haar_task_basis_source(source, identities),
        identities,
        descriptor_width=int(metadata["descriptor_width"]),
        support_rms_law=task_basis.support_rms_law,
    )


def prepare_analyzed_haar_task_basis_autoencoding(
    complete: HaarCoefficientRelation,
    policy: BasisRejectionPolicy,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    target = reject_haar_coefficients(
        complete,
        policy,
    )
    boundary = haar_coefficient_row_boundary(target.complete_rows)
    return PreparedTaskBasisAutoencoding(
        source_reference=target.complete_rows,
        target=target,
        encoder=task_basis_encoder_packet(
            target,
            empty_basis_rate_observations(
                target.rows.document_offsets,
                target.intrinsic_graph.critical_log_epsilon
            ),
            boundary.projection_family_ids,
            bind_configured_coefficient_preconditioning(
                coefficient_preconditioning,
                boundary,
                target.complete_rows.values,
            ),
        ),
        policy=policy,
        policy_row_budgets=target.rows.document_offsets.diff(),
    )


def prepare_haar_task_basis_autoencoding(
    source,
    task_basis: HaarTaskBasisConfig,
    model_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    policy: BasisRejectionPolicy,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    del device
    return prepare_analyzed_haar_task_basis_autoencoding(
        analyze_haar_task_basis_source(
            source,
            task_basis,
            model_configuration,
            sample_ids,
        ),
        policy,
        coefficient_preconditioning,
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
    "analyze_haar_task_basis_source",
    "haar_task_basis_config_from_mapping",
    "haar_coefficient_row_boundary",
    "haar_task_basis_source_metrics",
    "haar_task_metric_relation",
    "open_haar_task_basis_source",
    "prepare_analyzed_haar_task_basis_autoencoding",
    "prepare_haar_task_basis_autoencoding",
    "sample_haar_task_basis_source",
]
