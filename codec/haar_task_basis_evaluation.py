"""Haar-source-owned secondary evaluation operations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.haar_task_basis_artifacts import (
    consume_haar_task_basis_artifacts,
    publish_haar_task_basis_artifacts,
)
from src.data import basis_geometry as geometry_schema
from src.data.basis_rows import BasisRejectionPolicy, PackedBasisRows
from src.data.coefficients import pack_subbands, unpack_subbands
from src.data.haar_task_basis import (
    HaarTaskBasisConfig,
    sample_haar_task_basis_source,
)
from src.data.task_metric_relation import TaskMetricRelation, TaskMetricTable


class RecoveredHaarPresentationGeometry(NamedTuple):
    heights: torch.Tensor
    widths: torch.Tensor
    levels: torch.Tensor


class HaarTaskBasisInterpretation(NamedTuple):
    reconstruction_geometry: RecoveredHaarPresentationGeometry


def haar_task_basis_evaluation_context(
    basis: HaarTaskBasisConfig,
) -> Mapping[str, object]:
    return {
        "secondary_interpretation": None,
        "coefficient_plane": "haar_mallat_coordinate_layout",
        "transform": basis.transform,
    }


def model_free_haar_task_basis_relation(
    source,
    source_configuration: Mapping[str, object],
    device: torch.device,
    source_identity: int,
) -> TaskMetricRelation:
    sampled = sample_haar_task_basis_source(source, (source_identity,))
    errors = []
    scalar_counts = []
    for document in range(sampled.document_count):
        coefficients = sampled.document(document)
        repacked = pack_subbands(
            unpack_subbands(coefficients.bricks, coefficients.layout),
            coefficients.layout,
        )
        scalar_count = (
            coefficients.layout.coefficient_count
            * coefficients.layout.channels
        )
        errors.append(
            (coefficients.bricks - repacked)
            .to(torch.float32)
            .square()
            .sum()
            / scalar_count
        )
        scalar_counts.append(scalar_count)
    error = torch.stack(errors)
    identities = torch.full(
        (error.shape[0],),
        source_identity,
        dtype=torch.int64,
        device=error.device,
    )
    return TaskMetricRelation(
        basis_name="haar_coefficient_storage_roundtrip_v1",
        retained_population_tables=("secondary_document",),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=identities[:, None],
                metric_names=(
                    "coefficient_storage_roundtrip_mse",
                    "coefficient_scalar_count",
                ),
                metric_columns=torch.stack(
                    (
                        error,
                        torch.tensor(
                            scalar_counts,
                            dtype=torch.float32,
                            device=error.device,
                        ),
                    ),
                    dim=1,
                ),
            ),
        ),
    )


def interpret_haar_task_basis_output(
    evaluation_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> HaarTaskBasisInterpretation:
    axes = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_AXIS_RECORD,
    )
    extents = axes.values[
        :, geometry_schema.AXIS_EXTENT_COLUMN
    ].reshape(-1, 2)
    document_count = geometry.document_row_offsets.shape[0] - 1
    levels = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=rows.addresses.device,
    ).scatter_reduce(
        0,
        rows.document_ids,
        rows.addresses[:, 0],
        reduce="amax",
        include_self=True,
    )
    return HaarTaskBasisInterpretation(
        reconstruction_geometry=RecoveredHaarPresentationGeometry(
            heights=extents[:, 0],
            widths=extents[:, 1],
            levels=levels,
        )
    )


def haar_task_basis_secondary_relation(
    interpretation: HaarTaskBasisInterpretation,
) -> None:
    return None


def publish_haar_task_basis_evaluation_artifacts(
    device: torch.device,
    prepared,
    rows: PackedBasisRows,
    interpretation: HaarTaskBasisInterpretation,
    relation: TaskMetricRelation,
    policy: BasisRejectionPolicy,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
):
    return publish_haar_task_basis_artifacts(
        device,
        prepared.target,
        rows,
        prepared.encoder.complete_layout,
        interpretation.reconstruction_geometry,
        relation,
        policy_name=policy.name,
        critical_epsilon=policy.critical_epsilon,
        child_logit_tail_mass=policy.child_logit_tail_mass,
        representative_source_identities=representative_source_identities,
        coefficient_atlas_size=int(
            configuration["coefficient_atlas_size"]
        ),
        coefficient_error_magnification=float(
            configuration["coefficient_error_magnification"]
        ),
    )


__all__ = [
    "HaarTaskBasisInterpretation",
    "RecoveredHaarPresentationGeometry",
    "consume_haar_task_basis_artifacts",
    "haar_task_basis_evaluation_context",
    "haar_task_basis_secondary_relation",
    "interpret_haar_task_basis_output",
    "model_free_haar_task_basis_relation",
    "publish_haar_task_basis_evaluation_artifacts",
]
