"""Haar-source-owned secondary evaluation operations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.haar_task_basis_artifacts import (
    consume_haar_task_basis_artifacts,
    publish_haar_task_basis_artifacts,
)
from codec.field_temporal_metric_relation import (
    packed_field_temporal_metric_relation,
)
from src.data.basis_rows import BasisRejectionPolicy, PackedBasisRows
from src.data.coefficients import pack_subbands, unpack_subbands
from src.data.haar_task_basis import (
    HaarTaskBasisConfig,
    sample_haar_task_basis_source,
)
from src.data.haar_source_form import (
    HaarSynthesisGeometry,
    PackedHaarRasterSynthesis,
    haar_synthesis_geometry,
    synthesize_haar_raster_amplitudes,
)
from src.data.task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
)


_HAAR_SOURCE_FORM_FUNCTIONAL = (
    "orthonormal_haar_2d_inverse_synthesis_raster_amplitude"
)


class HaarTaskBasisInterpretation(NamedTuple):
    target_geometry: HaarSynthesisGeometry
    reconstruction_geometry: HaarSynthesisGeometry
    target: PackedHaarRasterSynthesis
    reconstruction: PackedHaarRasterSynthesis
    relation: TaskMetricRelation


def haar_task_basis_evaluation_context(
    basis: HaarTaskBasisConfig,
) -> Mapping[str, object]:
    return {
        "secondary_interpretation": _HAAR_SOURCE_FORM_FUNCTIONAL,
        "coefficient_plane": "haar_mallat_coordinate_layout",
        "transform": basis.transform,
    }


def _haar_raster_amplitude_relation(
    source_identities: torch.Tensor,
    target: PackedHaarRasterSynthesis,
    reconstruction: PackedHaarRasterSynthesis,
) -> TaskMetricRelation:
    """Measure the explicitly named secondary raster interpretation."""

    match (
        tuple(target.values.shape) == tuple(reconstruction.values.shape),
        torch.equal(target.document_offsets, reconstruction.document_offsets),
        torch.equal(target.heights, reconstruction.heights),
        torch.equal(target.widths, reconstruction.widths),
        torch.equal(target.channel_counts, reconstruction.channel_counts),
    ):
        case True, True, True, True, True:
            return packed_field_temporal_metric_relation(
                source_identities,
                target.document_offsets,
                torch.stack((target.heights, target.widths), dim=1),
                target.channel_counts,
                target.values,
                reconstruction.values,
                functional_name=_HAAR_SOURCE_FORM_FUNCTIONAL,
                temporal_axis_names=(),
                temporal_axis_ordinals=(),
                support_axis_names=("vertical", "horizontal"),
                support_axis_ordinals=(0, 1),
            )
        case _:
            pass
    amplitude_metric = f"error_after_{_HAAR_SOURCE_FORM_FUNCTIONAL}_mse"
    color_metric = (
        f"channel_histogram_kl_after_{_HAAR_SOURCE_FORM_FUNCTIONAL}"
    )
    covariance_names = (
        "spatial_error_covariance_vertical_vertical",
        "spatial_error_covariance_vertical_horizontal",
        "spatial_error_covariance_horizontal_horizontal",
    )
    document_count = source_identities.shape[0]
    undefined = target.values.new_full(
        (document_count, 1),
        torch.nan,
        dtype=torch.float32,
    )
    return TaskMetricRelation(
        basis_name=_HAAR_SOURCE_FORM_FUNCTIONAL,
        retained_population_tables=(
            "secondary_document",
            "secondary_field_time",
            "secondary_channel_histogram_time",
        ),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=source_identities[:, None],
                metric_names=(amplitude_metric,),
                metric_columns=undefined,
            ),
            TaskMetricTable(
                name="secondary_field_time",
                axis_names=("source_identity",),
                axis_coordinates=source_identities[:, None],
                metric_names=(amplitude_metric, color_metric) + covariance_names,
                metric_columns=undefined.expand(
                    document_count,
                    2 + len(covariance_names),
                ),
            ),
            TaskMetricTable(
                name="secondary_channel_histogram_time",
                axis_names=("source_identity", "channel"),
                axis_coordinates=source_identities.new_empty((0, 2)),
                metric_names=(color_metric,),
                metric_columns=undefined.new_empty((0, 1)),
            ),
        ),
    )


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
    del evaluation_configuration
    target_geometry = haar_synthesis_geometry(
        prepared.target.geometry,
        prepared.encoder.complete_layout,
    )
    reconstruction_geometry = haar_synthesis_geometry(
        geometry,
        prepared.encoder.complete_layout,
    )
    target = synthesize_haar_raster_amplitudes(
        prepared.target.complete_rows,
        target_geometry,
    )
    reconstruction = synthesize_haar_raster_amplitudes(
        rows,
        reconstruction_geometry,
    )
    return HaarTaskBasisInterpretation(
        target_geometry=target_geometry,
        reconstruction_geometry=reconstruction_geometry,
        target=target,
        reconstruction=reconstruction,
        relation=_haar_raster_amplitude_relation(
            prepared.target.sample_ids,
            target,
            reconstruction,
        ),
    )


def haar_task_basis_secondary_relation(
    interpretation: HaarTaskBasisInterpretation,
) -> TaskMetricRelation:
    return interpretation.relation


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
        interpretation.target,
        interpretation.reconstruction,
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
    "consume_haar_task_basis_artifacts",
    "haar_task_basis_evaluation_context",
    "haar_task_basis_secondary_relation",
    "interpret_haar_task_basis_output",
    "model_free_haar_task_basis_relation",
    "publish_haar_task_basis_evaluation_artifacts",
]
