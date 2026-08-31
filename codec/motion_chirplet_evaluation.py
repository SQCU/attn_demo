"""Motion-chirplet exact-dual evaluation and explicit video presentation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.document_presentation import (
    SourceFormArtifactArrival,
    consume_source_form_artifacts,
    publish_source_form_video_artifacts,
    selected_packed_document_fields,
)
from codec.field_temporal_metric_relation import (
    packed_field_temporal_metric_relation,
)
from codec.task_basis_artifacts import (
    representative_document_indices,
    task_metric_table,
)
from src.data.header import (
    PackedBasisRows,
    TaskMetricRelation,
    TaskMetricTable,
    synthesize_finite_product_chirplets,
)
from src.data.task_basis_types import CoefficientRowSelectionPreparation
from src.data.motion_chirplet_source_documents import (
    MotionChirpletSourceEvidence,
)


_MOTION_SOURCE_FORM_FUNCTIONAL = (
    "finite_product_motion_chirplet_exact_dual_chromatic_field"
)
_MOTION_PRESENTATION_FUNCTIONAL = "chromatic_motion_field"


class MotionChirpletInterpretation(NamedTuple):
    reconstruction: object | None
    relation: TaskMetricRelation


def _motion_source_fields(source_reference):
    match source_reference:
        case MotionChirpletSourceEvidence(fields=fields):
            return fields
        case unsupported:
            raise TypeError(
                f"motion interpretation has no source evidence {unsupported!r}"
            )


def motion_chirplet_evaluation_context() -> Mapping[str, object]:
    return {
        "secondary_interpretation": _MOTION_SOURCE_FORM_FUNCTIONAL,
        "presentation": _MOTION_PRESENTATION_FUNCTIONAL,
    }


def _motion_domains_match(target, reconstruction) -> bool:
    return (
        tuple(target.values.shape) == tuple(reconstruction.values.shape)
        and torch.equal(target.document_offsets, reconstruction.document_offsets)
        and torch.equal(target.domain_extents, reconstruction.domain_extents)
        and torch.equal(
            target.runtime_scalar_counts,
            reconstruction.runtime_scalar_counts,
        )
    )


def _undefined_motion_field_relation(target) -> TaskMetricRelation:
    amplitude_metric = f"error_after_{_MOTION_SOURCE_FORM_FUNCTIONAL}_mse"
    color_metric = (
        f"channel_histogram_kl_after_{_MOTION_SOURCE_FORM_FUNCTIONAL}"
    )
    covariance_names = (
        "spatial_error_covariance_vertical_vertical",
        "spatial_error_covariance_vertical_horizontal",
        "spatial_error_covariance_horizontal_horizontal",
    )
    document_count = target.source_identities.shape[0]
    undefined = target.values.new_full(
        (document_count, 1),
        torch.nan,
        dtype=torch.float32,
    )
    return TaskMetricRelation(
        basis_name=_MOTION_SOURCE_FORM_FUNCTIONAL,
        retained_population_tables=(
            "secondary_document",
            "secondary_channel_histogram_time",
        ),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=target.source_identities[:, None],
                metric_names=(amplitude_metric,),
                metric_columns=undefined,
            ),
            TaskMetricTable(
                name="secondary_field_time",
                axis_names=("source_identity", "time_frame"),
                axis_coordinates=target.source_identities.new_empty((0, 2)),
                metric_names=(amplitude_metric, color_metric) + covariance_names,
                metric_columns=undefined.new_empty(
                    (0, 2 + len(covariance_names))
                ),
            ),
            TaskMetricTable(
                name="secondary_channel_histogram_time",
                axis_names=("source_identity", "time_frame", "channel"),
                axis_coordinates=target.source_identities.new_empty((0, 3)),
                metric_names=(color_metric,),
                metric_columns=undefined.new_empty((0, 1)),
            ),
        ),
    )


def _motion_chromatic_field_relation(target, reconstruction) -> TaskMetricRelation:
    return packed_field_temporal_metric_relation(
        target.source_identities,
        reconstruction.document_offsets,
        reconstruction.domain_extents,
        reconstruction.runtime_scalar_counts,
        target.values,
        reconstruction.values,
        functional_name=_MOTION_SOURCE_FORM_FUNCTIONAL,
        temporal_axis_names=("time_frame",),
        temporal_axis_ordinals=(0,),
        support_axis_names=("vertical", "horizontal"),
        support_axis_ordinals=(1, 2),
    )


def interpret_motion_chirplet_output(
    evaluation_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> MotionChirpletInterpretation:
    del evaluation_configuration
    target = _motion_source_fields(prepared.source_reference)
    reconstruction = synthesize_finite_product_chirplets(geometry, rows)
    match _motion_domains_match(target, reconstruction):
        case True:
            return MotionChirpletInterpretation(
                reconstruction=reconstruction,
                relation=_motion_chromatic_field_relation(
                    target,
                    reconstruction,
                ),
            )
        case False:
            return MotionChirpletInterpretation(
                reconstruction=None,
                relation=_undefined_motion_field_relation(
                    target
                ),
            )


def motion_chirplet_secondary_relation(
    interpretation: MotionChirpletInterpretation,
) -> TaskMetricRelation:
    return interpretation.relation


def publish_motion_chirplet_evaluation_artifacts(
    device: torch.device,
    prepared,
    rows: PackedBasisRows,
    interpretation: MotionChirpletInterpretation,
    relation: TaskMetricRelation,
    selection_preparation: CoefficientRowSelectionPreparation,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
) -> SourceFormArtifactArrival | None:
    del rows
    match interpretation.reconstruction:
        case None:
            return None
        case reconstruction:
            target = _motion_source_fields(prepared.source_reference)
            selected = representative_document_indices(
                task_metric_table(relation, "document"),
                representative_source_identities,
            )
            selected_documents = tuple(int(value) for value in selected)
            target_fields = selected_packed_document_fields(
                target.values,
                target.document_offsets,
                target.domain_extents,
                target.runtime_scalar_counts,
                selected_documents,
            )
            reconstruction_fields = selected_packed_document_fields(
                reconstruction.values,
                reconstruction.document_offsets,
                reconstruction.domain_extents,
                reconstruction.runtime_scalar_counts,
                selected_documents,
            )
            return publish_source_form_video_artifacts(
                device,
                selected,
                target_fields,
                reconstruction_fields,
                selection=selection_preparation,
                representative_source_identities=(
                    representative_source_identities
                ),
                source_form_functional=_MOTION_SOURCE_FORM_FUNCTIONAL,
                presentation_functional=_MOTION_PRESENTATION_FUNCTIONAL,
                video_size=int(configuration["video_size"]),
                video_frame_rate=int(configuration["video_frame_rate"]),
                difference_magnification=float(
                    configuration["difference_magnification"]
                ),
            )


def consume_motion_chirplet_artifacts(
    arrival: SourceFormArtifactArrival,
    output_directory: str,
) -> dict[str, object]:
    return consume_source_form_artifacts(arrival, output_directory)


__all__ = [
    "MotionChirpletInterpretation",
    "consume_motion_chirplet_artifacts",
    "interpret_motion_chirplet_output",
    "motion_chirplet_evaluation_context",
    "motion_chirplet_secondary_relation",
    "publish_motion_chirplet_evaluation_artifacts",
]
