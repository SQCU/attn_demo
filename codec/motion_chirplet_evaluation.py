"""Motion-chirplet exact-dual evaluation and explicit video presentation."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from codec.document_presentation import (
    SourceFormArtifactArrival,
    publish_source_form_video_artifacts,
)
from codec.field_temporal_metric_relation import (
    packed_field_task_basis_interpretation,
    selected_representative_packed_field_pairs,
)
from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.header import (
    PackedBasisRows,
    TaskMetricRelation,
    synthesize_finite_product_chirplets,
)
from src.data.task_basis_types import CoefficientRowSelectionPreparation
from src.data.finite_product_chirplet_documents import (
    FiniteProductChirpletTaskSourceEvidence,
)
from src.data.motion_chirplet_source_documents import (
    PackedMotionFields,
)


_MOTION_SOURCE_FORM_FUNCTIONAL = (
    "finite_product_motion_chirplet_exact_dual_chromatic_field"
)
_MOTION_PRESENTATION_FUNCTIONAL = "chromatic_motion_field"


def motion_chirplet_evaluation_context() -> Mapping[str, object]:
    """Publish the source-owned interpretation and presentation identities."""

    return {
        "secondary_interpretation": _MOTION_SOURCE_FORM_FUNCTIONAL,
        "presentation": _MOTION_PRESENTATION_FUNCTIONAL,
    }


def interpret_motion_chirplet_output(
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> TaskBasisInterpretation:
    match prepared.source_reference:
        case FiniteProductChirpletTaskSourceEvidence(
            fields=PackedMotionFields() as fields,
        ):
            pass
        case unsupported:
            raise TypeError(
                f"motion interpretation has no source evidence {unsupported!r}"
            )
    return packed_field_task_basis_interpretation(
        fields.source_identities,
        fields.samples,
        synthesize_finite_product_chirplets(geometry, rows),
        functional_name=_MOTION_SOURCE_FORM_FUNCTIONAL,
        temporal_axis_names=("time_frame",),
        temporal_axis_ordinals=(0,),
        support_axis_names=("vertical", "horizontal"),
        support_axis_ordinals=(1, 2),
    )


def publish_motion_chirplet_evaluation_artifacts(
    device: torch.device,
    interpretation: TaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection_preparation: CoefficientRowSelectionPreparation,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
) -> SourceFormArtifactArrival | None:
    match interpretation.target, interpretation.reconstruction:
        case (None, _) | (_, None):
            return None
        case target, reconstruction:
            selected, target_fields, reconstruction_fields = (
                selected_representative_packed_field_pairs(
                    relation,
                    target,
                    reconstruction,
                    representative_source_identities,
                )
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


__all__ = [
    "motion_chirplet_evaluation_context",
    "interpret_motion_chirplet_output",
    "publish_motion_chirplet_evaluation_artifacts",
]
