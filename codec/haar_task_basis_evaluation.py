"""Haar-owned secondary evaluation and explicit raster presentation."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from codec.document_presentation import (
    SourceFormArtifactArrival,
    publish_source_form_image_artifacts,
)
from codec.field_temporal_metric_relation import (
    packed_field_temporal_metric_relation,
    selected_representative_packed_field_pairs,
    undefined_packed_field_temporal_metric_relation,
)
from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.header import (
    HaarSynthesisGeometry,
    PackedBasisRows,
    PackedSampledFields,
    TaskMetricRelation,
    haar_synthesis_geometry,
    synthesize_haar_raster_amplitudes,
)
from src.data.task_basis_types import CoefficientRowSelectionPreparation
from src.data.haar_coefficient_types import HaarTaskBasisSourceEvidence


_HAAR_SOURCE_FORM_FUNCTIONAL = (
    "orthonormal_haar_2d_inverse_synthesis_raster_amplitude"
)
_HAAR_PRESENTATION_FUNCTIONAL = (
    "raster_amplitude_after_orthonormal_haar_2d_inverse_synthesis"
)


def haar_task_basis_evaluation_context() -> Mapping[str, object]:
    """Publish the source-owned interpretation and presentation identities."""

    return {
        "secondary_interpretation": _HAAR_SOURCE_FORM_FUNCTIONAL,
        "presentation": _HAAR_PRESENTATION_FUNCTIONAL,
        "transform": "haar",
    }


def interpret_haar_task_basis_output(
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> TaskBasisInterpretation:
    match prepared.source_reference:
        case HaarTaskBasisSourceEvidence() as source_evidence:
            pass
        case unsupported:
            raise TypeError(
                f"Haar interpretation has no source evidence {unsupported!r}"
            )
    target_geometry = haar_synthesis_geometry(
        prepared.target.geometry,
    )
    reconstruction_geometry = haar_synthesis_geometry(
        geometry,
    )
    match target_geometry, reconstruction_geometry:
        case (
            HaarSynthesisGeometry() as target_domain,
            HaarSynthesisGeometry() as reconstructed_domain,
        ):
            domains_match = (
                torch.equal(target_domain.heights, reconstructed_domain.heights)
                and torch.equal(target_domain.widths, reconstructed_domain.widths)
                and torch.equal(target_domain.levels, reconstructed_domain.levels)
                and torch.equal(
                    target_domain.channel_counts,
                    reconstructed_domain.channel_counts,
                )
            )
        case _:
            domains_match = False
    match domains_match:
        case True:
            target = synthesize_haar_raster_amplitudes(
                prepared.target.complete.rows,
                target_domain,
            )
            reconstruction = synthesize_haar_raster_amplitudes(
                rows,
                reconstructed_domain,
            )
            relation = packed_field_temporal_metric_relation(
                source_evidence.sample_ids,
                target,
                reconstruction,
                functional_name=_HAAR_SOURCE_FORM_FUNCTIONAL,
                temporal_axis_names=(),
                temporal_axis_ordinals=(),
                support_axis_names=("vertical", "horizontal"),
                support_axis_ordinals=(0, 1),
            )
        case False:
            target = None
            reconstruction = None
            relation = undefined_packed_field_temporal_metric_relation(
                source_evidence.sample_ids,
                prepared.target.complete.rows.values,
                functional_name=_HAAR_SOURCE_FORM_FUNCTIONAL,
                temporal_axis_names=(),
                support_axis_names=("vertical", "horizontal"),
            )
    return TaskBasisInterpretation(
        relation=relation,
        target=target,
        reconstruction=reconstruction,
    )


def publish_haar_task_basis_evaluation_artifacts(
    device: torch.device,
    interpretation: TaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection_preparation: CoefficientRowSelectionPreparation,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
) -> SourceFormArtifactArrival | None:
    match interpretation.target, interpretation.reconstruction:
        case (
            PackedSampledFields() as target,
            PackedSampledFields() as reconstruction,
        ):
            selected, target_fields, reconstruction_fields = (
                selected_representative_packed_field_pairs(
                    relation,
                    target,
                    reconstruction,
                    representative_source_identities,
                )
            )
            return publish_source_form_image_artifacts(
                device,
                selected,
                target_fields,
                reconstruction_fields,
                selection=selection_preparation,
                representative_source_identities=(
                    representative_source_identities
                ),
                source_form_functional=_HAAR_SOURCE_FORM_FUNCTIONAL,
                presentation_functional=_HAAR_PRESENTATION_FUNCTIONAL,
                image_size=int(configuration["image_size"]),
                difference_magnification=float(
                    configuration["difference_magnification"]
                ),
            )
        case _:
            return None


__all__ = [
    "haar_task_basis_evaluation_context",
    "interpret_haar_task_basis_output",
    "publish_haar_task_basis_evaluation_artifacts",
]
