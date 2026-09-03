"""Haar-owned secondary evaluation and explicit raster presentation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.document_presentation import (
    SourceFormArtifactArrival,
    SourceFormArtifactIdentity,
    SourceFormImagePresentation,
    publish_source_form_artifacts,
    source_form_image_stream,
)
from codec.field_temporal_metric_relation import (
    SampledFieldSourceFormFunctional,
    packed_field_source_form_interpretation,
    selected_representative_packed_field_pairs,
)
from codec.image_source_form_metrics import image_source_form_interpretation
from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.header import (
    CoefficientRowSelectionPreparation,
    HaarRasterSynthesisAccumulator,
    HaarSynthesisGeometry,
    PackedBasisLayout,
    PackedSampledFields,
    PackedScalarLaneToRGBPresentation,
    TaskMetricRelation,
    accumulate_haar_raster_synthesis_span_,
    allocate_haar_raster_synthesis_accumulator,
    finalize_haar_raster_synthesis_accumulator,
    haar_synthesis_geometry,
    sampled_field_domains_equal,
)


HAAR_SOURCE_FORM_FUNCTIONAL = SampledFieldSourceFormFunctional(
    "source_authored_sampled_field_target_and_orthonormal_haar_2d_inverse_synthesis_reconstruction",
    "error_after_orthonormal_haar_2d_inverse_synthesis_against_source_authored_sampled_field_mse",
)
HAAR_PRESENTATION_FUNCTIONAL = (
    "source_authored_sampled_field_target_and_inverse_haar_reconstruction"
)


class HaarTaskBasisReconstructionAccumulator(NamedTuple):
    """Mergeable decoder reconstruction in the terminal raster space."""

    reconstruction: HaarRasterSynthesisAccumulator | None


def allocate_haar_task_basis_reconstruction_accumulator(
    source_geometry,
    decoded_geometry,
) -> HaarTaskBasisReconstructionAccumulator:
    """Allocate decoder synthesis after one literal domain comparison."""

    target_geometry = haar_synthesis_geometry(
        source_geometry,
    )
    reconstruction_geometry = haar_synthesis_geometry(
        decoded_geometry,
    )
    match target_geometry, reconstruction_geometry:
        case (
            HaarSynthesisGeometry() as target_domain,
            HaarSynthesisGeometry() as reconstructed_domain,
        ):
            domains_match = (
                sampled_field_domains_equal(
                    target_domain.sampled_field,
                    reconstructed_domain.sampled_field,
                )
                and torch.equal(target_domain.levels, reconstructed_domain.levels)
            )
        case _:
            domains_match = False
    match domains_match:
        case True:
            reconstruction = allocate_haar_raster_synthesis_accumulator(
                reconstructed_domain
            )
        case False:
            reconstruction = None
    return HaarTaskBasisReconstructionAccumulator(
        reconstruction=reconstruction,
    )


def accumulate_haar_task_basis_reconstruction_span_(
    accumulator: HaarTaskBasisReconstructionAccumulator,
    reconstruction_values: torch.Tensor,
    reconstruction_layout: PackedBasisLayout,
) -> None:
    """Fold one decoder-owned coefficient span into the raster source form."""

    match accumulator.reconstruction:
        case None:
            pass
        case HaarRasterSynthesisAccumulator() as reconstruction:
            accumulate_haar_raster_synthesis_span_(
                reconstruction,
                reconstruction_values,
                reconstruction_layout.rows,
            )


def finalize_haar_task_basis_reconstruction(
    accumulator: HaarTaskBasisReconstructionAccumulator,
) -> PackedSampledFields:
    """Finalize the model reconstruction without manufacturing a target."""

    match accumulator:
        case HaarTaskBasisReconstructionAccumulator(
            reconstruction=HaarRasterSynthesisAccumulator() as reconstruction,
        ):
            return finalize_haar_raster_synthesis_accumulator(reconstruction)
        case _:
            raise ValueError(
                "Haar source-form evaluation requires identical source and "
                "decoded synthesis geometry"
            )


def interpret_haar_task_basis_output(
    source_identities: torch.Tensor,
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
    rgb_presentation: PackedScalarLaneToRGBPresentation,
) -> TaskBasisInterpretation:
    """Compare the source-authored full field with model-row synthesis."""

    return image_source_form_interpretation(
        source_identities,
        target,
        reconstruction,
        functional=HAAR_SOURCE_FORM_FUNCTIONAL,
        rgb_presentation=rgb_presentation,
    )


def publish_haar_task_basis_evaluation_artifacts(
    device: torch.device,
    interpretation: TaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    representative_source_identities: tuple[int, ...],
    source_case_identity: str,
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
            presentation = SourceFormImagePresentation(
                maximum_display_side=int(
                    configuration["maximum_display_side"]
                ),
                difference_magnification=float(
                    configuration["difference_magnification"]
                ),
            )
            return publish_source_form_artifacts(
                device,
                selected,
                source_form_image_stream(
                    target_fields,
                    reconstruction_fields,
                    presentation,
                ),
                SourceFormArtifactIdentity(
                    source_case_identity,
                    HAAR_SOURCE_FORM_FUNCTIONAL.basis_name,
                    HAAR_PRESENTATION_FUNCTIONAL,
                    selection_preparation,
                    selection_replay_seed,
                    representative_source_identities,
                ),
                presentation,
            )
        case _:
            return None


__all__ = [
    "HAAR_PRESENTATION_FUNCTIONAL",
    "HAAR_SOURCE_FORM_FUNCTIONAL",
    "HaarTaskBasisReconstructionAccumulator",
    "accumulate_haar_task_basis_reconstruction_span_",
    "allocate_haar_task_basis_reconstruction_accumulator",
    "finalize_haar_task_basis_reconstruction",
    "interpret_haar_task_basis_output",
    "publish_haar_task_basis_evaluation_artifacts",
]
