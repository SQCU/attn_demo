"""Haar-owned secondary evaluation and explicit raster presentation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.document_presentation import (
    SourceFormArtifactArrival,
    SourceFormArtifactIdentity,
    SourceFormImagePresentation,
    publish_source_form_image_artifacts,
)
from codec.field_temporal_metric_relation import (
    packed_field_temporal_metric_relation,
    selected_representative_packed_field_pairs,
    undefined_packed_field_temporal_metric_relation,
)
from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.header import (
    CoefficientRowSelectionPreparation,
    HaarRasterSynthesisAccumulator,
    HaarSynthesisGeometry,
    PackedBasisLayout,
    PackedSampledFields,
    TaskMetricRelation,
    accumulate_haar_raster_synthesis_span_,
    allocate_haar_raster_synthesis_accumulator,
    finalize_haar_raster_synthesis_accumulator,
    haar_synthesis_geometry,
)
from src.data.haar_task_basis import HaarTaskBasisSourcePlan


_HAAR_SOURCE_FORM_FUNCTIONAL = (
    "orthonormal_haar_2d_inverse_synthesis_raster_amplitude"
)
_HAAR_PRESENTATION_FUNCTIONAL = (
    "raster_amplitude_after_orthonormal_haar_2d_inverse_synthesis"
)


class HaarTaskBasisInterpretationAccumulator(NamedTuple):
    """Paired mergeable target and reconstruction source-form states."""

    target: HaarRasterSynthesisAccumulator | None
    reconstruction: HaarRasterSynthesisAccumulator | None


def allocate_haar_task_basis_interpretation_accumulator(
    prepared,
    decoded_geometry,
) -> HaarTaskBasisInterpretationAccumulator:
    """Allocate secondary synthesis after one literal geometry comparison."""

    target_geometry = haar_synthesis_geometry(
        prepared.target.geometry,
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
                torch.equal(
                    target_domain.sampled_field.document_offsets,
                    reconstructed_domain.sampled_field.document_offsets,
                )
                and torch.equal(
                    target_domain.sampled_field.domain_extents,
                    reconstructed_domain.sampled_field.domain_extents,
                )
                and torch.equal(target_domain.levels, reconstructed_domain.levels)
                and torch.equal(
                    target_domain.sampled_field.runtime_scalar_counts,
                    reconstructed_domain.sampled_field.runtime_scalar_counts,
                )
            )
        case _:
            domains_match = False
    match domains_match:
        case True:
            target = allocate_haar_raster_synthesis_accumulator(target_domain)
            reconstruction = allocate_haar_raster_synthesis_accumulator(
                reconstructed_domain
            )
        case False:
            target = None
            reconstruction = None
    return HaarTaskBasisInterpretationAccumulator(
        target=target,
        reconstruction=reconstruction,
    )


def accumulate_haar_task_basis_interpretation_target_cover_(
    accumulator: HaarTaskBasisInterpretationAccumulator,
    target_values: torch.Tensor,
    target_layout: PackedBasisLayout,
) -> None:
    """Fold one bounded complete-target cover into its Haar source form."""

    match accumulator.target:
        case None:
            pass
        case HaarRasterSynthesisAccumulator() as target:
            accumulate_haar_raster_synthesis_span_(
                target,
                target_values,
                target_layout,
            )


def accumulate_haar_task_basis_interpretation_span_(
    accumulator: HaarTaskBasisInterpretationAccumulator,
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
                reconstruction_layout,
            )


def finalize_haar_task_basis_interpretation(
    prepared,
    accumulator: HaarTaskBasisInterpretationAccumulator,
) -> TaskBasisInterpretation:
    """Finalize the existing secondary metric and presentation operands."""

    match prepared.source_authority.source_plan:
        case HaarTaskBasisSourcePlan(source_identities=source_identities):
            pass
        case unsupported:
            raise TypeError(
                f"Haar interpretation has no source evidence {unsupported!r}"
            )
    match accumulator:
        case HaarTaskBasisInterpretationAccumulator(
            target=HaarRasterSynthesisAccumulator() as target_state,
            reconstruction=HaarRasterSynthesisAccumulator() as reconstruction,
        ):
            target = finalize_haar_raster_synthesis_accumulator(target_state)
            source_form_reconstruction = (
                finalize_haar_raster_synthesis_accumulator(reconstruction)
            )
            relation = packed_field_temporal_metric_relation(
                source_identities,
                target,
                source_form_reconstruction,
                functional_name=_HAAR_SOURCE_FORM_FUNCTIONAL,
                temporal_axis_names=(),
                temporal_axis_ordinals=(),
                support_axis_names=("vertical", "horizontal"),
                support_axis_ordinals=(0, 1),
            )
        case _:
            target = None
            source_form_reconstruction = None
            relation = undefined_packed_field_temporal_metric_relation(
                source_identities,
                prepared.complete_statistics.support_rms,
                functional_name=_HAAR_SOURCE_FORM_FUNCTIONAL,
                temporal_axis_names=(),
                support_axis_names=("vertical", "horizontal"),
            )
    return TaskBasisInterpretation(
        relation=relation,
        target=target,
        reconstruction=source_form_reconstruction,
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
            return publish_source_form_image_artifacts(
                device,
                selected,
                target_fields,
                reconstruction_fields,
                SourceFormArtifactIdentity(
                    source_case_identity,
                    _HAAR_SOURCE_FORM_FUNCTIONAL,
                    _HAAR_PRESENTATION_FUNCTIONAL,
                    selection_preparation,
                    selection_replay_seed,
                    representative_source_identities,
                ),
                SourceFormImagePresentation(
                    int(configuration["image_size"]),
                    float(configuration["difference_magnification"]),
                ),
            )
        case _:
            return None


__all__ = [
    "HaarTaskBasisInterpretationAccumulator",
    "accumulate_haar_task_basis_interpretation_span_",
    "accumulate_haar_task_basis_interpretation_target_cover_",
    "allocate_haar_task_basis_interpretation_accumulator",
    "finalize_haar_task_basis_interpretation",
    "publish_haar_task_basis_evaluation_artifacts",
]
