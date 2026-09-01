"""Shared exact-dual evaluation for finite-product sampled fields."""

from __future__ import annotations

from collections.abc import Mapping
import math

import torch

from codec.document_presentation import (
    SourceFormArtifactArrival,
    SourceFormArtifactIdentity,
    SourceFormVideoPresentation,
    publish_source_form_video_artifacts,
)
from codec.field_temporal_metric_relation import (
    packed_field_task_basis_interpretation,
    selected_representative_packed_field_pairs,
)
from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.header import (
    CoefficientRowSelectionPreparation,
    FiniteProductChirpletEvaluationSummary,
    PackedSampledFields,
    TaskMetricRelation,
)


MOTION_FIELD_SOURCE_FORM_FUNCTIONAL = (
    "finite_product_motion_chirplet_exact_dual_chromatic_field"
)
MOTION_FIELD_PRESENTATION_FUNCTIONAL = "chromatic_motion_field"
PULSE_ECHO_FIELD_SOURCE_FORM_FUNCTIONAL = (
    "finite_product_pulse_echo_chirplet_exact_dual_receiver_field"
)
PULSE_ECHO_PROJECTED_PRESENTATION_FUNCTIONAL = (
    "slow_time_range_beam_maximum_projection_phase_false_color"
)


def _pulse_echo_chromatic_range_beam_projection(
    values: torch.Tensor,
) -> torch.Tensor:
    """Apply the pulse-owned chromatic range/beam presentation."""

    spectrum = torch.fft.fftshift(
        torch.fft.fftn(
            values.to(torch.float32),
            dim=(1, 2, 3),
            norm="ortho",
        ),
        dim=(1, 2, 3),
    ).mean(-1)
    magnitude = spectrum.abs()
    selected_range = magnitude.argmax(1, keepdim=True)
    selected = spectrum.gather(1, selected_range).squeeze(1)
    selected_magnitude = selected.abs()
    phase = torch.angle(selected)
    return selected_magnitude[..., None] * torch.stack(
        (
            0.5 + 0.5 * torch.cos(phase),
            0.5 + 0.5 * torch.cos(phase - 2.0 * math.pi / 3.0),
            0.5 + 0.5 * torch.cos(phase + 2.0 * math.pi / 3.0),
        ),
        dim=-1,
    )


def interpret_finite_product_field_output(
    source_identities: torch.Tensor,
    target: PackedSampledFields,
    summary: FiniteProductChirpletEvaluationSummary,
    *,
    functional_name: str,
    temporal_axis_names: tuple[str, ...],
    temporal_axis_ordinals: tuple[int, ...],
    support_axis_names: tuple[str, ...],
    support_axis_ordinals: tuple[int, ...],
) -> TaskBasisInterpretation:
    """Interpret the field already folded by the decoder-span exact dual."""

    return packed_field_task_basis_interpretation(
        source_identities,
        target,
        summary.reconstruction,
        functional_name=functional_name,
        temporal_axis_names=temporal_axis_names,
        temporal_axis_ordinals=temporal_axis_ordinals,
        support_axis_names=support_axis_names,
        support_axis_ordinals=support_axis_ordinals,
    )


def _publish_finite_product_field_evaluation_artifacts(
    device: torch.device,
    selected: torch.Tensor,
    presented_targets: tuple[torch.Tensor, ...],
    presented_reconstructions: tuple[torch.Tensor, ...],
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    representative_source_identities: tuple[int, ...],
    source_case_identity: str,
    configuration: Mapping[str, object],
    *,
    source_form_functional: str,
    presentation_functional: str,
) -> SourceFormArtifactArrival | None:
    """Publish one explicitly presented finite-product field pair."""

    return publish_source_form_video_artifacts(
        device,
        selected,
        presented_targets,
        presented_reconstructions,
        SourceFormArtifactIdentity(
            source_case_identity,
            source_form_functional,
            presentation_functional,
            selection_preparation,
            selection_replay_seed,
            representative_source_identities,
        ),
        SourceFormVideoPresentation(
            int(configuration["video_size"]),
            int(configuration["video_frame_rate"]),
            float(configuration["difference_magnification"]),
        ),
    )


def _selected_finite_product_field_pairs(
    interpretation: TaskBasisInterpretation,
    relation: TaskMetricRelation,
    representative_source_identities: tuple[int, ...],
) -> tuple[
    torch.Tensor,
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
] | None:
    """Select one source-neutral finite-product field presentation population."""

    match interpretation.target, interpretation.reconstruction:
        case (None, _) | (_, None):
            return None
        case (
            PackedSampledFields() as target,
            PackedSampledFields() as reconstruction,
        ):
            return selected_representative_packed_field_pairs(
                relation,
                target,
                reconstruction,
                representative_source_identities,
            )
        case malformed:
            raise TypeError(
                "finite-product publication requires packed sampled fields, "
                f"not {malformed!r}"
            )


def publish_motion_field_evaluation_artifacts(
    device: torch.device,
    interpretation: TaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    representative_source_identities: tuple[int, ...],
    source_case_identity: str,
    configuration: Mapping[str, object],
) -> SourceFormArtifactArrival | None:
    """Publish selected motion fields in their source-owned presentation."""

    selected_fields = _selected_finite_product_field_pairs(
        interpretation,
        relation,
        representative_source_identities,
    )
    match selected_fields:
        case None:
            return None
        case selected, target_fields, reconstruction_fields:
            return _publish_finite_product_field_evaluation_artifacts(
                device,
                selected,
                target_fields,
                reconstruction_fields,
                selection_preparation,
                selection_replay_seed,
                representative_source_identities,
                source_case_identity,
                configuration,
                source_form_functional=MOTION_FIELD_SOURCE_FORM_FUNCTIONAL,
                presentation_functional=MOTION_FIELD_PRESENTATION_FUNCTIONAL,
            )


def publish_pulse_echo_projected_evaluation_artifacts(
    device: torch.device,
    interpretation: TaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    representative_source_identities: tuple[int, ...],
    source_case_identity: str,
    configuration: Mapping[str, object],
) -> SourceFormArtifactArrival | None:
    """Publish selected pulse-echo fields through its named projection."""

    selected_fields = _selected_finite_product_field_pairs(
        interpretation,
        relation,
        representative_source_identities,
    )
    match selected_fields:
        case None:
            return None
        case selected, target_fields, reconstruction_fields:
            pass
    return _publish_finite_product_field_evaluation_artifacts(
        device,
        selected,
        tuple(
            _pulse_echo_chromatic_range_beam_projection(field)
            for field in target_fields
        ),
        tuple(
            _pulse_echo_chromatic_range_beam_projection(field)
            for field in reconstruction_fields
        ),
        selection_preparation,
        selection_replay_seed,
        representative_source_identities,
        source_case_identity,
        configuration,
        source_form_functional=PULSE_ECHO_FIELD_SOURCE_FORM_FUNCTIONAL,
        presentation_functional=PULSE_ECHO_PROJECTED_PRESENTATION_FUNCTIONAL,
    )


__all__ = [
    "MOTION_FIELD_PRESENTATION_FUNCTIONAL",
    "MOTION_FIELD_SOURCE_FORM_FUNCTIONAL",
    "PULSE_ECHO_FIELD_SOURCE_FORM_FUNCTIONAL",
    "PULSE_ECHO_PROJECTED_PRESENTATION_FUNCTIONAL",
    "interpret_finite_product_field_output",
    "publish_motion_field_evaluation_artifacts",
    "publish_pulse_echo_projected_evaluation_artifacts",
]
