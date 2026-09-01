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
    FiniteProductSourceDocumentPlan,
    PreparedTaskBasisAutoencoding,
    TaskMetricRelation,
)
from src.data.motion_chirplet_source_documents import (
    MotionChirpletConfig,
    MotionChirpletSource,
    materialize_motion_evaluation_sampled_fields,
)
from src.data.pulse_echo_source_documents import (
    PulseEchoConfig,
    PulseEchoSource,
    materialize_pulse_echo_evaluation_sampled_fields,
)


_MOTION_SOURCE_FORM_FUNCTIONAL = (
    "finite_product_motion_chirplet_exact_dual_chromatic_field"
)
_MOTION_PRESENTATION_FUNCTIONAL = "chromatic_motion_field"
_PULSE_ECHO_SOURCE_FORM_FUNCTIONAL = (
    "finite_product_pulse_echo_chirplet_exact_dual_receiver_field"
)
_PULSE_ECHO_PRESENTATION_FUNCTIONAL = (
    "slow_time_range_beam_maximum_projection_phase_false_color"
)


def pulse_echo_chromatic_range_beam_projection(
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


def finite_product_field_evaluation_context(
    source_case: MotionChirpletConfig | PulseEchoConfig,
) -> Mapping[str, object]:
    """Name the selected exact-dual and source presentation functionals."""

    match source_case:
        case MotionChirpletConfig():
            return {
                "secondary_interpretation": _MOTION_SOURCE_FORM_FUNCTIONAL,
                "presentation": _MOTION_PRESENTATION_FUNCTIONAL,
            }
        case PulseEchoConfig():
            return {
                "secondary_interpretation": _PULSE_ECHO_SOURCE_FORM_FUNCTIONAL,
                "presentation": _PULSE_ECHO_PRESENTATION_FUNCTIONAL,
            }
        case unsupported:
            raise TypeError(
                f"unsupported finite-product evaluation case {unsupported!r}"
            )


def interpret_finite_product_field_output(
    source_case: MotionChirpletConfig | PulseEchoConfig,
    prepared: PreparedTaskBasisAutoencoding,
    summary: FiniteProductChirpletEvaluationSummary,
) -> TaskBasisInterpretation:
    """Interpret the field already folded by the decoder-span exact dual."""

    reconstruction = summary.reconstruction
    match (
        source_case,
        prepared.source_authority.source,
        prepared.source_authority.source_plan,
    ):
        case (
            MotionChirpletConfig(),
            MotionChirpletSource(),
            FiniteProductSourceDocumentPlan() as plan,
        ):
            fields = materialize_motion_evaluation_sampled_fields(
                plan,
                reconstruction.values.device,
            )
            functional_name = _MOTION_SOURCE_FORM_FUNCTIONAL
            temporal_axis_names = ("time_frame",)
            temporal_axis_ordinals = (0,)
            support_axis_names = ("vertical", "horizontal")
            support_axis_ordinals = (1, 2)
        case (
            PulseEchoConfig(),
            PulseEchoSource() as source,
            FiniteProductSourceDocumentPlan() as plan,
        ):
            fields = materialize_pulse_echo_evaluation_sampled_fields(
                source,
                plan,
                reconstruction.values.device,
            )
            functional_name = _PULSE_ECHO_SOURCE_FORM_FUNCTIONAL
            temporal_axis_names = (
                "slow_time_sample",
                "fast_time_sample",
            )
            temporal_axis_ordinals = (0, 1)
            support_axis_names = ("elevation", "azimuth")
            support_axis_ordinals = (2, 3)
        case unsupported:
            raise TypeError(
                "finite-product interpretation has no matching source plan "
                f"{unsupported!r}"
            )
    return packed_field_task_basis_interpretation(
        plan.source_identities,
        fields,
        reconstruction,
        functional_name=functional_name,
        temporal_axis_names=temporal_axis_names,
        temporal_axis_ordinals=temporal_axis_ordinals,
        support_axis_names=support_axis_names,
        support_axis_ordinals=support_axis_ordinals,
    )


def publish_finite_product_field_evaluation_artifacts(
    source_case: MotionChirpletConfig | PulseEchoConfig,
    device: torch.device,
    interpretation: TaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    representative_source_identities: tuple[int, ...],
    source_case_identity: str,
    configuration: Mapping[str, object],
) -> SourceFormArtifactArrival | None:
    """Select and publish either finite-product field presentation."""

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
    match source_case:
        case MotionChirpletConfig():
            presented_targets = target_fields
            presented_reconstructions = reconstruction_fields
            source_form_functional = _MOTION_SOURCE_FORM_FUNCTIONAL
            presentation_functional = _MOTION_PRESENTATION_FUNCTIONAL
        case PulseEchoConfig():
            presented_targets = tuple(
                pulse_echo_chromatic_range_beam_projection(field)
                for field in target_fields
            )
            presented_reconstructions = tuple(
                pulse_echo_chromatic_range_beam_projection(field)
                for field in reconstruction_fields
            )
            source_form_functional = _PULSE_ECHO_SOURCE_FORM_FUNCTIONAL
            presentation_functional = _PULSE_ECHO_PRESENTATION_FUNCTIONAL
        case unsupported:
            raise TypeError(
                f"unsupported finite-product publication case {unsupported!r}"
            )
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


__all__ = [
    "finite_product_field_evaluation_context",
    "interpret_finite_product_field_output",
    "publish_finite_product_field_evaluation_artifacts",
    "pulse_echo_chromatic_range_beam_projection",
]
