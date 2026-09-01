"""Pulse-echo exact-dual evaluation and explicit chromatic presentation."""

from __future__ import annotations

import math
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
from src.data.pulse_echo_source_documents import (
    PackedPulseEchoFields,
)


_PULSE_ECHO_SOURCE_FORM_FUNCTIONAL = (
    "finite_product_pulse_echo_chirplet_exact_dual_receiver_field"
)
_PULSE_ECHO_PRESENTATION_FUNCTIONAL = (
    "slow_time_range_beam_maximum_projection_phase_false_color"
)


def pulse_echo_evaluation_context() -> Mapping[str, object]:
    """Publish the source-owned interpretation and presentation identities."""

    return {
        "secondary_interpretation": _PULSE_ECHO_SOURCE_FORM_FUNCTIONAL,
        "presentation": _PULSE_ECHO_PRESENTATION_FUNCTIONAL,
    }


def chromatic_range_beam_projection(values: torch.Tensor) -> torch.Tensor:
    """Apply the pulse-selected chromatic range/beam projection."""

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


def interpret_pulse_echo_output(
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> TaskBasisInterpretation:
    match prepared.source_reference:
        case FiniteProductChirpletTaskSourceEvidence(
            fields=PackedPulseEchoFields() as fields,
        ):
            pass
        case unsupported:
            raise TypeError(
                "pulse-echo interpretation has no source evidence "
                f"{unsupported!r}"
            )
    return packed_field_task_basis_interpretation(
        fields.source_identities,
        fields.samples,
        synthesize_finite_product_chirplets(geometry, rows),
        functional_name=_PULSE_ECHO_SOURCE_FORM_FUNCTIONAL,
        temporal_axis_names=("slow_time_sample", "fast_time_sample"),
        temporal_axis_ordinals=(0, 1),
        support_axis_names=("elevation", "azimuth"),
        support_axis_ordinals=(2, 3),
    )


def publish_pulse_echo_evaluation_artifacts(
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
                tuple(
                    chromatic_range_beam_projection(field)
                    for field in target_fields
                ),
                tuple(
                    chromatic_range_beam_projection(field)
                    for field in reconstruction_fields
                ),
                selection=selection_preparation,
                representative_source_identities=(
                    representative_source_identities
                ),
                source_form_functional=_PULSE_ECHO_SOURCE_FORM_FUNCTIONAL,
                presentation_functional=_PULSE_ECHO_PRESENTATION_FUNCTIONAL,
                video_size=int(configuration["video_size"]),
                video_frame_rate=int(configuration["video_frame_rate"]),
                difference_magnification=float(
                    configuration["difference_magnification"]
                ),
            )


__all__ = [
    "pulse_echo_evaluation_context",
    "interpret_pulse_echo_output",
    "publish_pulse_echo_evaluation_artifacts",
]
