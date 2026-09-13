"""Audio-chirplet-owned secondary evaluation operations."""

from __future__ import annotations

from collections.abc import Mapping
import torch

from codec.task_basis_formats import TEMPORAL_DIFFERENCE_COLOR
from codec.document_presentation import (
    SourceFormArtifactArrival,
    SourceFormArtifactIdentity,
    SourceFormAudioPresentation,
    publish_source_form_artifacts,
    source_form_audio_stream,
)
from codec.field_temporal_metric_relation import (
    SampledFieldSourceFormFunctional,
    packed_field_source_form_interpretation,
    selected_representative_packed_field_pairs,
)
from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.header import (
    Selection,
    PackedAudioChirpletSynthesis,
    PackedSampledFields,
    TaskMetricRelation,
)


AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL = SampledFieldSourceFormFunctional(
    "source_assigned_canonical_dual_audio_chirplet_synthesis_v2",
    "error_after_source_assigned_chirplet_canonical_dual_mse_v2",
)
AUDIO_CHIRPLET_PRESENTATION_FUNCTIONAL = (
    "sampled_waveform_amplitude_after_source_assigned_chirplet_canonical_dual"
)


def interpret_audio_chirplet_output(
    source_identities: torch.Tensor,
    sample_rate: int,
    target: PackedSampledFields,
    reconstruction: PackedAudioChirpletSynthesis,
) -> TaskBasisInterpretation:
    """Measure one already-finalized streamed canonical-dual source form."""

    sampled_field_interpretation = packed_field_source_form_interpretation(
        source_identities,
        target,
        reconstruction.samples,
        functional=AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL,
        additional_compatibility=torch.equal(
            reconstruction.sample_rates,
            torch.full_like(reconstruction.sample_rates, sample_rate),
        ),
    )
    return TaskBasisInterpretation(
        sampled_field_interpretation.relation,
        target,
        reconstruction,
    )


def publish_audio_chirplet_evaluation_artifacts(
    device: torch.device,
    interpretation: TaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection: Selection,
    selection_replay_seed: int,
    representative_source_identities: tuple[int, ...],
    source_case_identity: str,
    configuration: Mapping[str, object],
) -> SourceFormArtifactArrival:
    """Publish only selected waveform forms and their ``4 * difference``."""

    match interpretation.target, interpretation.reconstruction:
        case (
            PackedSampledFields() as target,
            PackedAudioChirpletSynthesis() as reconstruction,
        ):
            pass
        case unsupported:
            raise TypeError(
                "audio publication requires target and reconstruction, got "
                f"{unsupported!r}"
            )
    selected, target_waveforms, reconstruction_waveforms = (
        selected_representative_packed_field_pairs(
            relation,
            target,
            reconstruction.samples,
            representative_source_identities,
        )
    )
    presentation = SourceFormAudioPresentation(
        int(reconstruction.sample_rates[0]),
        int(configuration["difference_video_frame_count"]),
        int(configuration["difference_video_size"]),
        int(configuration["difference_video_frame_rate"]),
        TEMPORAL_DIFFERENCE_COLOR,
    )
    return publish_source_form_artifacts(
        device,
        selected,
        source_form_audio_stream(
            target_waveforms,
            reconstruction_waveforms,
            device,
            presentation,
        ),
        SourceFormArtifactIdentity(
            source_case_identity,
            AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL.basis_name,
            AUDIO_CHIRPLET_PRESENTATION_FUNCTIONAL,
            selection,
            selection_replay_seed,
            representative_source_identities,
        ),
        presentation,
    )


__all__ = [
    "AUDIO_CHIRPLET_PRESENTATION_FUNCTIONAL",
    "AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL",
    "interpret_audio_chirplet_output",
    "publish_audio_chirplet_evaluation_artifacts",
]
