"""Audio-chirplet-owned secondary evaluation operations."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from codec.document_presentation import (
    SourceFormArtifactArrival,
    SourceFormArtifactIdentity,
    SourceFormAudioPresentation,
    publish_source_form_audio_artifacts,
)
from codec.field_temporal_metric_relation import (
    selected_representative_packed_field_pairs,
)
from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.audio_chirplet_rate_authority import (
    AudioChirpletSourceEvidence,
)
from src.data.header import (
    CoefficientRowSelectionPreparation,
    PackedBasisRows,
    PackedAudioChirpletSynthesis,
    TaskMetricRelation,
    synthesize_audio_chirplets,
)
from src.data.audio_waveform_relation import (
    AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL,
    audio_mel_relation_config_from_mapping,
    measure_audio_waveform_synthesis_relation,
)


_AUDIO_PRESENTATION_FUNCTIONAL = (
    "sampled_waveform_amplitude_after_source_assigned_chirplet_canonical_dual"
)


def interpret_audio_chirplet_output(
    evaluation_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> TaskBasisInterpretation:
    """Synthesize from decoded geometry and measure the named source dual."""

    reconstruction = synthesize_audio_chirplets(rows, geometry)
    match prepared.source_reference:
        case AudioChirpletSourceEvidence(source_clips=target):
            pass
        case unsupported:
            raise TypeError(
                f"audio interpretation has no source evidence {unsupported!r}"
            )
    measurement = measure_audio_waveform_synthesis_relation(
        target,
        reconstruction,
        audio_mel_relation_config_from_mapping(
            evaluation_configuration["secondary_metrics"]["audio_synthesis"]
        ),
    )
    return TaskBasisInterpretation(
        relation=measurement.relation,
        target=target,
        reconstruction=measurement.source_form_reconstruction,
    )


def publish_audio_chirplet_evaluation_artifacts(
    device: torch.device,
    interpretation: TaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    representative_source_identities: tuple[int, ...],
    source_case_identity: str,
    configuration: Mapping[str, object],
) -> SourceFormArtifactArrival | None:
    """Publish only selected waveform forms and their ``4 * difference``."""

    target = interpretation.target
    reconstruction = interpretation.reconstruction
    match target, reconstruction:
        case (None, _) | (_, None):
            return None
        case target, PackedAudioChirpletSynthesis() as reconstruction:
            pass
    selected, target_waveforms, reconstruction_waveforms = (
        selected_representative_packed_field_pairs(
            relation,
            target.samples,
            reconstruction.samples,
            representative_source_identities,
        )
    )
    return publish_source_form_audio_artifacts(
        device,
        selected,
        target_waveforms,
        reconstruction_waveforms,
        SourceFormArtifactIdentity(
            source_case_identity,
            AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL,
            _AUDIO_PRESENTATION_FUNCTIONAL,
            selection_preparation,
            selection_replay_seed,
            representative_source_identities,
        ),
        SourceFormAudioPresentation(
            target.sample_rate,
            int(configuration["difference_video_frame_count"]),
            int(configuration["difference_video_size"]),
            int(configuration["difference_video_frame_rate"]),
            4.0,
        ),
    )


__all__ = [
    "interpret_audio_chirplet_output",
    "publish_audio_chirplet_evaluation_artifacts",
]
