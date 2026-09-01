"""Audio-chirplet-owned secondary evaluation operations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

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
from src.data.header import (
    AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL,
    AudioChirpletSynthesisAccumulator,
    AudioChirpletTimeMetricAccumulator,
    AudioChirpletTimeMetricSummary,
    BasisCoefficientMetricCover,
    CoefficientRowSelectionPreparation,
    PackedAudioClips,
    PackedBasisLayout,
    PackedAudioChirpletSynthesis,
    TaskMetricRelation,
    accumulate_audio_chirplet_time_metric_cover_,
    allocate_audio_chirplet_time_metric_accumulator,
    finalize_audio_chirplet_time_metric_accumulator,
    accumulate_audio_chirplet_synthesis_span_,
    allocate_audio_chirplet_synthesis_accumulator,
    finalize_audio_chirplet_synthesis_accumulator,
    audio_mel_relation_config_from_mapping,
    measure_audio_waveform_synthesis_relation,
)


_AUDIO_PRESENTATION_FUNCTIONAL = (
    "sampled_waveform_amplitude_after_source_assigned_chirplet_canonical_dual"
)


class AudioChirpletEvaluationAccumulator(NamedTuple):
    """One source-owned fold state for task-time and source-form evaluation."""

    time_metric: AudioChirpletTimeMetricAccumulator
    synthesis: AudioChirpletSynthesisAccumulator


class AudioChirpletEvaluationSummary(NamedTuple):
    """Final audio coefficient-time and canonical-dual results."""

    time_metric: AudioChirpletTimeMetricSummary
    reconstruction: PackedAudioChirpletSynthesis


def allocate_audio_chirplet_evaluation_accumulator(
    recovered_geometry,
    complete_layout: PackedBasisLayout,
) -> AudioChirpletEvaluationAccumulator:
    """Allocate compact audio state before the decoder's span sweep."""

    synthesis = allocate_audio_chirplet_synthesis_accumulator(
        recovered_geometry
    )
    return AudioChirpletEvaluationAccumulator(
        time_metric=allocate_audio_chirplet_time_metric_accumulator(
            synthesis.functional,
            complete_layout,
        ),
        synthesis=synthesis,
    )


def accumulate_audio_chirplet_evaluation_span_(
    accumulator: AudioChirpletEvaluationAccumulator,
    cover: BasisCoefficientMetricCover,
) -> None:
    """Fold one decoder-owned span through both audio evaluation relations."""

    accumulate_audio_chirplet_time_metric_cover_(
        accumulator.time_metric,
        accumulator.synthesis.functional,
        cover,
    )
    accumulate_audio_chirplet_synthesis_span_(
        accumulator.synthesis,
        cover.reconstruction_values,
        cover.layout,
    )


def finalize_audio_chirplet_evaluation_accumulator(
    accumulator: AudioChirpletEvaluationAccumulator,
) -> AudioChirpletEvaluationSummary:
    """Finalize audio-owned state without materializing coefficient rows."""

    return AudioChirpletEvaluationSummary(
        time_metric=finalize_audio_chirplet_time_metric_accumulator(
            accumulator.time_metric
        ),
        reconstruction=finalize_audio_chirplet_synthesis_accumulator(
            accumulator.synthesis
        ),
    )


def interpret_audio_chirplet_output(
    evaluation_configuration: Mapping[str, object],
    target: PackedAudioClips,
    summary: AudioChirpletEvaluationSummary,
) -> TaskBasisInterpretation:
    """Measure one already-finalized streamed canonical-dual source form."""

    reconstruction = summary.reconstruction
    relation, source_form_reconstruction = measure_audio_waveform_synthesis_relation(
        target,
        reconstruction,
        audio_mel_relation_config_from_mapping(
            evaluation_configuration["secondary_metrics"]["audio_synthesis"]
        ),
    )
    return TaskBasisInterpretation(
        relation=relation,
        target=target,
        reconstruction=source_form_reconstruction,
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
    "AudioChirpletEvaluationAccumulator",
    "AudioChirpletEvaluationSummary",
    "accumulate_audio_chirplet_evaluation_span_",
    "allocate_audio_chirplet_evaluation_accumulator",
    "finalize_audio_chirplet_evaluation_accumulator",
    "interpret_audio_chirplet_output",
    "publish_audio_chirplet_evaluation_artifacts",
]
