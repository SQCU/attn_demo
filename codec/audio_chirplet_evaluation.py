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
from src.data.header import (
    AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL,
    AudioChirpletSynthesisAccumulator,
    BasisCoefficientMetricCover,
    CoefficientRowSelectionPreparation,
    PackedAudioClips,
    PackedAudioChirpletSynthesis,
    TaskMetricRelation,
    accumulate_audio_chirplet_synthesis_span_,
    allocate_audio_chirplet_synthesis_accumulator,
    finalize_audio_chirplet_synthesis_accumulator,
    measure_audio_waveform_synthesis_relation,
)


_AUDIO_PRESENTATION_FUNCTIONAL = (
    "sampled_waveform_amplitude_after_source_assigned_chirplet_canonical_dual"
)


def allocate_audio_chirplet_evaluation_accumulator(
    recovered_geometry,
) -> AudioChirpletSynthesisAccumulator:
    """Allocate exact canonical-dual state before the decoder span sweep."""

    return allocate_audio_chirplet_synthesis_accumulator(recovered_geometry)


def accumulate_audio_chirplet_evaluation_span_(
    accumulator: AudioChirpletSynthesisAccumulator,
    cover: BasisCoefficientMetricCover,
) -> None:
    """Fold one decoder-owned span through exact canonical-dual synthesis."""

    accumulate_audio_chirplet_synthesis_span_(
        accumulator,
        cover.reconstruction_values,
        cover.layout,
    )


def finalize_audio_chirplet_evaluation_accumulator(
    accumulator: AudioChirpletSynthesisAccumulator,
) -> PackedAudioChirpletSynthesis:
    """Finalize exact canonical-dual synthesis."""

    return finalize_audio_chirplet_synthesis_accumulator(accumulator)


def interpret_audio_chirplet_output(
    target: PackedAudioClips,
    reconstruction: PackedAudioChirpletSynthesis,
) -> TaskBasisInterpretation:
    """Measure one already-finalized streamed canonical-dual source form."""

    relation, source_form_reconstruction = measure_audio_waveform_synthesis_relation(
        target,
        reconstruction,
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
    "accumulate_audio_chirplet_evaluation_span_",
    "allocate_audio_chirplet_evaluation_accumulator",
    "finalize_audio_chirplet_evaluation_accumulator",
    "interpret_audio_chirplet_output",
    "publish_audio_chirplet_evaluation_artifacts",
]
