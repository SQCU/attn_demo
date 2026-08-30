"""Audio-chirplet-owned secondary evaluation operations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.document_presentation import (
    SourceFormArtifactArrival,
    consume_source_form_artifacts,
    publish_source_form_audio_artifacts,
    selected_packed_waveforms,
)
from codec.task_basis_artifacts import (
    representative_document_indices,
    task_metric_table,
)
from src.data.audio_chirplet_rate_authority import (
    audio_chirplet_reference_clips,
)
from src.data.audio_chirplet_synthesis import (
    PackedAudioChirpletSynthesis,
    synthesize_audio_chirplets,
)
from src.data.audio_waveform_relation import (
    AudioWaveformSynthesisRelation,
    audio_mel_relation_config_from_mapping,
    measure_audio_waveform_synthesis_relation,
)
from src.data.header import (
    PackedBasisRows,
    TaskMetricRelation,
    TaskMetricTable,
)
from src.data.task_basis_types import UniformCoefficientRowPDFPreparation


_AUDIO_SOURCE_FORM_FUNCTIONAL = (
    "source_assigned_canonical_dual_audio_chirplet_synthesis_v2"
)
_AUDIO_PRESENTATION_FUNCTIONAL = (
    "sampled_waveform_amplitude_after_source_assigned_chirplet_canonical_dual"
)


class AudioTaskBasisInterpretation(NamedTuple):
    relation: AudioWaveformSynthesisRelation
    reconstruction: PackedAudioChirpletSynthesis | None


def _audio_source_forms_match(target, reconstruction) -> bool:
    return (
        target.sample_rate == reconstruction.sample_rate
        and torch.equal(target.document_offsets, reconstruction.document_offsets)
        and torch.equal(target.channel_counts, reconstruction.channel_counts)
    )


def audio_chirplet_evaluation_context() -> Mapping[str, object]:
    return {
        "secondary_interpretation": _AUDIO_SOURCE_FORM_FUNCTIONAL,
        "presentation": _AUDIO_PRESENTATION_FUNCTIONAL,
    }


def interpret_audio_chirplet_output(
    evaluation_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> AudioTaskBasisInterpretation:
    """Synthesize from decoded geometry and measure the named source dual."""

    reconstruction = synthesize_audio_chirplets(rows, geometry)
    target = audio_chirplet_reference_clips(prepared.source_reference)
    relation = measure_audio_waveform_synthesis_relation(
        target,
        reconstruction,
        audio_mel_relation_config_from_mapping(
            evaluation_configuration["secondary_metrics"]["audio_synthesis"]
        ),
    )
    return AudioTaskBasisInterpretation(
        relation=relation,
        reconstruction=(
            reconstruction
            if _audio_source_forms_match(target, reconstruction)
            else None
        ),
    )


def audio_chirplet_secondary_relation(
    interpretation: AudioTaskBasisInterpretation,
) -> TaskMetricRelation:
    """Expose permitted source-form MSE while retaining mel device measures."""

    relation = interpretation.relation
    time = relation.time
    return TaskMetricRelation(
        basis_name=_AUDIO_SOURCE_FORM_FUNCTIONAL,
        retained_population_tables=("secondary_document",),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=relation.sample_ids[:, None],
                metric_names=relation.metric_names,
                metric_columns=relation.metric_columns,
            ),
            TaskMetricTable(
                name="secondary_mel_time",
                axis_names=(
                    "source_identity",
                    "mel_frame_center_nanoseconds",
                ),
                axis_coordinates=torch.stack(
                    (
                        time.sample_ids,
                        torch.round(time.seconds * 1_000_000_000).to(
                            torch.int64
                        ),
                    ),
                    dim=1,
                ),
                metric_names=time.metric_names,
                metric_columns=time.metric_columns,
            ),
        ),
    )


def publish_audio_chirplet_evaluation_artifacts(
    device: torch.device,
    prepared,
    rows: PackedBasisRows,
    interpretation: AudioTaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection_preparation: UniformCoefficientRowPDFPreparation,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
) -> SourceFormArtifactArrival | None:
    """Publish only selected waveform forms and their ``4 * difference``."""

    del rows
    target = audio_chirplet_reference_clips(prepared.source_reference)
    reconstruction = interpretation.reconstruction
    match reconstruction:
        case None:
            return None
        case PackedAudioChirpletSynthesis():
            pass
    selected = representative_document_indices(
        task_metric_table(relation, "document"),
        representative_source_identities,
    )
    selected_documents = tuple(int(value) for value in selected)
    target_waveforms = selected_packed_waveforms(
        target.values,
        target.document_offsets,
        target.channel_counts,
        selected_documents,
    )
    reconstruction_waveforms = selected_packed_waveforms(
        reconstruction.values,
        reconstruction.document_offsets,
        reconstruction.channel_counts,
        selected_documents,
    )
    return publish_source_form_audio_artifacts(
        device,
        selected,
        target_waveforms,
        reconstruction_waveforms,
        selection=selection_preparation,
        representative_source_identities=representative_source_identities,
        source_form_functional=_AUDIO_SOURCE_FORM_FUNCTIONAL,
        presentation_functional=_AUDIO_PRESENTATION_FUNCTIONAL,
        target_sample_rate=target.sample_rate,
        reconstruction_sample_rate=reconstruction.sample_rate,
        difference_video_frame_count=int(
            configuration["difference_video_frame_count"]
        ),
        difference_video_size=int(configuration["difference_video_size"]),
        difference_video_frame_rate=int(
            configuration["difference_video_frame_rate"]
        ),
        difference_magnification=4.0,
    )


def consume_audio_chirplet_artifacts(
    arrival: SourceFormArtifactArrival,
    output_directory: str,
) -> dict[str, object]:
    return consume_source_form_artifacts(arrival, output_directory)


__all__ = [
    "AudioTaskBasisInterpretation",
    "audio_chirplet_evaluation_context",
    "audio_chirplet_secondary_relation",
    "consume_audio_chirplet_artifacts",
    "interpret_audio_chirplet_output",
    "publish_audio_chirplet_evaluation_artifacts",
]
