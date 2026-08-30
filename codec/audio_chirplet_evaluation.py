"""Audio-chirplet-owned secondary evaluation operations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from src.data.audio_chirplet_rate_authority import (
    audio_chirplet_reference_clips,
)
from src.data.audio_chirplet_synthesis import synthesize_audio_chirplets
from src.data.audio_waveform_relation import (
    AudioWaveformSynthesisRelation,
    audio_mel_relation_config_from_mapping,
    measure_audio_waveform_synthesis_relation,
)
from src.data.basis_rows import PackedBasisRows
from src.data.task_metric_relation import TaskMetricRelation, TaskMetricTable


class AudioTaskBasisInterpretation(NamedTuple):
    relation: AudioWaveformSynthesisRelation
    reconstruction: object


def audio_chirplet_evaluation_context() -> Mapping[str, object]:
    return {"secondary_interpretation": "canonical_dual_audio_waveform"}


def interpret_audio_chirplet_output(
    evaluation_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> AudioTaskBasisInterpretation:
    """Synthesize from decoded geometry and measure the named source dual."""

    reconstruction = synthesize_audio_chirplets(rows, geometry)
    relation = measure_audio_waveform_synthesis_relation(
        audio_chirplet_reference_clips(prepared.source_reference),
        reconstruction,
        audio_mel_relation_config_from_mapping(
            evaluation_configuration["secondary_metrics"]["audio_synthesis"]
        ),
    )
    return AudioTaskBasisInterpretation(
        relation=relation,
        reconstruction=reconstruction,
    )


def audio_chirplet_secondary_relation(
    interpretation: AudioTaskBasisInterpretation,
) -> TaskMetricRelation:
    """Expose permitted source-form MSE while retaining mel device measures."""

    relation = interpretation.relation
    time = relation.time
    return TaskMetricRelation(
        basis_name="source_assigned_canonical_dual_audio_chirplet_synthesis_v2",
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


__all__ = [
    "AudioTaskBasisInterpretation",
    "audio_chirplet_evaluation_context",
    "audio_chirplet_secondary_relation",
    "interpret_audio_chirplet_output",
]
