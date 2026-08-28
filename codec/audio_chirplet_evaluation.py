"""Audio-chirplet-owned secondary evaluation operations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.audio_chirplet_artifacts import (
    consume_audio_chirplet_artifacts,
    publish_audio_chirplet_artifacts,
)
from codec.metric_figure_rendering import metric_figure_layout_from_mapping
from src.data.audio_chirplet import (
    AudioChirpletConfig,
    complete_audio_chirplet_frame_roundtrip,
    synthesize_audio_chirplets,
)
from src.data.audio_chirplet_autoencoding import sample_audio_chirplet_source
from src.data.audio_chirplet_rate_authority import (
    audio_chirplet_reference_clips,
)
from src.data.audio_waveform_relation import (
    AudioWaveformSynthesisRelation,
    audio_mel_relation_config_from_mapping,
    measure_audio_waveform_synthesis_relation,
)
from src.data.basis_rows import BasisRejectionPolicy, PackedBasisRows
from src.data.task_metric_relation import TaskMetricRelation, TaskMetricTable


class AudioTaskBasisInterpretation(NamedTuple):
    relation: AudioWaveformSynthesisRelation
    reconstruction: object


def audio_chirplet_evaluation_context() -> Mapping[str, object]:
    return {"secondary_interpretation": "canonical_dual_audio_waveform"}


def model_free_audio_chirplet_relation(
    basis: AudioChirpletConfig,
    source,
    source_configuration: Mapping[str, object],
    device: torch.device,
    source_identity: int,
) -> TaskMetricRelation:
    sampled = sample_audio_chirplet_source(
        source,
        source_configuration,
        device,
        (source_identity,),
    )
    measured = complete_audio_chirplet_frame_roundtrip(sampled, basis)
    identities = torch.full(
        (measured.synthesis_amplitude_mse.shape[0],),
        source_identity,
        dtype=torch.int64,
        device=measured.synthesis_amplitude_mse.device,
    )
    return TaskMetricRelation(
        basis_name="source_assigned_audio_chirplet_frame_roundtrip_v2",
        retained_population_tables=("secondary_document",),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=identities[:, None],
                metric_names=(
                    (
                        "secondary_amplitude_mse_after_"
                        "source_assigned_canonical_dual_audio_chirplet_"
                        "synthesis_v2"
                    ),
                    "source_assigned_frame_coefficient_roundtrip_mse_v2",
                    "source_assigned_frame_coefficient_scalar_count_v2",
                ),
                metric_columns=torch.stack(
                    (
                        measured.synthesis_amplitude_mse,
                        measured.coefficient_mse,
                        measured.coefficient_scalar_counts.to(torch.float32),
                    ),
                    dim=1,
                ),
            ),
        ),
    )


def interpret_audio_chirplet_output(
    evaluation_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> AudioTaskBasisInterpretation:
    reconstruction = synthesize_audio_chirplets(
        rows,
        geometry,
    )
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
    relation = interpretation.relation
    time = relation.time
    return TaskMetricRelation(
        basis_name="source_assigned_canonical_dual_audio_chirplet_synthesis_v2",
        retained_population_tables=(
            "secondary_document",
            "secondary_mel_time",
        ),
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
    policy: BasisRejectionPolicy,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
):
    return publish_audio_chirplet_artifacts(
        device,
        audio_chirplet_reference_clips(prepared.source_reference),
        interpretation.reconstruction,
        prepared.target,
        rows,
        prepared.encoder.complete_layout,
        relation,
        interpretation.relation.time,
        policy_name=policy.name,
        critical_epsilon=policy.critical_epsilon,
        child_logit_tail_mass=policy.child_logit_tail_mass,
        representative_source_identities=representative_source_identities,
        coefficient_atlas_frame_count=int(
            configuration["coefficient_atlas_frame_count"]
        ),
        coefficient_atlas_size=int(
            configuration["coefficient_atlas_size"]
        ),
        coefficient_atlas_contrast_magnification=float(
            configuration["coefficient_atlas_contrast_magnification"]
        ),
        metric_figure_layout=metric_figure_layout_from_mapping(
            configuration["metric_figures"]
        ),
    )


__all__ = [
    "AudioTaskBasisInterpretation",
    "audio_chirplet_evaluation_context",
    "audio_chirplet_secondary_relation",
    "consume_audio_chirplet_artifacts",
    "interpret_audio_chirplet_output",
    "model_free_audio_chirplet_relation",
    "publish_audio_chirplet_evaluation_artifacts",
]
