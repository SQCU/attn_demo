"""Audio-chirplet-owned secondary evaluation functionals.

CLEANUP NOTE (2026-08-26): these implementations previously lived as the
``case AudioChirpletConfig():`` arms of five ``match basis`` statements in
the shared ``codec/task_basis_evaluation_operations.py`` (deleted).  The
bodies are unchanged; only the dispatch moved.  They are reached exclusively
through this source's ``TaskBasisSourceBinding`` resolved at configuration
time (``codec/task_basis_source_bindings.py``), so shared train/evaluation
code no longer names an audio class anywhere.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.audio_chirplet_artifacts import (
    consume_audio_chirplet_artifacts,
    publish_audio_chirplet_artifacts,
)
from codec.metric_figure_rendering import metric_figure_layout_from_mapping
from codec.task_basis_evaluation import TaskBasisSecondaryRelation
from src.data.audio_chirplet import (
    AudioChirpletConfig,
    complete_audio_chirplet_frame_roundtrip,
    synthesize_audio_chirplets,
)
from src.data.audio_chirplet_autoencoding import sample_audio_chirplet_source
from src.data.audio_waveform_relation import (
    AudioWaveformSynthesisRelation,
    audio_mel_relation_config_from_mapping,
    measure_audio_waveform_synthesis_relation,
)
from src.data.basis_rows import BasisRejectionPolicy, PackedBasisRows
from src.data.task_metric_relation import TaskMetricRelation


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
) -> TaskBasisSecondaryRelation:
    sampled = sample_audio_chirplet_source(
        source,
        source_configuration,
        device,
        (source_identity,),
    )
    measured = complete_audio_chirplet_frame_roundtrip(sampled, basis)
    return TaskBasisSecondaryRelation(
        source_identities=torch.full(
            (measured.synthesis_amplitude_mse.shape[0],),
            source_identity,
            dtype=torch.int64,
            device=measured.synthesis_amplitude_mse.device,
        ),
        metric_names=(
            (
                "secondary_amplitude_mse_after_"
                "canonical_dual_audio_chirplet_synthesis"
            ),
            "complete_frame_coefficient_roundtrip_mse",
            "complete_frame_coefficient_scalar_count",
        ),
        metric_columns=torch.stack(
            (
                measured.synthesis_amplitude_mse,
                measured.coefficient_mse,
                measured.coefficient_scalar_counts.to(torch.float32),
            ),
            dim=1,
        ),
    )


def interpret_audio_chirplet_output(
    model_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    complete_layout,
) -> AudioTaskBasisInterpretation:
    reconstruction = synthesize_audio_chirplets(
        prepared.target,
        rows,
    )
    relation = measure_audio_waveform_synthesis_relation(
        prepared.source_reference,
        reconstruction,
        audio_mel_relation_config_from_mapping(
            model_configuration["secondary_metrics"]["audio_synthesis"]
        ),
    )
    return AudioTaskBasisInterpretation(
        relation=relation,
        reconstruction=reconstruction,
    )


def audio_chirplet_secondary_relation(
    interpretation: AudioTaskBasisInterpretation,
) -> TaskBasisSecondaryRelation:
    return TaskBasisSecondaryRelation(
        source_identities=interpretation.relation.sample_ids,
        metric_names=interpretation.relation.metric_names,
        metric_columns=interpretation.relation.metric_columns,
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
        prepared.source_reference,
        interpretation.reconstruction,
        prepared.target,
        rows,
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
        coefficient_error_magnification=float(
            configuration["coefficient_error_magnification"]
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
