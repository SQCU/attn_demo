"""Independent secondary evaluation transforms for each task-basis case."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.audio_chirplet_artifacts import (
    consume_audio_chirplet_artifacts,
    publish_audio_chirplet_artifacts,
)
from codec.haar_task_basis_artifacts import (
    consume_haar_task_basis_artifacts,
    publish_haar_task_basis_artifacts,
)
from codec.metric_figure_rendering import metric_figure_layout_from_mapping
from src.data.audio_chirplet import (
    AudioChirpletConfig,
    complete_audio_chirplet_frame_roundtrip,
    synthesize_audio_chirplets,
)
from src.data.audio_waveform_relation import (
    AudioWaveformSynthesisRelation,
    audio_mel_relation_config_from_mapping,
    measure_audio_waveform_synthesis_relation,
)
from src.data.basis_rows import BasisRejectionPolicy, PackedBasisRows
from src.data.coefficients import pack_subbands, unpack_subbands
from src.data.haar_task_basis import HaarTaskBasisConfig
from src.data.task_basis_autoencoding import sample_task_basis_source
from src.data.task_metric_relation import TaskMetricRelation


class TaskBasisSecondaryRelation(NamedTuple):
    source_identities: torch.Tensor
    metric_names: tuple[str, ...]
    metric_columns: torch.Tensor


class AudioTaskBasisInterpretation(NamedTuple):
    relation: AudioWaveformSynthesisRelation
    reconstruction: object


class HaarTaskBasisInterpretation(NamedTuple):
    pass


def task_basis_evaluation_context(basis) -> Mapping[str, object]:
    match basis:
        case AudioChirpletConfig():
            return {"secondary_interpretation": "canonical_dual_audio_waveform"}
        case HaarTaskBasisConfig():
            return {
                "secondary_interpretation": None,
                "coefficient_plane": "haar_mallat_coordinate_layout",
                "transform": basis.transform,
            }


def model_free_task_basis_relation(
    basis,
    source,
    source_configuration: Mapping[str, object],
    device: torch.device,
    source_identity: int,
) -> TaskBasisSecondaryRelation:
    sampled = sample_task_basis_source(
        basis,
        source,
        source_configuration,
        device,
        (source_identity,),
    )
    match basis:
        case AudioChirpletConfig():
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
        case HaarTaskBasisConfig():
            errors = []
            scalar_counts = []
            for document in range(sampled.document_count):
                coefficients = sampled.document(document)
                repacked = pack_subbands(
                    unpack_subbands(coefficients.bricks, coefficients.layout),
                    coefficients.layout,
                )
                scalar_count = (
                    coefficients.layout.coefficient_count
                    * coefficients.layout.channels
                )
                errors.append(
                    (coefficients.bricks - repacked)
                    .to(torch.float32)
                    .square()
                    .sum()
                    / scalar_count
                )
                scalar_counts.append(scalar_count)
            error = torch.stack(errors)
            return TaskBasisSecondaryRelation(
                source_identities=torch.full(
                    (error.shape[0],),
                    source_identity,
                    dtype=torch.int64,
                    device=error.device,
                ),
                metric_names=(
                    "coefficient_storage_roundtrip_mse",
                    "coefficient_scalar_count",
                ),
                metric_columns=torch.stack(
                    (
                        error,
                        torch.tensor(
                            scalar_counts,
                            dtype=torch.float32,
                            device=error.device,
                        ),
                    ),
                    dim=1,
                ),
            )


def interpret_task_basis_output(
    basis,
    model_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    complete_layout,
):
    match basis:
        case AudioChirpletConfig():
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
        case HaarTaskBasisConfig():
            return HaarTaskBasisInterpretation()


def task_basis_secondary_relation(interpretation):
    match interpretation:
        case AudioTaskBasisInterpretation():
            return TaskBasisSecondaryRelation(
                source_identities=interpretation.relation.sample_ids,
                metric_names=interpretation.relation.metric_names,
                metric_columns=interpretation.relation.metric_columns,
            )
        case HaarTaskBasisInterpretation():
            return None


def publish_task_basis_artifacts(
    basis,
    device: torch.device,
    prepared,
    rows: PackedBasisRows,
    interpretation,
    relation: TaskMetricRelation,
    policy: BasisRejectionPolicy,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
):
    match basis:
        case AudioChirpletConfig():
            match interpretation:
                case AudioTaskBasisInterpretation():
                    reconstruction = interpretation.reconstruction
                    secondary_time_relation = interpretation.relation.time
            return publish_audio_chirplet_artifacts(
                device,
                prepared.source_reference,
                reconstruction,
                prepared.target,
                rows,
                relation,
                secondary_time_relation,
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
        case HaarTaskBasisConfig():
            return publish_haar_task_basis_artifacts(
                device,
                prepared.target,
                rows,
                relation,
                policy_name=policy.name,
                critical_epsilon=policy.critical_epsilon,
                child_logit_tail_mass=policy.child_logit_tail_mass,
                representative_source_identities=representative_source_identities,
                coefficient_atlas_size=int(
                    configuration["coefficient_atlas_size"]
                ),
                coefficient_error_magnification=float(
                    configuration["coefficient_error_magnification"]
                ),
            )


def consume_task_basis_artifacts(basis, arrival, output_directory: str):
    match basis:
        case AudioChirpletConfig():
            return consume_audio_chirplet_artifacts(arrival, output_directory)
        case HaarTaskBasisConfig():
            return consume_haar_task_basis_artifacts(arrival, output_directory)


__all__ = [
    "AudioTaskBasisInterpretation",
    "HaarTaskBasisInterpretation",
    "TaskBasisSecondaryRelation",
    "consume_task_basis_artifacts",
    "interpret_task_basis_output",
    "model_free_task_basis_relation",
    "publish_task_basis_artifacts",
    "task_basis_evaluation_context",
    "task_basis_secondary_relation",
]
