"""Named operations over the configured pure-data task-basis source case."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from codec.audio_chirplet_evaluation import (
    audio_chirplet_evaluation_context,
    audio_chirplet_secondary_relation,
    consume_audio_chirplet_artifacts,
    interpret_audio_chirplet_output,
    model_free_audio_chirplet_relation,
    publish_audio_chirplet_evaluation_artifacts,
)
from codec.haar_task_basis_evaluation import (
    consume_haar_task_basis_artifacts,
    haar_task_basis_evaluation_context,
    haar_task_basis_secondary_relation,
    interpret_haar_task_basis_output,
    model_free_haar_task_basis_relation,
    publish_haar_task_basis_evaluation_artifacts,
)
from src.data.audio_chirplet_autoencoding import (
    audio_chirplet_source_metrics,
    open_audio_chirplet_source,
    prepare_audio_chirplet_autoencoding,
    sample_audio_chirplet_source,
)
from src.data.audio_chirplet_task_relation import (
    audio_chirplet_task_metric_relation,
)
from src.data.audio_chirplet_types import AudioChirpletConfig
from src.data.basis_rows import BasisRejectionPolicy, PackedBasisRows
from src.data.haar_task_basis import (
    HaarTaskBasisConfig,
    haar_task_basis_source_metrics,
    haar_task_metric_relation,
    open_haar_task_basis_source,
    prepare_haar_task_basis_autoencoding,
    sample_haar_task_basis_source,
)
from src.data.task_basis_source_case import TaskBasisSourceCase
from src.data.task_basis_types import PreparedTaskBasisAutoencoding
from src.data.task_metric_relation import TaskMetricRelation


def open_task_basis_source(
    source_case: TaskBasisSourceCase,
    *,
    model_configuration: Mapping[str, object],
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) -> object:
    match source_case:
        case AudioChirpletConfig():
            return open_audio_chirplet_source(
                model_configuration=model_configuration,
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
                device=device,
            )
        case HaarTaskBasisConfig() as basis:
            return open_haar_task_basis_source(
                basis,
                model_configuration=model_configuration,
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
                device=device,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def sample_task_basis_source(
    source_case: TaskBasisSourceCase,
    source: object,
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
) -> object:
    match source_case:
        case AudioChirpletConfig():
            return sample_audio_chirplet_source(
                source,
                source_configuration,
                device,
                sample_ids,
            )
        case HaarTaskBasisConfig():
            return sample_haar_task_basis_source(source, sample_ids)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def prepare_task_basis_source_autoencoding(
    source_case: TaskBasisSourceCase,
    source: object,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    policy: BasisRejectionPolicy,
) -> PreparedTaskBasisAutoencoding:
    match source_case:
        case AudioChirpletConfig() as basis:
            return prepare_audio_chirplet_autoencoding(
                source,
                basis,
                model_configuration,
                source_configuration,
                device,
                sample_ids,
                policy,
            )
        case HaarTaskBasisConfig() as basis:
            return prepare_haar_task_basis_autoencoding(
                source,
                basis,
                model_configuration,
                device,
                sample_ids,
                policy,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def task_basis_source_metrics(
    source_case: TaskBasisSourceCase,
    source: object,
) -> Mapping[str, float | int]:
    match source_case:
        case AudioChirpletConfig():
            return audio_chirplet_source_metrics(source)
        case HaarTaskBasisConfig():
            return haar_task_basis_source_metrics(source)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def task_basis_metric_relation(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    match source_case:
        case AudioChirpletConfig() as basis:
            return audio_chirplet_task_metric_relation(
                basis,
                prepared,
                reconstruction,
            )
        case HaarTaskBasisConfig():
            return haar_task_metric_relation(prepared, reconstruction)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def task_basis_evaluation_context(
    source_case: TaskBasisSourceCase,
) -> Mapping[str, object]:
    match source_case:
        case AudioChirpletConfig():
            return audio_chirplet_evaluation_context()
        case HaarTaskBasisConfig() as basis:
            return haar_task_basis_evaluation_context(basis)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def model_free_task_basis_relation(
    source_case: TaskBasisSourceCase,
    source: object,
    source_configuration: Mapping[str, object],
    device: torch.device,
    source_identity: int,
):
    match source_case:
        case AudioChirpletConfig() as basis:
            return model_free_audio_chirplet_relation(
                basis,
                source,
                source_configuration,
                device,
                source_identity,
            )
        case HaarTaskBasisConfig():
            return model_free_haar_task_basis_relation(
                source,
                source_configuration,
                device,
                source_identity,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def interpret_task_basis_output(
    source_case: TaskBasisSourceCase,
    model_configuration: Mapping[str, object],
    prepared: PreparedTaskBasisAutoencoding,
    rows: PackedBasisRows,
    complete_layout: object,
) -> object:
    match source_case:
        case AudioChirpletConfig():
            return interpret_audio_chirplet_output(
                model_configuration,
                prepared,
                rows,
                complete_layout,
            )
        case HaarTaskBasisConfig():
            return interpret_haar_task_basis_output(
                model_configuration,
                prepared,
                rows,
                complete_layout,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def task_basis_secondary_relation(
    source_case: TaskBasisSourceCase,
    interpretation: object,
):
    match source_case:
        case AudioChirpletConfig():
            return audio_chirplet_secondary_relation(interpretation)
        case HaarTaskBasisConfig():
            return haar_task_basis_secondary_relation(interpretation)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def publish_task_basis_evaluation_artifacts(
    source_case: TaskBasisSourceCase,
    device: torch.device,
    prepared: PreparedTaskBasisAutoencoding,
    rows: PackedBasisRows,
    interpretation: object,
    relation: TaskMetricRelation,
    policy: BasisRejectionPolicy,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
):
    match source_case:
        case AudioChirpletConfig():
            return publish_audio_chirplet_evaluation_artifacts(
                device,
                prepared,
                rows,
                interpretation,
                relation,
                policy,
                representative_source_identities,
                configuration,
            )
        case HaarTaskBasisConfig():
            return publish_haar_task_basis_evaluation_artifacts(
                device,
                prepared,
                rows,
                interpretation,
                relation,
                policy,
                representative_source_identities,
                configuration,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def consume_task_basis_artifacts(
    source_case: TaskBasisSourceCase,
    arrival: object,
    output_directory: str,
) -> dict[str, object]:
    match source_case:
        case AudioChirpletConfig():
            return consume_audio_chirplet_artifacts(arrival, output_directory)
        case HaarTaskBasisConfig():
            return consume_haar_task_basis_artifacts(arrival, output_directory)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


__all__ = [
    "consume_task_basis_artifacts",
    "interpret_task_basis_output",
    "model_free_task_basis_relation",
    "open_task_basis_source",
    "prepare_task_basis_source_autoencoding",
    "publish_task_basis_evaluation_artifacts",
    "sample_task_basis_source",
    "task_basis_evaluation_context",
    "task_basis_metric_relation",
    "task_basis_secondary_relation",
    "task_basis_source_metrics",
]
