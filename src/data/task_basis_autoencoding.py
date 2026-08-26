"""One source-selection boundary for every literal task-basis document."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from .audio_chirplet_autoencoding import (
    open_audio_chirplet_source,
    prepare_audio_chirplet_autoencoding,
    sample_audio_chirplet_source,
)
from .audio_chirplet_types import AudioChirpletConfig
from .dataset_service import dataset_client_metrics
from .haar_task_basis import (
    HaarTaskBasisConfig,
    open_haar_task_basis_source,
    prepare_haar_task_basis_autoencoding,
    sample_haar_task_basis_source,
)


def open_task_basis_source(
    *,
    basis,
    model_configuration: Mapping[str, object],
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) :
    """Open exactly one source case before model execution."""

    match basis:
        case AudioChirpletConfig():
            return open_audio_chirplet_source(
                model_configuration=model_configuration,
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
                device=device,
            )
        case HaarTaskBasisConfig():
            return open_haar_task_basis_source(
                model_configuration=model_configuration,
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
                device=device,
            )
        case values:
            raise TypeError(f"unsupported task basis {values!r}")


def sample_task_basis_source(
    basis,
    source,
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids,
):
    match basis:
        case AudioChirpletConfig():
            return sample_audio_chirplet_source(
                source,
                source_configuration,
                device,
                sample_ids,
            )
        case HaarTaskBasisConfig():
            return sample_haar_task_basis_source(source, sample_ids)
        case values:
            raise TypeError(f"unsupported task basis {values!r}")


def prepare_task_basis_autoencoding(
    basis,
    source,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids,
    policy,
):
    match basis:
        case AudioChirpletConfig():
            return prepare_audio_chirplet_autoencoding(
                source,
                basis,
                model_configuration,
                source_configuration,
                device,
                sample_ids,
                policy,
            )
        case HaarTaskBasisConfig():
            return prepare_haar_task_basis_autoencoding(
                source,
                basis,
                model_configuration,
                device,
                sample_ids,
                policy,
            )
        case values:
            raise TypeError(f"unsupported task basis {values!r}")


def task_basis_source_metrics(basis, source) -> Mapping[str, float | int]:
    match basis:
        case AudioChirpletConfig():
            return {
                "reachable_replica_count": len(source.dataset.replicas),
                "desired_replica_count": source.dataset.desired_replica_count,
                **dataset_client_metrics(source.dataset),
            }
        case HaarTaskBasisConfig():
            return {}
        case values:
            raise TypeError(f"unsupported task basis {values!r}")


__all__ = [
    "open_task_basis_source",
    "prepare_task_basis_autoencoding",
    "sample_task_basis_source",
    "task_basis_source_metrics",
]
