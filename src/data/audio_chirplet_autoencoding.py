"""Source-selected audio chirplet functionals for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import torch

from .audio_chirplet import analyze_audio_chirplets
from .audio_chirplet_metadata import audio_chirplet_encoder_packet
from .audio_chirplet_policy import reject_audio_chirplet_coefficients
from .audio_media import (
    PackedAudioClips,
    compile_uniform_audio_clip_schedule,
    load_audio_media_population,
    pack_audio_clips,
)
from .dataset_service import dataset_client_metrics
from .task_basis_types import PreparedTaskBasisAutoencoding
from .basis_rows import BasisRejectionPolicy


def open_audio_chirplet_source(
    *,
    model_configuration: Mapping[str, object],
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) :
    """Open the configured content-addressed audio population."""

    match source_configuration:
        case {
            "case": "audio_chirplet_media_v1",
        }:
            return load_audio_media_population(
                dataset_configuration,
                source_configuration,
            )
        case values:
            raise TypeError(f"unsupported audio source configuration {values!r}")


def sample_audio_chirplet_source(
    population,
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
) -> PackedAudioClips:
    match source_configuration:
        case {
            "case": "audio_chirplet_media_v1",
            "durations_seconds": list() as durations_seconds,
            "sampling_seed": int() as sampling_seed,
        }:
            pass
        case values:
            raise TypeError(f"unsupported audio source configuration {values!r}")
    identities = torch.tensor(tuple(sample_ids), dtype=torch.int64)
    schedule = compile_uniform_audio_clip_schedule(
        identities,
        population,
        durations_seconds=tuple(
            int(value) for value in durations_seconds
        ),
        sampling_seed=sampling_seed,
    )
    return pack_audio_clips(population, schedule, device=device)


def prepare_audio_chirplet_autoencoding(
    population,
    chirplet,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    policy: BasisRejectionPolicy,
) -> PreparedTaskBasisAutoencoding:
    clips = sample_audio_chirplet_source(
        population,
        source_configuration,
        device,
        sample_ids,
    )
    metadata = model_configuration["metadata_rvq"]
    complete = analyze_audio_chirplets(
        clips,
        chirplet,
        descriptor_width=int(metadata["descriptor_width"]),
    )
    target = reject_audio_chirplet_coefficients(complete, policy)
    return PreparedTaskBasisAutoencoding(
        source_reference=clips,
        target=target,
        encoder=audio_chirplet_encoder_packet(
            target,
        ),
        policy=policy,
    )


def audio_chirplet_source_metrics(source) -> Mapping[str, float | int]:
    """Report this source's dataset transport counters.

    Moved here (2026-08-26) from the deleted shared dispatcher
    ``src/data/task_basis_autoencoding.py``: which counters a source can
    report is source-owned knowledge, so it belongs beside the source's
    open/sample/prepare functionals and is reached through its
    ``TaskBasisSourceBinding`` rather than a shared ``match basis`` case.
    """

    return {
        "reachable_replica_count": len(source.dataset.replicas),
        "desired_replica_count": source.dataset.desired_replica_count,
        **dataset_client_metrics(source.dataset),
    }


__all__ = [
    "audio_chirplet_source_metrics",
    "open_audio_chirplet_source",
    "prepare_audio_chirplet_autoencoding",
    "sample_audio_chirplet_source",
]
