"""Source-selected audio chirplet functionals for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import torch

from .audio_chirplet import analyze_audio_chirplets, audio_chirplet_config_from_mapping
from .basis_rows import BasisRejectionPolicy
from .audio_chirplet_metadata import audio_chirplet_encoder_packet
from .audio_media import (
    PackedAudioClips,
    compile_uniform_audio_clip_schedule,
    load_audio_media_population,
    pack_audio_clips,
)
from .task_basis_types import PreparedTaskBasisAutoencoding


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
    match chirplet.boundary_law:
        case "zero_extend_final_root_span_v1":
            match chirplet.coordinate_order:
                case (
                    "span",
                    "refinement_depth",
                    "time",
                    "gauge",
                ):
                    target = analyze_audio_chirplets(clips, chirplet, policy)
                case values:
                    raise TypeError(
                        f"unsupported chirplet coordinate order {values!r}"
                    )
        case values:
            raise TypeError(f"unsupported chirplet boundary law {values!r}")
    metadata = model_configuration["metadata_rvq"]
    return PreparedTaskBasisAutoencoding(
        source_reference=clips,
        target=target,
        encoder=audio_chirplet_encoder_packet(
            target,
            policy,
            descriptor_width=int(metadata["descriptor_width"]),
        ),
        policy=policy,
    )


__all__ = [
    "open_audio_chirplet_source",
    "prepare_audio_chirplet_autoencoding",
    "sample_audio_chirplet_source",
]
