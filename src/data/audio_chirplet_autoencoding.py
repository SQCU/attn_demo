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
    data_configuration: Mapping[str, object],
    device: torch.device,
) :
    """Open the configured content-addressed audio population."""

    values = data_configuration["config"]
    return load_audio_media_population(values["dataset"])


def sample_audio_chirplet_source(
    population,
    data_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
) -> PackedAudioClips:
    values = data_configuration["config"]
    identities = torch.tensor(tuple(sample_ids), dtype=torch.int64)
    schedule = compile_uniform_audio_clip_schedule(
        identities,
        population,
        durations_seconds=tuple(
            int(value) for value in values["durations_seconds"]
        ),
        sampling_seed=int(values["sampling_seed"]),
    )
    return pack_audio_clips(population, schedule, device=device)


def prepare_audio_chirplet_autoencoding(
    population,
    chirplet,
    model_configuration: Mapping[str, object],
    data_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    policy: BasisRejectionPolicy,
) -> PreparedTaskBasisAutoencoding:
    clips = sample_audio_chirplet_source(
        population,
        data_configuration,
        device,
        sample_ids,
    )
    match chirplet.boundary_law:
        case "zero_extension_v1":
            match chirplet.coordinate_order:
                case (
                    "scale",
                    "time",
                    "signed_frequency",
                    "chirp_rate",
                ):
                    target = analyze_audio_chirplets(clips, chirplet, policy)
    metadata = model_configuration["metadata_rvq"]
    sparsity = model_configuration["metadata_sparsity_rvq"]
    return PreparedTaskBasisAutoencoding(
        source_reference=clips,
        target=target,
        encoder=audio_chirplet_encoder_packet(
            target,
            policy,
            descriptor_width=int(metadata["descriptor_width"]),
            intrinsic_token_count=int(
                sparsity["intrinsic_field"]["stage_count"]
            ),
            realized_token_count=int(
                sparsity["realized_graph"]["stage_count"]
            ),
        ),
        policy=policy,
    )


__all__ = [
    "open_audio_chirplet_source",
    "prepare_audio_chirplet_autoencoding",
    "sample_audio_chirplet_source",
]
