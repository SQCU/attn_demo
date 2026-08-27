"""Source-selected audio chirplet functionals for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import torch

from .audio_chirplet import analyze_audio_chirplets
from .audio_chirplet_policy import reject_audio_chirplet_coefficients
from .audio_chirplet_rate_authority import (
    AudioChirpletRateAuthorityPopulation,
    audio_chirplet_donor_evidence,
    audio_chirplet_rate_example,
    open_audio_chirplet_rate_authority,
    sample_opus_packet_donor_observation,
    sample_opus_source_clips,
)
from .audio_media import (
    PackedAudioClips,
    compile_uniform_audio_clip_schedule,
    load_audio_media_population,
    pack_audio_clips,
)
from .dataset_service import dataset_client_metrics
from .task_basis_types import PreparedTaskBasisAutoencoding
from .model_tensor_packets import (
    PackedBasisRateObservations,
    empty_basis_rate_observations,
    task_basis_encoder_packet,
)
from .basis_rows import BasisRejectionPolicy


def open_audio_chirplet_source(
    *,
    model_configuration: Mapping[str, object],
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) :
    """Open the configured content-addressed audio population."""

    match (source_configuration, dataset_configuration):
        case ({"case": "audio_chirplet_media_v1"}, _):
            return load_audio_media_population(
                dataset_configuration,
                source_configuration,
            )
        case (
            {"case": "audio_chirplet_codec_rate_authority_v1"},
            {
                "case": "audio_chirplet_rate_authority_datasets_v1",
                "media": Mapping() as media_dataset,
                "donor": Mapping() as donor_dataset,
            },
        ):
            return open_audio_chirplet_rate_authority(
                load_audio_media_population(
                    media_dataset,
                    source_configuration,
                ),
                donor_dataset,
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
    match (source_configuration, population):
        case (
            {
                "case": "audio_chirplet_media_v1",
                "durations_seconds": list() as durations_seconds,
                "sampling_seed": int() as sampling_seed,
            },
            media,
        ):
            identities = torch.tensor(tuple(sample_ids), dtype=torch.int64)
            schedule = compile_uniform_audio_clip_schedule(
                identities,
                media,
                durations_seconds=tuple(
                    int(value) for value in durations_seconds
                ),
                sampling_seed=sampling_seed,
            )
            return pack_audio_clips(media, schedule, device=device)
        case (
            {"case": "audio_chirplet_codec_rate_authority_v1"},
            AudioChirpletRateAuthorityPopulation() as authority,
        ):
            return sample_opus_source_clips(
                authority,
                sample_ids,
                device=device,
            )
        case values:
            raise TypeError(f"unsupported audio source configuration {values!r}")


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
    match (source_configuration, population):
        case ({"case": "audio_chirplet_media_v1"}, _):
            conditioning = reject_audio_chirplet_coefficients(complete, policy)
            return PreparedTaskBasisAutoencoding(
                source_reference=clips,
                target=complete,
                encoder=task_basis_encoder_packet(
                    conditioning,
                    empty_basis_rate_observations(
                        conditioning.intrinsic_graph.critical_log_epsilon
                    ),
                ),
                policy=policy,
            )
        case (
            {"case": "audio_chirplet_codec_rate_authority_v1"},
            AudioChirpletRateAuthorityPopulation(authority=authority),
        ):
            observation = sample_opus_packet_donor_observation(
                population,
                sample_ids,
                device=device,
            )
            refit = analyze_audio_chirplets(
                observation.refit_clips,
                chirplet,
                descriptor_width=int(metadata["descriptor_width"]),
            )
            example = audio_chirplet_rate_example(
                clips,
                complete,
                audio_chirplet_donor_evidence(complete, refit, observation),
                authority.conditioning_budget,
            )
            return PreparedTaskBasisAutoencoding(
                source_reference=example,
                target=example.complete_target,
                encoder=task_basis_encoder_packet(
                    example.conditioning,
                    PackedBasisRateObservations(
                        document_ids=(
                            example.rate_observation_document_ids
                        ),
                        sampled_log_epsilon=example.sampled_log_epsilon,
                    ),
                ),
                policy=policy,
            )
        case values:
            raise TypeError(f"unsupported audio rate preparation {values!r}")


def audio_chirplet_source_metrics(source) -> Mapping[str, float | int]:
    """Report this source's dataset transport counters."""

    match source:
        case AudioChirpletRateAuthorityPopulation(media=media, donor=donor):
            return {
                "reachable_replica_count": len(media.dataset.replicas),
                "desired_replica_count": media.dataset.desired_replica_count,
                **dataset_client_metrics(media.dataset),
                "donor_reachable_replica_count": len(donor.dataset.replicas),
                "donor_desired_replica_count": (
                    donor.dataset.desired_replica_count
                ),
                **{
                    f"donor_{name}": value
                    for name, value in dataset_client_metrics(
                        donor.dataset
                    ).items()
                },
            }
        case media:
            dataset = media.dataset
    return {
        "reachable_replica_count": len(dataset.replicas),
        "desired_replica_count": dataset.desired_replica_count,
        **dataset_client_metrics(dataset),
    }


__all__ = [
    "audio_chirplet_source_metrics",
    "open_audio_chirplet_source",
    "prepare_audio_chirplet_autoencoding",
    "sample_audio_chirplet_source",
]
