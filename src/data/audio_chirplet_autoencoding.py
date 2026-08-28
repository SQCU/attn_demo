"""Source-selected audio chirplet functionals for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple
import torch

from .audio_chirplet import analyze_audio_chirplets
from .audio_chirplet_rate_authority import (
    AudioChirpletRateAuthorityPopulation,
    PackedAudioChirpletDonorEvidence,
    audio_chirplet_donor_evidence,
    audio_chirplet_rate_example,
    open_audio_chirplet_rate_authority,
    sample_opus_packet_donor_observation,
    sample_opus_source_clips,
)
from .audio_media import (
    PackedAudioClips,
    load_audio_media_population,
)
from .audio_chirplet_types import PackedAudioChirpletDocuments
from .dataset_service import dataset_client_metrics
from .task_basis_types import PreparedTaskBasisAutoencoding
from .model_tensor_packets import (
    PackedBasisRateObservations,
    task_basis_encoder_packet,
)
from .basis_rows import BasisRejectionPolicy


class AnalyzedAudioChirpletSource(NamedTuple):
    source_clips: PackedAudioClips
    complete: PackedAudioChirpletDocuments
    donor_evidence: PackedAudioChirpletDonorEvidence


def open_audio_chirplet_source(
    *,
    model_configuration: Mapping[str, object],
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) :
    """Open the configured content-addressed audio population."""

    match (source_configuration, dataset_configuration):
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


def analyze_audio_chirplet_source(
    population,
    chirplet,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
) -> AnalyzedAudioChirpletSource:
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
            return AnalyzedAudioChirpletSource(
                clips,
                complete,
                audio_chirplet_donor_evidence(complete, refit, observation),
            )
        case values:
            raise TypeError(f"unsupported audio rate preparation {values!r}")


def prepare_analyzed_audio_chirplet_autoencoding(
    analyzed: AnalyzedAudioChirpletSource,
    policy: BasisRejectionPolicy,
) -> PreparedTaskBasisAutoencoding:
    example = audio_chirplet_rate_example(
        analyzed.source_clips,
        analyzed.complete,
        analyzed.donor_evidence,
        policy,
    )
    return PreparedTaskBasisAutoencoding(
        source_reference=example,
        target=example.conditioning,
        encoder=task_basis_encoder_packet(
            example.conditioning,
            PackedBasisRateObservations(
                observed=example.rate_observed,
                sampled_log_epsilon=example.sampled_log_epsilon,
            ),
        ),
        policy=policy,
        policy_row_budgets=example.policy_row_budgets,
    )


def prepare_audio_chirplet_autoencoding(
    population,
    chirplet,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    policy: BasisRejectionPolicy,
) -> PreparedTaskBasisAutoencoding:
    return prepare_analyzed_audio_chirplet_autoencoding(
        analyze_audio_chirplet_source(
            population,
            chirplet,
            model_configuration,
            source_configuration,
            device,
            sample_ids,
        ),
        policy,
    )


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
        case unsupported:
            raise TypeError(f"unsupported audio source metrics {unsupported!r}")


__all__ = [
    "AnalyzedAudioChirpletSource",
    "analyze_audio_chirplet_source",
    "audio_chirplet_source_metrics",
    "open_audio_chirplet_source",
    "prepare_analyzed_audio_chirplet_autoencoding",
    "prepare_audio_chirplet_autoencoding",
    "sample_audio_chirplet_source",
]
