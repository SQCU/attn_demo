"""Source-selected audio chirplet functionals for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from .audio_chirplet_analysis import analyze_audio_chirplet_complete_frame
from .audio_chirplet_rate_authority import (
    AudioChirpletRateAuthorityPopulation,
    PackedAudioChirpletDonorEvidence,
    audio_chirplet_donor_evidence,
    open_audio_chirplet_rate_authority,
    sample_opus_packet_donor_observation,
    sample_opus_source_clips,
)
from .audio_chirplet_types import (
    AudioChirpletAnalysisEvidence,
    WINDOW_FAMILY_ADDRESS_COLUMN,
)
from .audio_media import (
    PackedAudioClips,
    load_audio_media_population,
)
from .header import (
    CoefficientRowPopulationCoordinateLaw,
    CompleteTaskBasisDocuments,
    PackedBasisRows,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
)
from .dataset_service import dataset_client_metrics


AUDIO_CHIRPLET_POPULATION_COORDINATE_LAW: CoefficientRowPopulationCoordinateLaw = (
    "window_family_address_column_0"
)


def audio_chirplet_row_statistical_coordinates(
    window_family_ids: torch.Tensor,
) -> PackedCoefficientRowStatisticalCoordinates:
    """Map explicit window-family ordinals to the configured population row."""

    return PackedCoefficientRowStatisticalCoordinates(
        statistical_class_ids=torch.zeros_like(window_family_ids),
        resolution_band_ids=window_family_ids,
    )


def audio_chirplet_coefficient_row_boundary(
    rows: PackedBasisRows,
) -> PackedCoefficientRowBoundary:
    """Declare audio window-family population bands on the shared row path."""

    window_families = rows.addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN].to(
        torch.int64
    )
    return PackedCoefficientRowBoundary(
        coordinate_law=AUDIO_CHIRPLET_POPULATION_COORDINATE_LAW,
        statistical_coordinates=audio_chirplet_row_statistical_coordinates(
            window_families
        ),
    )


class AnalyzedAudioChirpletSource(NamedTuple):
    source_clips: PackedAudioClips
    complete: CompleteTaskBasisDocuments
    evidence: AudioChirpletAnalysisEvidence
    donor_evidence: PackedAudioChirpletDonorEvidence


def open_audio_chirplet_source(
    *,
    model_configuration: Mapping[str, object],
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
):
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
    complete_analysis = analyze_audio_chirplet_complete_frame(
        clips,
        chirplet,
        descriptor_width=int(metadata["descriptor_width"]),
    )
    complete = complete_analysis.complete
    match (source_configuration, population):
        case (
            {"case": "audio_chirplet_codec_rate_authority_v1"},
            AudioChirpletRateAuthorityPopulation(),
        ):
            observation = sample_opus_packet_donor_observation(
                population,
                sample_ids,
                device=device,
            )
            donor = audio_chirplet_donor_evidence(
                complete,
                complete_analysis.generator_to_serialized_row_positions,
                chirplet,
                observation,
            )
            return AnalyzedAudioChirpletSource(
                source_clips=clips,
                complete=complete,
                evidence=complete_analysis.evidence,
                donor_evidence=donor,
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
        case unsupported:
            raise TypeError(f"unsupported audio source metrics {unsupported!r}")


__all__ = [
    "AUDIO_CHIRPLET_POPULATION_COORDINATE_LAW",
    "AnalyzedAudioChirpletSource",
    "analyze_audio_chirplet_source",
    "audio_chirplet_coefficient_row_boundary",
    "audio_chirplet_row_statistical_coordinates",
    "audio_chirplet_source_metrics",
    "open_audio_chirplet_source",
    "sample_audio_chirplet_source",
]
