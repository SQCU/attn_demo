"""Source-selected audio chirplet functionals for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from .basis_geometry import basis_geometry_with_body_row_counts
from .audio_chirplet_analysis import analyze_audio_chirplet_complete_frame
from .audio_chirplet_rate_authority import (
    AudioChirpletRateAuthorityPopulation,
    PackedAudioChirpletDonorEvidence,
    audio_chirplet_donor_evidence,
    audio_chirplet_rate_example,
    open_audio_chirplet_rate_authority,
    sample_opus_packet_donor_observation,
    sample_opus_source_clips,
)
from .audio_chirplet_types import (
    WINDOW_FAMILY_ADDRESS_COLUMN,
    PackedAudioChirpletDocuments,
)
from .audio_media import (
    PackedAudioClips,
    load_audio_media_population,
)
from .basis_rows import PackedBasisRows
from .coefficient_population_preconditioning import (
    CoefficientPopulationPreconditioning,
    CoefficientRowPopulationCoordinateLaw,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
    bind_configured_coefficient_preconditioning,
)
from .dataset_service import dataset_client_metrics
from .model_tensor_packets import (
    PackedBasisRateObservations,
    task_basis_encoder_packet,
)
from .header import (
    RealizedBasisRejection,
    document_coefficient_row_budgets,
    realize_uniform_coefficient_row_budget,
)
from .task_basis_types import (
    PreparedTaskBasisAutoencoding,
    UniformCoefficientRowPDFPreparation,
)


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
    complete: PackedAudioChirpletDocuments
    donor_evidence: PackedAudioChirpletDonorEvidence


def _audio_documents_from_realized_selection(
    complete: PackedAudioChirpletDocuments,
    realized: RealizedBasisRejection,
) -> PackedAudioChirpletDocuments:
    """Retain audio synthesis operands beside shared selected rows and graph."""

    return PackedAudioChirpletDocuments(
        rows=realized.rows,
        complete_rows=complete.complete_rows,
        geometry=basis_geometry_with_body_row_counts(
            complete.geometry,
            realized.document_row_counts,
        ),
        intrinsic_graph=complete.intrinsic_graph,
        realized_graph=realized.graph,
        address_column_counts=complete.address_column_counts,
        sample_counts=complete.sample_counts,
        channel_counts=complete.channel_counts,
        channel_capacity=complete.channel_capacity,
        sample_rate=complete.sample_rate,
        window_lengths=complete.window_lengths,
        hop_lengths=complete.hop_lengths,
        window_start_samples=complete.window_start_samples,
        chirp_rates_hz_per_second=complete.chirp_rates_hz_per_second,
        window_law=complete.window_law,
        boundary_law=complete.boundary_law,
        root_epoch_samples=complete.root_epoch_samples,
        common_time_quantum_samples=complete.common_time_quantum_samples,
        complete_coefficient_counts=complete.complete_coefficient_counts,
        complete_coefficient_energy=complete.complete_coefficient_energy,
        retained_coefficient_energy=realized.retained_coefficient_energy,
        support_rms=complete.support_rms,
        sample_ids=complete.sample_ids,
        duration_indices=complete.duration_indices,
        media_indices=complete.media_indices,
        media_start_samples=complete.media_start_samples,
        artifact_ids=complete.artifact_ids,
    )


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
    complete = complete_analysis.documents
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
                clips,
                complete,
                donor,
            )
        case values:
            raise TypeError(f"unsupported audio rate preparation {values!r}")


def prepare_analyzed_audio_chirplet_autoencoding(
    analyzed: AnalyzedAudioChirpletSource,
    selection_preparation: UniformCoefficientRowPDFPreparation,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    complete = analyzed.complete
    budgets = document_coefficient_row_budgets(
        complete.sample_ids,
        selection_preparation.coefficient_row_budget,
        replay_seed=selection_preparation.replay_seed,
        device=complete.complete_rows.values.device,
    )
    realized = realize_uniform_coefficient_row_budget(
        complete.complete_rows,
        complete.intrinsic_graph,
        complete.complete_coefficient_energy,
        budgets,
        complete.sample_ids,
        replay_seed=selection_preparation.replay_seed,
    )
    conditioning = _audio_documents_from_realized_selection(
        complete,
        realized,
    )
    example = audio_chirplet_rate_example(
        analyzed.source_clips,
        complete,
        conditioning,
        analyzed.donor_evidence,
        budgets,
    )
    boundary = audio_chirplet_coefficient_row_boundary(
        example.conditioning.complete_rows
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
            bind_configured_coefficient_preconditioning(
                coefficient_preconditioning,
                boundary,
                example.conditioning.complete_rows.values,
            ),
        ),
        selection_preparation=selection_preparation,
    )


def prepare_audio_chirplet_autoencoding(
    population,
    chirplet,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    selection_preparation: UniformCoefficientRowPDFPreparation,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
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
        selection_preparation,
        coefficient_preconditioning,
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
    "AUDIO_CHIRPLET_POPULATION_COORDINATE_LAW",
    "AnalyzedAudioChirpletSource",
    "analyze_audio_chirplet_source",
    "audio_chirplet_coefficient_row_boundary",
    "audio_chirplet_row_statistical_coordinates",
    "audio_chirplet_source_metrics",
    "open_audio_chirplet_source",
    "prepare_analyzed_audio_chirplet_autoencoding",
    "prepare_audio_chirplet_autoencoding",
    "sample_audio_chirplet_source",
]
