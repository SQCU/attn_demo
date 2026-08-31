"""Source-owned codec-rate evidence and lower-rate audio conditioning."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from .audio_chirplet_analysis import audio_complete_frame_row_chunks
from .audio_chirplet_types import (
    AudioChirpletAnalysisEvidence,
    AudioChirpletConfig,
)
from .audio_opus_donor import (
    AudioOpusDonorPopulation,
    AudioOpusDonorTransportTelemetry,
    PackedDecodedAudioOpusDonor,
    decode_audio_opus_donor_selection,
    open_audio_opus_donor_population,
    sample_audio_opus_source_clips,
    select_audio_opus_donor_tiles,
)
from .audio_media import AudioMediaPopulation, PackedAudioClips
from .header import (
    CompleteTaskBasisDocuments,
    live_scalar_mask,
    select_refinement_nodes_from_coefficient_mask,
)
from .dataset_service import (
    DatasetDiscoveryConfig,
    dataset_discovery_config_from_mapping,
)


class OpusPacketReanalysisRateAuthorityConfig(NamedTuple):
    packet_manifest_blob: str
    packet_blob: str
    donor_discovery: DatasetDiscoveryConfig
    duration_classes_seconds: tuple[int, ...]
    configured_bitrates: tuple[int, ...]
    sampling_seed: int
    decoder_timeout_seconds: float


class AudioChirpletRateAuthorityPopulation(NamedTuple):
    media: AudioMediaPopulation
    donor: AudioOpusDonorPopulation
    authority: OpusPacketReanalysisRateAuthorityConfig


class PackedAudioChirpletDonorEvidence(NamedTuple):
    """Document-level Opus donor measurements from complete analysis."""

    comparator_coefficient_counts: torch.Tensor
    coefficient_distortion: torch.Tensor
    positive_distortion_reduction: torch.Tensor
    encoded_byte_counts: torch.Tensor
    configured_bitrate_bits_per_second: torch.Tensor
    actual_bitrate_bits_per_second: torch.Tensor
    transport: AudioOpusDonorTransportTelemetry


class AudioChirpletSourceEvidence(NamedTuple):
    """Source-owned PCM, codec, and task-metric coordinates.

    Complete coefficient analysis lives in ``CompleteTaskBasisDocuments``;
    realized selection and its receipts live in the shared selected product.
    """

    source_clips: PackedAudioClips
    donor_evidence: PackedAudioChirpletDonorEvidence
    analysis: AudioChirpletAnalysisEvidence


def audio_chirplet_reference_clips(source_reference) -> PackedAudioClips:
    """Project source evidence to the exact PCM relation used by synthesis."""

    match source_reference:
        case AudioChirpletSourceEvidence(source_clips=clips):
            return clips
        case unsupported:
            raise TypeError(f"unsupported audio source reference {unsupported!r}")


def audio_chirplet_rate_authority_from_source_configuration(
    values: Mapping[str, object],
) -> OpusPacketReanalysisRateAuthorityConfig:
    """Select an actual codec donor only through the explicit source case."""

    match values:
        case {
            "case": "audio_chirplet_codec_rate_authority_v1",
            "rate_authority": {
                "case": "opus_packet_reanalysis_v1",
                "packet_manifest_blob": str() as packet_manifest_blob,
                "packet_blob": str() as packet_blob,
                "donor_discovery": Mapping() as donor_discovery,
                "duration_classes_seconds": list() as duration_classes,
                "configured_bitrates_bits_per_second": list() as bitrates,
                "sampling_seed": int() as sampling_seed,
                "decoder_timeout_seconds": (
                    float() | int()
                ) as decoder_timeout_seconds,
                **remaining_rate_authority,
            },
        }:
            match tuple(remaining_rate_authority):
                case ():
                    return OpusPacketReanalysisRateAuthorityConfig(
                        packet_manifest_blob,
                        packet_blob,
                        dataset_discovery_config_from_mapping(donor_discovery),
                        tuple(int(value) for value in duration_classes),
                        tuple(int(value) for value in bitrates),
                        sampling_seed,
                        float(decoder_timeout_seconds),
                    )
                case unsupported:
                    raise TypeError(
                        "unsupported audio codec rate authority operands "
                        f"{unsupported!r}"
                    )
        case unsupported:
            raise TypeError(
                f"unconfigured audio codec rate authority {unsupported!r}"
            )


def open_audio_chirplet_rate_authority(
    media: AudioMediaPopulation,
    donor_dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
) -> AudioChirpletRateAuthorityPopulation:
    """Resolve separately immutable PCM and Opus donor identities."""

    authority = audio_chirplet_rate_authority_from_source_configuration(
        source_configuration
    )
    donor = open_audio_opus_donor_population(
        donor_dataset_configuration,
        media,
        manifest_blob=authority.packet_manifest_blob,
        packet_blob=authority.packet_blob,
        discovery_configuration=authority.donor_discovery,
        decoder_timeout_seconds=authority.decoder_timeout_seconds,
    )
    return AudioChirpletRateAuthorityPopulation(media, donor, authority)


def sample_opus_source_clips(
    population: AudioChirpletRateAuthorityPopulation,
    sample_ids,
    *,
    device: torch.device | str,
) -> PackedAudioClips:
    """Stream original PCM from the exact identity-selected donor interval."""

    authority = population.authority
    selection = select_audio_opus_donor_tiles(
        population.donor,
        sample_ids,
        duration_classes_seconds=authority.duration_classes_seconds,
        configured_bitrates=authority.configured_bitrates,
        sampling_seed=authority.sampling_seed,
    )
    return sample_audio_opus_source_clips(
        population.media,
        population.donor,
        selection,
        device=device,
    )


def sample_opus_packet_donor_observation(
    population: AudioChirpletRateAuthorityPopulation,
    sample_ids,
    *,
    device: torch.device | str,
) -> PackedDecodedAudioOpusDonor:
    """Fetch and decode the exact donor records selected by source identity."""

    authority = population.authority
    selection = select_audio_opus_donor_tiles(
        population.donor,
        sample_ids,
        duration_classes_seconds=authority.duration_classes_seconds,
        configured_bitrates=authority.configured_bitrates,
        sampling_seed=authority.sampling_seed,
    )
    return decode_audio_opus_donor_selection(
        population.donor,
        selection,
        device=device,
    )


def audio_chirplet_donor_evidence(
    complete: CompleteTaskBasisDocuments,
    generator_to_serialized_row_positions: torch.Tensor,
    chirplet: AudioChirpletConfig,
    observation: PackedDecodedAudioOpusDonor,
) -> PackedAudioChirpletDonorEvidence:
    """Stream Opus refit coefficients against C without a second graph."""

    target_rows = complete.rows
    document_count = target_rows.document_offsets.shape[0] - 1
    comparator_row_mask = torch.zeros(
        (target_rows.values.shape[0],),
        dtype=torch.bool,
        device=target_rows.values.device,
    )
    coefficient_distortion = torch.zeros(
        document_count,
        dtype=torch.float32,
        device=target_rows.values.device,
    )
    positive_distortion_reduction = torch.zeros_like(coefficient_distortion)
    generator_begin = 0

    for refit_chunk in audio_complete_frame_row_chunks(
        observation.refit_clips,
        chirplet,
    ):
        generator_end = generator_begin + refit_chunk.values.shape[0]
        target_positions = generator_to_serialized_row_positions[
            generator_begin:generator_end
        ]
        target_values = target_rows.values.index_select(0, target_positions)
        valid_counts = target_rows.valid_counts.index_select(
            0,
            target_positions,
        )
        live = live_scalar_mask(
            target_values,
            valid_counts,
        ).to(torch.float32)
        zero_row_distortion = (
            target_values.to(torch.float32).square() * live
        ).sum(1)
        refit_row_distortion = (
            (target_values - refit_chunk.values)
            .to(torch.float32)
            .square()
            .mul(live)
            .sum(1)
        )
        positive_row_reduction = (
            zero_row_distortion - refit_row_distortion
        ).clamp_min(0.0)
        target_documents = target_rows.document_ids.index_select(
            0,
            target_positions,
        )
        comparator_row_mask.index_copy_(
            0,
            target_positions,
            positive_row_reduction > 0,
        )
        coefficient_distortion.index_add_(
            0,
            target_documents,
            refit_row_distortion,
        )
        positive_distortion_reduction.index_add_(
            0,
            target_documents,
            positive_row_reduction,
        )
        generator_begin = generator_end

    comparator_selection = select_refinement_nodes_from_coefficient_mask(
        complete.intrinsic_graph,
        comparator_row_mask,
    )
    comparator_documents = target_rows.document_ids.index_select(
        0,
        comparator_selection.coefficient_positions,
    )
    return PackedAudioChirpletDonorEvidence(
        comparator_coefficient_counts=torch.bincount(
            comparator_documents,
            minlength=document_count,
        ),
        coefficient_distortion=coefficient_distortion,
        positive_distortion_reduction=positive_distortion_reduction,
        encoded_byte_counts=observation.encoded_byte_counts,
        configured_bitrate_bits_per_second=(
            observation.configured_bitrate_bits_per_second
        ),
        actual_bitrate_bits_per_second=(
            observation.actual_bitrate_bits_per_second
        ),
        transport=observation.transport,
    )


__all__ = [
    "AudioChirpletSourceEvidence",
    "AudioChirpletRateAuthorityPopulation",
    "OpusPacketReanalysisRateAuthorityConfig",
    "PackedAudioChirpletDonorEvidence",
    "audio_chirplet_donor_evidence",
    "audio_chirplet_rate_authority_from_source_configuration",
    "audio_chirplet_reference_clips",
    "open_audio_chirplet_rate_authority",
    "sample_opus_packet_donor_observation",
    "sample_opus_source_clips",
]
