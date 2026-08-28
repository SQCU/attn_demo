"""Source-owned codec-rate evidence and lower-rate audio conditioning."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from .audio_chirplet_analysis import audio_complete_frame_row_chunks
from .audio_chirplet_policy import (
    audio_chirplet_policy_row_budgets,
    select_audio_chirplet_conditioning,
)
from .audio_chirplet_types import (
    AudioChirpletConfig,
    PackedAudioChirpletDocuments,
)
from .audio_opus_donor import (
    AudioOpusDonorPopulation,
    AudioOpusDonorTransportTelemetry,
    decode_audio_opus_donor_selection,
    open_audio_opus_donor_population,
    sample_audio_opus_source_clips,
    select_audio_opus_donor_tiles,
)
from .audio_media import AudioMediaPopulation, PackedAudioClips
from .basis_refinement_graph import (
    minimum_refinement_coefficient_row_floor,
    refinement_log_epsilon_rate_coordinates,
    select_refinement_nodes_from_coefficient_mask,
)
from .basis_rows import BasisRejectionPolicy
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


class PackedAudioCodecDonorObservation(NamedTuple):
    """Actual codec evidence before task-basis comparison.

    ``refit_clips`` are decoded from the declared Opus packet byte ranges.
    The unchanged complete chirplet analysis produces the coefficient
    comparison later; this transport relation contains no coefficient guess.
    """

    refit_clips: PackedAudioClips
    encoded_byte_counts: torch.Tensor
    configured_bitrate_bits_per_second: torch.Tensor
    actual_bitrate_bits_per_second: torch.Tensor
    transport: AudioOpusDonorTransportTelemetry


class PackedAudioChirpletDonorEvidence(NamedTuple):
    """Document-level Opus donor measurements retained after selection."""

    comparator_coefficient_counts: torch.Tensor
    coefficient_distortion: torch.Tensor
    positive_distortion_reduction: torch.Tensor
    encoded_byte_counts: torch.Tensor
    configured_bitrate_bits_per_second: torch.Tensor
    actual_bitrate_bits_per_second: torch.Tensor
    transport: AudioOpusDonorTransportTelemetry


class AudioChirpletDonorAnalysis(NamedTuple):
    """Transient row priority plus compact retained donor evidence."""

    coefficient_child_log_priority: torch.Tensor
    evidence: PackedAudioChirpletDonorEvidence


class PackedAudioChirpletRateExample(NamedTuple):
    """Complete C target, donor evidence, and policy-rate C_R."""

    source_clips: PackedAudioClips
    complete_target: PackedAudioChirpletDocuments
    conditioning: PackedAudioChirpletDocuments
    donor_evidence: PackedAudioChirpletDonorEvidence
    policy_row_budgets: torch.Tensor
    achieved_conditioning_rows: torch.Tensor
    mandatory_row_floor: torch.Tensor
    rate_observed: torch.Tensor
    sampled_log_epsilon: torch.Tensor
    achieved_intrinsic_rows: torch.Tensor


def audio_chirplet_reference_clips(source_reference) -> PackedAudioClips:
    """Project source evidence to the exact PCM relation used by synthesis."""

    match source_reference:
        case PackedAudioChirpletRateExample(source_clips=clips):
            return clips
        case PackedAudioClips() as clips:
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
) -> PackedAudioCodecDonorObservation:
    """Fetch and decode the exact donor records selected by source identity."""

    authority = population.authority
    selection = select_audio_opus_donor_tiles(
        population.donor,
        sample_ids,
        duration_classes_seconds=authority.duration_classes_seconds,
        configured_bitrates=authority.configured_bitrates,
        sampling_seed=authority.sampling_seed,
    )
    decoded = decode_audio_opus_donor_selection(
        population.donor,
        selection,
        device=device,
    )
    return PackedAudioCodecDonorObservation(
        refit_clips=decoded.refit_clips,
        encoded_byte_counts=decoded.encoded_byte_counts,
        configured_bitrate_bits_per_second=(
            decoded.configured_bitrate_bits_per_second
        ),
        actual_bitrate_bits_per_second=(
            decoded.actual_bitrate_bits_per_second
        ),
        transport=decoded.transport,
    )


def audio_chirplet_donor_evidence(
    complete: PackedAudioChirpletDocuments,
    generator_to_serialized_row_positions: torch.Tensor,
    chirplet: AudioChirpletConfig,
    observation: PackedAudioCodecDonorObservation,
) -> AudioChirpletDonorAnalysis:
    """Stream Opus refit coefficients against C without a second graph."""

    target_rows = complete.complete_rows
    document_count = target_rows.document_offsets.shape[0] - 1
    coefficient_child_log_priority = torch.full(
        (target_rows.values.shape[0],),
        -torch.inf,
        dtype=torch.float32,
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
        live = (
            torch.arange(
                target_values.shape[1],
                dtype=torch.int64,
                device=target_values.device,
            )[None, :]
            < valid_counts[:, None]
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
        document_energy = complete.complete_coefficient_energy.index_select(
            0,
            target_documents,
        ).clamp_min(torch.finfo(torch.float32).tiny)
        normalized_reduction = positive_row_reduction / document_energy
        coefficient_child_log_priority.index_copy_(
            0,
            target_positions,
            torch.where(
                positive_row_reduction > 0,
                torch.log(
                    normalized_reduction.clamp_min(
                        torch.finfo(torch.float32).tiny
                    )
                ),
                torch.full_like(normalized_reduction, -torch.inf),
            ),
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
        torch.isfinite(coefficient_child_log_priority),
    )
    comparator_documents = target_rows.document_ids.index_select(
        0,
        comparator_selection.coefficient_positions,
    )
    return AudioChirpletDonorAnalysis(
        coefficient_child_log_priority=coefficient_child_log_priority,
        evidence=PackedAudioChirpletDonorEvidence(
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
        ),
    )


def audio_chirplet_rate_example(
    source_clips: PackedAudioClips,
    complete: PackedAudioChirpletDocuments,
    coefficient_child_log_priority: torch.Tensor,
    donor_evidence: PackedAudioChirpletDonorEvidence,
    policy: BasisRejectionPolicy,
) -> PackedAudioChirpletRateExample:
    """Allocate donor-ranked C_R at the policy's attainable row ceiling."""

    budgets = audio_chirplet_policy_row_budgets(
        complete,
        policy,
    )
    conditioning = select_audio_chirplet_conditioning(
        complete,
        coefficient_child_log_priority,
        budgets,
    )
    epsilon_rate = refinement_log_epsilon_rate_coordinates(
        complete.intrinsic_graph,
        budgets,
    )
    return PackedAudioChirpletRateExample(
        source_clips=source_clips,
        complete_target=complete,
        conditioning=conditioning,
        donor_evidence=donor_evidence,
        policy_row_budgets=budgets,
        achieved_conditioning_rows=conditioning.rows.document_offsets.diff(),
        mandatory_row_floor=minimum_refinement_coefficient_row_floor(
            complete.intrinsic_graph
        ),
        rate_observed=epsilon_rate.observed,
        sampled_log_epsilon=epsilon_rate.sampled_log_epsilon,
        achieved_intrinsic_rows=epsilon_rate.achieved_coefficient_rows,
    )


__all__ = [
    "AudioChirpletDonorAnalysis",
    "AudioChirpletRateAuthorityPopulation",
    "OpusPacketReanalysisRateAuthorityConfig",
    "PackedAudioChirpletDonorEvidence",
    "PackedAudioChirpletRateExample",
    "PackedAudioCodecDonorObservation",
    "audio_chirplet_donor_evidence",
    "audio_chirplet_rate_authority_from_source_configuration",
    "audio_chirplet_rate_example",
    "audio_chirplet_reference_clips",
    "open_audio_chirplet_rate_authority",
    "sample_opus_packet_donor_observation",
    "sample_opus_source_clips",
]
