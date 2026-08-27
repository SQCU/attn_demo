"""Source-owned codec-rate evidence and lower-rate audio conditioning."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import NamedTuple

import torch

from .audio_chirplet_policy import select_audio_chirplet_conditioning
from .audio_chirplet_types import PackedAudioChirpletDocuments
from .audio_opus_donor import (
    AudioOpusDonorPopulation,
    AudioOpusDonorTransportTelemetry,
    decode_audio_opus_donor_selection,
    open_audio_opus_donor_population,
    sample_audio_opus_source_clips,
    select_audio_opus_donor_tiles,
)
from .audio_media import AudioMediaPopulation, PackedAudioClips
from .basis_document_covers import (
    PackedBasisDocumentCovers,
    coefficient_node_basis_document_covers,
)
from .basis_refinement_graph import (
    minimum_refinement_coefficient_row_floor,
    refinement_log_epsilon_rate_coordinates,
    select_refinement_nodes_from_coefficient_mask,
)
from .basis_rows import (
    PackedBasisRows,
    align_basis_rows_to_target,
)
from .dataset_service import (
    DatasetDiscoveryConfig,
    dataset_discovery_config_from_mapping,
)
from .source_sampling import exclusive_prefix_offsets, mix_uint64, unsigned_remainder


class LogUniformCoefficientRowBudgetConfig(NamedTuple):
    minimum_rows: int
    maximum_rows: int
    sampling_seed: int


class OpusPacketReanalysisRateAuthorityConfig(NamedTuple):
    packet_manifest_blob: str
    packet_blob: str
    donor_discovery: DatasetDiscoveryConfig
    duration_classes_seconds: tuple[int, ...]
    configured_bitrates: tuple[int, ...]
    sampling_seed: int
    decoder_timeout_seconds: float
    conditioning_budget: LogUniformCoefficientRowBudgetConfig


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
    refit_rows: PackedBasisRows
    comparator_coefficient_positions: torch.Tensor
    comparator_document_offsets: torch.Tensor
    zero_reconstruction_coefficient_distortion: torch.Tensor
    coefficient_distortion: torch.Tensor
    positive_distortion_reduction: torch.Tensor
    coefficient_child_log_priority: torch.Tensor
    encoded_byte_counts: torch.Tensor
    configured_bitrate_bits_per_second: torch.Tensor
    actual_bitrate_bits_per_second: torch.Tensor
    transport: AudioOpusDonorTransportTelemetry


class PackedAudioChirpletRateExample(NamedTuple):
    """Complete C target, donor evidence, and independently swept C_R."""

    source_clips: PackedAudioClips
    complete_target: PackedAudioChirpletDocuments
    conditioning: PackedAudioChirpletDocuments
    donor_evidence: PackedAudioChirpletDonorEvidence
    complete_covers: PackedBasisDocumentCovers
    sampled_row_budgets: torch.Tensor
    achieved_conditioning_rows: torch.Tensor
    mandatory_row_floor: torch.Tensor
    rate_observation_document_ids: torch.Tensor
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


def _row_budget_from_mapping(
    values: Mapping[str, object],
) -> LogUniformCoefficientRowBudgetConfig:
    match values:
        case {
            "case": "log_uniform_coefficient_rows_v1",
            "minimum_rows": int() as minimum_rows,
            "maximum_rows": int() as maximum_rows,
            "sampling_seed": int() as sampling_seed,
        }:
            return LogUniformCoefficientRowBudgetConfig(
                minimum_rows,
                maximum_rows,
                sampling_seed,
            )
        case unsupported:
            raise TypeError(
                f"unsupported audio coefficient-rate sweep {unsupported!r}"
            )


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
                "conditioning_budget": Mapping() as conditioning_budget,
            },
        }:
            return OpusPacketReanalysisRateAuthorityConfig(
                packet_manifest_blob,
                packet_blob,
                dataset_discovery_config_from_mapping(donor_discovery),
                tuple(int(value) for value in duration_classes),
                tuple(int(value) for value in bitrates),
                sampling_seed,
                float(decoder_timeout_seconds),
                _row_budget_from_mapping(conditioning_budget),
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


def sample_log_uniform_coefficient_row_budgets(
    sample_ids: torch.Tensor,
    config: LogUniformCoefficientRowBudgetConfig,
) -> torch.Tensor:
    """Map source identities to rate coordinates without a context operand."""

    resolution = 1 << 24
    mixed = mix_uint64(sample_ids.to(torch.int64) ^ config.sampling_seed)
    unit = (
        unsigned_remainder(mixed, torch.full_like(mixed, resolution)).to(
            torch.float64
        )
        + 0.5
    ) / resolution
    log_minimum = math.log(config.minimum_rows)
    log_maximum = math.log(config.maximum_rows)
    return torch.exp(
        unit * (log_maximum - log_minimum) + log_minimum
    ).round().to(torch.int64)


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
    refit: PackedAudioChirpletDocuments,
    observation: PackedAudioCodecDonorObservation,
) -> PackedAudioChirpletDonorEvidence:
    """Retain Opus refit/distortion evidence without changing complete C."""

    target_rows = complete.complete_rows
    refit_rows = align_basis_rows_to_target(
        refit.complete_rows,
        target_rows,
    )
    live = (
        torch.arange(
            target_rows.values.shape[1],
            dtype=torch.int64,
            device=target_rows.values.device,
        )[None, :]
        < target_rows.valid_counts[:, None]
    )
    live_values = live.to(torch.float32)
    zero_distortion = (
        target_rows.values.to(torch.float32).square() * live_values
    ).sum(1)
    coefficient_distortion = (
        (target_rows.values - refit_rows.values)
        .to(torch.float32)
        .square()
        .mul(live_values)
        .sum(1)
    )
    positive_reduction = (zero_distortion - coefficient_distortion).clamp_min(
        0.0
    )
    document_energy = complete.complete_coefficient_energy.index_select(
        0,
        target_rows.document_ids,
    ).clamp_min(torch.finfo(torch.float32).tiny)
    normalized_reduction = positive_reduction / document_energy
    coefficient_child_log_priority = torch.where(
        positive_reduction > 0,
        torch.log(
            normalized_reduction.clamp_min(torch.finfo(torch.float32).tiny)
        ),
        torch.full_like(normalized_reduction, -torch.inf),
    )
    comparator_selection = select_refinement_nodes_from_coefficient_mask(
        complete.intrinsic_graph,
        positive_reduction > 0,
    )
    comparator_positions = comparator_selection.coefficient_positions
    comparator_documents = target_rows.document_ids.index_select(
        0,
        comparator_positions,
    )
    return PackedAudioChirpletDonorEvidence(
        refit_rows=refit_rows,
        comparator_coefficient_positions=comparator_positions,
        comparator_document_offsets=exclusive_prefix_offsets(
            torch.bincount(
                comparator_documents,
                minlength=target_rows.document_offsets.shape[0] - 1,
            )
        ),
        zero_reconstruction_coefficient_distortion=zero_distortion,
        coefficient_distortion=coefficient_distortion,
        positive_distortion_reduction=positive_reduction,
        coefficient_child_log_priority=coefficient_child_log_priority,
        encoded_byte_counts=observation.encoded_byte_counts,
        configured_bitrate_bits_per_second=(
            observation.configured_bitrate_bits_per_second
        ),
        actual_bitrate_bits_per_second=(
            observation.actual_bitrate_bits_per_second
        ),
        transport=observation.transport,
    )


def audio_chirplet_rate_example(
    source_clips: PackedAudioClips,
    complete: PackedAudioChirpletDocuments,
    donor_evidence: PackedAudioChirpletDonorEvidence,
    budget_config: LogUniformCoefficientRowBudgetConfig,
) -> PackedAudioChirpletRateExample:
    """Construct C_R -> complete C and retain the donor only as evidence."""

    budgets = sample_log_uniform_coefficient_row_budgets(
        complete.sample_ids,
        budget_config,
    )
    conditioning = select_audio_chirplet_conditioning(
        complete,
        donor_evidence.coefficient_child_log_priority,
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
        complete_covers=coefficient_node_basis_document_covers(
            complete.complete_rows,
            complete.intrinsic_graph,
            complete.geometry,
        ),
        sampled_row_budgets=budgets,
        achieved_conditioning_rows=conditioning.rows.document_offsets.diff(),
        mandatory_row_floor=minimum_refinement_coefficient_row_floor(
            complete.intrinsic_graph
        ),
        rate_observation_document_ids=epsilon_rate.document_ids,
        sampled_log_epsilon=epsilon_rate.sampled_log_epsilon,
        achieved_intrinsic_rows=epsilon_rate.achieved_coefficient_rows,
    )


__all__ = [
    "AudioChirpletRateAuthorityPopulation",
    "LogUniformCoefficientRowBudgetConfig",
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
    "sample_log_uniform_coefficient_row_budgets",
]
