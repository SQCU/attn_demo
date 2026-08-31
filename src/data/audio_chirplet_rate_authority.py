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
    """Complete-row Opus telescope PDF and compact rate/document receipts."""

    complete_coefficient_pdf: torch.Tensor
    comparator_coefficient_counts: torch.Tensor
    coefficient_distortion: torch.Tensor
    positive_distortion_reduction: torch.Tensor
    encoded_byte_counts: torch.Tensor
    configured_bitrate_bits_per_second: torch.Tensor
    actual_bitrate_bits_per_second: torch.Tensor
    transport: AudioOpusDonorTransportTelemetry


class OpusRateTelescopeRowReceipt(NamedTuple):
    """Exact rowwise columns of one bounded Opus rate telescope.

    The first axis of every rate-bearing tensor is the configured-rate axis;
    the second is the complete coefficient-row axis of this bounded cover.
    ``distortion_envelope`` includes the zero-coefficient baseline at row zero,
    so its first difference is exactly ``positive_distortion_reduction`` and
    its terminal difference from ``zero_row_distortion`` is the telescoped
    gain. ``row_bitrate_increments`` exposes the positive resource intervals
    used to bound and weight that gain. The returned weights are raw: document
    normalization and the zero-gain uniform law remain outside this operation.
    """

    zero_row_distortion: torch.Tensor
    row_coefficient_distortion: torch.Tensor
    distortion_envelope: torch.Tensor
    positive_distortion_reduction: torch.Tensor
    row_bitrate_increments: torch.Tensor
    raw_complete_coefficient_row_weights: torch.Tensor


class AudioChirpletSourceEvidence(NamedTuple):
    """Source-owned PCM, codec, and task-metric coordinates.

    Complete coefficient analysis lives in ``CompleteTaskBasisDocuments``;
    realized selection and its receipts live in the shared selected product.
    """

    source_clips: PackedAudioClips
    donor_evidence: PackedAudioChirpletDonorEvidence
    analysis: AudioChirpletAnalysisEvidence


def opus_rate_telescope_rows(
    target_values: torch.Tensor,
    target_valid_counts: torch.Tensor,
    refit_values_by_rate: torch.Tensor,
    configured_bitrates_bits_per_second: torch.Tensor,
    row_document_ids: torch.Tensor,
) -> OpusRateTelescopeRowReceipt:
    """Apply the Opus rate telescope to one complete-row-aligned cover.

    ``refit_values_by_rate`` is the literal ``K x N x H`` coefficient tensor,
    ``target_values`` is ``N x H``, configured bitrates are ``K x D``, and
    ``row_document_ids`` selects the resource column for each of the ``N``
    rows. This operation is only tensor algebra: masked quadratic distortion,
    cumulative minimum, first difference, positive rate increments, and one
    reduction over the rate axis. It performs no sampling, graph closure,
    budget realization, source read, or document fallback.
    """

    live = live_scalar_mask(
        target_values,
        target_valid_counts,
    ).to(torch.float32)
    zero_row_distortion = (
        target_values.to(torch.float32).square() * live
    ).sum(1)
    row_coefficient_distortion = (
        (target_values[None] - refit_values_by_rate)
        .to(torch.float32)
        .square()
        .mul(live[None])
        .sum(2)
    )
    distortion_envelope = torch.cummin(
        torch.cat(
            (zero_row_distortion[None], row_coefficient_distortion),
            dim=0,
        ),
        dim=0,
    ).values
    positive_distortion_reduction = (
        distortion_envelope[:-1] - distortion_envelope[1:]
    ).clamp_min(0.0)
    configured_bitrates = configured_bitrates_bits_per_second.to(
        dtype=torch.float32,
        device=target_values.device,
    )
    bitrate_increments = torch.diff(
        torch.cat(
            (
                configured_bitrates.new_zeros(
                    (1, configured_bitrates.shape[1])
                ),
                configured_bitrates,
            ),
            dim=0,
        ),
        dim=0,
    )
    row_bitrate_increments = bitrate_increments.index_select(
        1,
        row_document_ids,
    )
    return OpusRateTelescopeRowReceipt(
        zero_row_distortion=zero_row_distortion,
        row_coefficient_distortion=row_coefficient_distortion,
        distortion_envelope=distortion_envelope,
        positive_distortion_reduction=positive_distortion_reduction,
        row_bitrate_increments=row_bitrate_increments,
        raw_complete_coefficient_row_weights=(
            positive_distortion_reduction / row_bitrate_increments
        ).sum(0),
    )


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
    """Reduce the complete Opus rate telescope to one row-aligned PDF.

    The decoded ladder is rate-major: document ``k * D + d`` reanalyzes the
    same source interval as complete document ``d`` at configured rate ``k``.
    Each bounded chirplet-family chunk is compared for every rate at once.
    The cumulative-minimum distortion envelope absorbs codec non-monotonicity;
    its nonnegative incremental improvements are divided by the configured
    bitrate increments and summed over rates.  This produces exactly one
    exogenous weight per complete coefficient row.  No ancestor closure or
    donor-local selection occurs here; the shared PDF/budget reduction owns
    that operation.
    """

    target_rows = complete.rows
    document_count = target_rows.document_offsets.shape[0] - 1
    bitrate_count = observation.configured_bitrate_bits_per_second.shape[0]
    complete_coefficient_pdf = torch.zeros(
        (target_rows.values.shape[0],),
        dtype=torch.float32,
        device=target_rows.values.device,
    )
    coefficient_distortion = torch.zeros(
        (bitrate_count, document_count),
        dtype=torch.float32,
        device=target_rows.values.device,
    )
    positive_distortion_reduction = torch.zeros_like(coefficient_distortion)
    configured_bitrates = observation.configured_bitrate_bits_per_second.to(
        dtype=torch.float32,
        device=target_rows.values.device,
    )
    generator_begin = 0

    for refit_chunk in audio_complete_frame_row_chunks(
        observation.refit_clips,
        chirplet,
    ):
        rows_per_rate = refit_chunk.values.shape[0] // bitrate_count
        generator_end = generator_begin + rows_per_rate
        complete_target_positions = generator_to_serialized_row_positions[
            generator_begin:generator_end
        ]
        target_values = target_rows.values.index_select(
            0,
            complete_target_positions,
        )
        valid_counts = target_rows.valid_counts.index_select(
            0,
            complete_target_positions,
        )
        target_documents = target_rows.document_ids.index_select(
            0,
            complete_target_positions,
        )
        telescope = opus_rate_telescope_rows(
            target_values,
            valid_counts,
            refit_chunk.values.reshape(
                bitrate_count,
                rows_per_rate,
                refit_chunk.values.shape[1],
            ),
            configured_bitrates,
            target_documents,
        )
        complete_coefficient_pdf.index_copy_(
            0,
            complete_target_positions,
            telescope.raw_complete_coefficient_row_weights,
        )
        coefficient_distortion.index_add_(
            1,
            target_documents,
            telescope.row_coefficient_distortion,
        )
        positive_distortion_reduction.index_add_(
            1,
            target_documents,
            telescope.positive_distortion_reduction,
        )
        generator_begin = generator_end

    positive_telescope_rows = complete_coefficient_pdf > 0
    document_pdf_mass = complete_coefficient_pdf.new_zeros(document_count)
    document_pdf_mass.index_add_(
        0,
        target_rows.document_ids,
        complete_coefficient_pdf,
    )
    complete_coefficient_pdf = torch.where(
        document_pdf_mass.index_select(0, target_rows.document_ids) > 0,
        complete_coefficient_pdf,
        torch.ones_like(complete_coefficient_pdf),
    )
    return PackedAudioChirpletDonorEvidence(
        complete_coefficient_pdf=complete_coefficient_pdf,
        comparator_coefficient_counts=torch.bincount(
            target_rows.document_ids[positive_telescope_rows],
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
    "OpusRateTelescopeRowReceipt",
    "OpusPacketReanalysisRateAuthorityConfig",
    "PackedAudioChirpletDonorEvidence",
    "audio_chirplet_donor_evidence",
    "audio_chirplet_rate_authority_from_source_configuration",
    "audio_chirplet_reference_clips",
    "open_audio_chirplet_rate_authority",
    "opus_rate_telescope_rows",
    "sample_opus_packet_donor_observation",
    "sample_opus_source_clips",
]
