"""Source-owned codec-rate evidence and lower-rate audio conditioning."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from .audio_chirplet_analysis import (
    compile_audio_complete_frame_analysis_plan,
    materialize_audio_complete_frame_values,
)
from .audio_chirplet_types import AudioChirpletConfig
from .audio_opus_donor import (
    AudioOpusDonorPopulation,
    AudioOpusDonorTransportTelemetry,
    PackedAudioOpusDonorSelection,
    PackedDecodedAudioOpusDonor,
    audio_opus_source_schedule,
    decode_audio_opus_donor_selection,
    open_audio_opus_donor_population,
    select_audio_opus_donor_tiles,
)
from .audio_media import (
    AudioClipSchedule,
    AudioMediaPopulation,
    PackedAudioClips,
    immutable_audio_source_intervals,
    pack_audio_clips,
)
from .header import (
    CompleteTaskBasisDocuments,
    ImmutableCoefficientDocumentAuthority,
    ImmutableSourceIntervalIdentity,
    RateDistortionPriorRows,
    complete_task_basis_rows,
    complete_coefficient_rate_distortion_prior,
    packed_owner_ids,
    packed_owner_local_positions,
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


class AudioChirpletRateAuthoritySelection(NamedTuple):
    """One identity-selected donor ladder reused by PCM and Opus reads."""

    population: AudioChirpletRateAuthorityPopulation
    donor_selection: PackedAudioOpusDonorSelection
    source_schedule: AudioClipSchedule


class PackedAudioChirpletDonorMetricReceipt(NamedTuple):
    """Compact rate/document reductions retained after policy realization."""

    comparator_coefficient_counts: torch.Tensor
    coefficient_distortion: torch.Tensor
    positive_distortion_reduction: torch.Tensor
    encoded_byte_counts: torch.Tensor
    configured_bitrate_bits_per_second: torch.Tensor
    actual_bitrate_bits_per_second: torch.Tensor
    transport: AudioOpusDonorTransportTelemetry


class AudioChirpletDonorPrior(NamedTuple):
    """Transient complete-row policy input plus its compact metric receipt."""

    complete_coefficient_pdf: torch.Tensor
    metrics: PackedAudioChirpletDonorMetricReceipt


class AudioChirpletSourceEvidence(NamedTuple):
    """Intact source PCM/identity relation plus compact codec receipts.

    Complete coefficient analysis lives in ``CompleteTaskBasisDocuments``;
    analysis and synthesis operands live in its self-describing geometry;
    realized selection and its receipts live in the shared selected product.
    """

    source_clips: PackedAudioClips
    coefficient_documents: ImmutableCoefficientDocumentAuthority
    donor_receipt: PackedAudioChirpletDonorMetricReceipt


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


def select_audio_chirplet_rate_authority(
    population: AudioChirpletRateAuthorityPopulation,
    sample_ids,
) -> AudioChirpletRateAuthoritySelection:
    """Realize one donor-tile relation for both source and rate observations."""

    authority = population.authority
    donor_selection = select_audio_opus_donor_tiles(
        population.donor,
        sample_ids,
        duration_classes_seconds=authority.duration_classes_seconds,
        configured_bitrates=authority.configured_bitrates,
        sampling_seed=authority.sampling_seed,
    )
    return AudioChirpletRateAuthoritySelection(
        population=population,
        donor_selection=donor_selection,
        source_schedule=audio_opus_source_schedule(
            population.donor,
            donor_selection,
        ),
    )


def sample_opus_source_clips(
    selected: AudioChirpletRateAuthoritySelection,
    *,
    device: torch.device | str,
) -> PackedAudioClips:
    """Stream original PCM from one already-selected donor interval."""

    match selected:
        case AudioChirpletRateAuthoritySelection(
            population=population,
            source_schedule=source_schedule,
        ):
            return pack_audio_clips(
                population.media,
                source_schedule,
                device=device,
            )
        case unsupported:
            raise TypeError(f"unsupported audio rate selection {unsupported!r}")


def immutable_opus_source_intervals(
    selected: AudioChirpletRateAuthoritySelection,
) -> tuple[ImmutableSourceIntervalIdentity, ...]:
    """Bind selected original PCM ranges before their values are fetched."""

    match selected:
        case AudioChirpletRateAuthoritySelection(
            population=population,
            source_schedule=source_schedule,
        ):
            return immutable_audio_source_intervals(
                population.media,
                source_schedule,
            )
        case unsupported:
            raise TypeError(f"unsupported audio rate selection {unsupported!r}")


def sample_opus_packet_donor_observation(
    selected: AudioChirpletRateAuthoritySelection,
    *,
    device: torch.device | str,
) -> PackedDecodedAudioOpusDonor:
    """Fetch and decode the Opus ladder from the same donor selection."""

    match selected:
        case AudioChirpletRateAuthoritySelection(
            population=population,
            donor_selection=donor_selection,
        ):
            return decode_audio_opus_donor_selection(
                population.donor,
                donor_selection,
                device=device,
            )
        case unsupported:
            raise TypeError(f"unsupported audio rate selection {unsupported!r}")


def audio_chirplet_donor_prior(
    complete: CompleteTaskBasisDocuments,
    generator_to_serialized_row_positions: torch.Tensor,
    chirplet: AudioChirpletConfig,
    observation: PackedDecodedAudioOpusDonor,
) -> AudioChirpletDonorPrior:
    """Reduce the complete Opus rate telescope to one row-aligned PDF.

    The decoded ladder is rate-major: document ``k * D + d`` reanalyzes the
    same source interval as complete document ``d`` at configured rate ``k``.
    The value-free refit plan maps every packed reconstructed row directly to
    its target complete-row identity and bitrate coordinate. The
    cumulative-minimum distortion envelope absorbs codec non-monotonicity; its
    nonnegative incremental improvements are divided by configured bitrate
    increments and summed over rates. This produces exactly one exogenous
    weight per complete coefficient row. No ancestor closure or donor-local
    selection occurs here; the shared PDF/budget reduction owns that operation.
    """

    target_rows = complete_task_basis_rows(complete)
    document_count = target_rows.layout.document_offsets.shape[0] - 1
    bitrate_count = observation.configured_bitrate_bits_per_second.shape[0]
    refit_plan = compile_audio_complete_frame_analysis_plan(
        observation.refit_clips.samples.geometry,
        observation.refit_clips.sample_ids,
        chirplet,
    )
    refit_document_values = materialize_audio_complete_frame_values(
        observation.refit_clips.samples.values,
        observation.refit_clips.sample_rate,
        chirplet,
        refit_plan,
    )
    refit_values = torch.cat(refit_document_values)
    refit_documents = packed_owner_ids(
        refit_plan.coefficients.document_offsets
    )
    refit_local_rows = packed_owner_local_positions(
        refit_plan.coefficients.document_offsets
    )
    target_documents = observation.document_indices.index_select(
        0,
        refit_documents,
    )
    target_generator_positions = (
        target_rows.layout.document_offsets.index_select(
            0,
            target_documents,
        )
        + refit_local_rows
    )
    target_positions = generator_to_serialized_row_positions.index_select(
        0,
        target_generator_positions,
    )
    rate_positions = observation.configured_bitrate_indices.index_select(
        0,
        refit_documents,
    )
    match complete_coefficient_rate_distortion_prior(
        target_rows.values,
        target_rows.layout.valid_counts,
        refit_values,
        target_positions,
        rate_positions,
        observation.configured_bitrate_bits_per_second,
        target_rows.layout.document_ids,
    ):
        case RateDistortionPriorRows(
            operating_point_row_distortion,
            positive_row_distortion_reduction_rows,
            complete_coefficient_pdf,
        ):
            coefficient_distortion = torch.zeros(
                (bitrate_count, document_count),
                dtype=torch.float32,
                device=target_rows.values.device,
            ).index_add(
                1,
                target_rows.layout.document_ids,
                operating_point_row_distortion,
            )
            positive_distortion_reduction = torch.zeros_like(
                coefficient_distortion
            ).index_add(
                1,
                target_rows.layout.document_ids,
                positive_row_distortion_reduction_rows,
            )

    positive_telescope_rows = complete_coefficient_pdf > 0
    document_pdf_mass = complete_coefficient_pdf.new_zeros(document_count)
    document_pdf_mass.index_add_(
        0,
        target_rows.layout.document_ids,
        complete_coefficient_pdf,
    )
    complete_coefficient_pdf = torch.where(
        document_pdf_mass.index_select(0, target_rows.layout.document_ids) > 0,
        complete_coefficient_pdf,
        torch.ones_like(complete_coefficient_pdf),
    )
    return AudioChirpletDonorPrior(
        complete_coefficient_pdf=complete_coefficient_pdf,
        metrics=PackedAudioChirpletDonorMetricReceipt(
            comparator_coefficient_counts=torch.bincount(
                target_rows.layout.document_ids[positive_telescope_rows],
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


__all__ = [
    "AudioChirpletDonorPrior",
    "AudioChirpletSourceEvidence",
    "AudioChirpletRateAuthorityPopulation",
    "AudioChirpletRateAuthoritySelection",
    "OpusPacketReanalysisRateAuthorityConfig",
    "PackedAudioChirpletDonorMetricReceipt",
    "audio_chirplet_donor_prior",
    "audio_chirplet_rate_authority_from_source_configuration",
    "immutable_opus_source_intervals",
    "open_audio_chirplet_rate_authority",
    "sample_opus_packet_donor_observation",
    "sample_opus_source_clips",
    "select_audio_chirplet_rate_authority",
]
