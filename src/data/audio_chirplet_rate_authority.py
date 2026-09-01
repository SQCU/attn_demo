"""Source-owned codec-rate evidence and lower-rate audio conditioning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from .audio_chirplet_analysis import (
    audio_chirplet_generator_requests_from_complete_rows,
    compile_audio_chirplet_requested_analysis_plan,
    compile_audio_complete_frame_analysis_plan,
    compile_audio_complete_frame_document_layout,
    materialize_audio_chirplet_requested_generator_rows,
)
from .audio_chirplet_types import AudioChirpletConfig
from .audio_opus_donor import (
    AudioOpusDonorPopulation,
    PackedAudioOpusDonorSelection,
    PackedAudioOpusRateEvidence,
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
    PackedAudioSampleRows,
    compile_uniform_audio_clip_schedule,
    immutable_audio_source_intervals,
    pack_audio_clips,
)
from .header import (
    CompleteTaskBasisDocumentLayout,
    ImmutableSourceIntervalIdentity,
    RateDistortionPriorRows,
    complete_coefficient_rate_distortion_prior,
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
    donor_dataset_configuration: Mapping[str, object]
    authority: OpusPacketReanalysisRateAuthorityConfig


class AudioChirpletDonorSelection(NamedTuple):
    """One immutable donor population and its selected packet ladder."""

    population: AudioOpusDonorPopulation
    selection: PackedAudioOpusDonorSelection


class AudioChirpletRateAuthoritySelection(NamedTuple):
    """One source schedule plus its structurally selected PDF evidence."""

    population: AudioChirpletRateAuthorityPopulation
    source_schedule: AudioClipSchedule
    donor_selections: tuple[AudioChirpletDonorSelection, ...]


class PackedAudioChirpletDonorMetricReceipt(NamedTuple):
    """Compact highest-rate-donor-reference telescope reductions."""

    terminal_reference_comparator_coefficient_counts: torch.Tensor
    terminal_reference_zero_reconstruction_coefficient_distortion: torch.Tensor
    operating_point_to_terminal_reference_coefficient_distortion: torch.Tensor
    positive_terminal_reference_distortion_reduction: torch.Tensor
    rate_evidence: PackedAudioOpusRateEvidence


class AudioChirpletDonorPrior(NamedTuple):
    """Transient complete-row policy input plus its compact metric receipt."""

    complete_coefficient_pdf: torch.Tensor
    metrics: PackedAudioChirpletDonorMetricReceipt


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
    """Open PCM while retaining the immutable donor configuration unopened."""

    authority = audio_chirplet_rate_authority_from_source_configuration(
        source_configuration
    )
    return AudioChirpletRateAuthorityPopulation(
        media,
        donor_dataset_configuration,
        authority,
    )


def select_audio_chirplet_rate_authority(
    population: AudioChirpletRateAuthorityPopulation,
    sample_ids: Sequence[int] | torch.Tensor,
    complete_coefficient_pdf_producer: str,
) -> AudioChirpletRateAuthoritySelection:
    """Select source intervals under the configured PDF-producer law."""

    authority = population.authority
    match complete_coefficient_pdf_producer:
        case "uniform_complete_coefficient_rows_v1":
            source_schedule = compile_uniform_audio_clip_schedule(
                torch.as_tensor(sample_ids, dtype=torch.int64, device="cpu"),
                population.media,
                durations_seconds=authority.duration_classes_seconds,
                sampling_seed=authority.sampling_seed,
            )
            donor_selections = ()
        case "opus_rate_telescope_complete_coefficient_rows_v1":
            donor = open_audio_opus_donor_population(
                population.donor_dataset_configuration,
                population.media,
                manifest_blob=authority.packet_manifest_blob,
                packet_blob=authority.packet_blob,
                discovery_configuration=authority.donor_discovery,
                decoder_timeout_seconds=authority.decoder_timeout_seconds,
            )
            donor_selection = AudioChirpletDonorSelection(
                donor,
                select_audio_opus_donor_tiles(
                    donor,
                    sample_ids,
                    duration_classes_seconds=(
                        authority.duration_classes_seconds
                    ),
                    configured_bitrates=authority.configured_bitrates,
                    sampling_seed=authority.sampling_seed,
                ),
            )
            source_schedule = audio_opus_source_schedule(*donor_selection)
            donor_selections = (donor_selection,)
        case unsupported:
            raise TypeError(
                "unsupported audio complete coefficient-row PDF producer "
                f"{unsupported!r}"
            )
    return AudioChirpletRateAuthoritySelection(
        population,
        source_schedule,
        donor_selections,
    )


def sample_audio_chirplet_source_clips(
    selected: AudioChirpletRateAuthoritySelection,
    *,
    device: torch.device | str,
) -> PackedAudioClips:
    """Stream original PCM from one already-selected source interval."""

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


def immutable_audio_chirplet_source_intervals(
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
    selected: AudioChirpletDonorSelection,
    *,
    device: torch.device | str,
) -> PackedDecodedAudioOpusDonor:
    """Fetch and decode the Opus ladder from the same donor selection."""

    match selected:
        case AudioChirpletDonorSelection():
            return decode_audio_opus_donor_selection(
                *selected,
                device=device,
            )
        case unsupported:
            raise TypeError(f"unsupported audio rate selection {unsupported!r}")


def audio_chirplet_donor_prior(
    complete_layout: CompleteTaskBasisDocumentLayout,
    chirplet: AudioChirpletConfig,
    observation: PackedDecodedAudioOpusDonor,
) -> AudioChirpletDonorPrior:
    """Reduce an immutable Opus rate telescope to one row-aligned PDF.

    The decoded ladder is rate-major: document ``k * D + d`` reanalyzes the
    same source interval as planned document ``d`` at configured rate ``k``.
    The value-free refit plan maps every packed reconstructed row directly to
    its planned complete-row identity and bitrate coordinate. The highest-rate
    donor row is the telescope's terminal reference, so no target PCM or target
    coefficient is read. The cumulative-minimum distortion envelope absorbs
    codec non-monotonicity; its nonnegative incremental improvements are
    divided by configured bitrate increments and summed over rates. This
    produces exactly one exogenous weight per complete coefficient row. No
    ancestor closure or donor-local selection occurs here; the shared
    PDF/budget reduction owns that operation.
    """

    target_rows = complete_layout.prepared.rows
    document_count = target_rows.document_offsets.shape[0] - 1
    bitrate_count = (
        observation.rate_evidence.configured_bitrate_bits_per_second.shape[0]
    )
    refit_plan = compile_audio_complete_frame_analysis_plan(
        observation.refit_clips.samples.geometry,
        observation.refit_clips.sample_ids,
        chirplet,
    )
    refit_layout = compile_audio_complete_frame_document_layout(
        chirplet,
        refit_plan,
        sample_rate=observation.refit_clips.sample_rate,
        descriptor_width=complete_layout.prepared.geometry.descriptor_width,
    )
    refit_rows = refit_layout.prepared.rows
    document_generators, generator_rows = (
        audio_chirplet_generator_requests_from_complete_rows(
            refit_plan,
            refit_layout.prepared.serialized_input_row_positions,
            refit_rows.document_offsets,
            refit_rows.document_ids,
            refit_rows.complete_row_positions,
        )
    )
    request = compile_audio_chirplet_requested_analysis_plan(
        refit_plan,
        observation.refit_clips.samples.geometry.document_offsets,
        refit_rows.document_ids,
        document_generators,
        generator_rows,
    )
    unique_source_positions, source_request_positions = torch.unique(
        request.source_sample_positions,
        sorted=True,
        return_inverse=True,
    )
    refit_values = materialize_audio_chirplet_requested_generator_rows(
        PackedAudioSampleRows(
            observation.refit_clips.samples.values.index_select(
                0,
                unique_source_positions,
            ),
            source_request_positions,
        ),
        observation.refit_clips.sample_rate,
        chirplet,
        refit_plan,
        request,
    )
    refit_documents = refit_rows.document_ids
    target_documents = observation.document_indices.index_select(
        0,
        refit_documents,
    )
    target_positions = (
        target_rows.document_offsets.index_select(
            0,
            target_documents,
        )
        + refit_rows.complete_row_positions
    )
    rate_positions = observation.configured_bitrate_indices.index_select(
        0,
        refit_documents,
    )
    terminal_positions = torch.nonzero(
        rate_positions.eq(bitrate_count - 1)
    ).flatten()
    terminal_reference_values = refit_values.new_zeros(
        target_rows.addresses.shape[0],
        refit_values.shape[1],
    ).index_copy(
        0,
        target_positions.index_select(0, terminal_positions),
        refit_values.index_select(0, terminal_positions),
    )
    match complete_coefficient_rate_distortion_prior(
        terminal_reference_values,
        target_rows.valid_counts,
        refit_values,
        target_positions,
        rate_positions,
        observation.rate_evidence.configured_bitrate_bits_per_second,
        target_rows.document_ids,
    ):
        case RateDistortionPriorRows(
            operating_point_row_distortion,
            positive_row_distortion_reduction_rows,
            complete_coefficient_pdf,
        ):
            operating_point_to_terminal_reference_distortion = torch.zeros(
                (bitrate_count, document_count),
                dtype=torch.float32,
                device=terminal_reference_values.device,
            ).index_add(
                1,
                target_rows.document_ids,
                operating_point_row_distortion,
            )
            positive_terminal_reference_distortion_reduction = torch.zeros_like(
                operating_point_to_terminal_reference_distortion
            ).index_add(
                1,
                target_rows.document_ids,
                positive_row_distortion_reduction_rows,
            )

    positive_telescope_rows = complete_coefficient_pdf > 0
    return AudioChirpletDonorPrior(
        complete_coefficient_pdf=complete_coefficient_pdf,
        metrics=PackedAudioChirpletDonorMetricReceipt(
            torch.bincount(
                target_rows.document_ids[positive_telescope_rows],
                minlength=document_count,
            ),
            torch.zeros(
                document_count,
                dtype=torch.float32,
                device=terminal_reference_values.device,
            ).index_add(
                0,
                target_rows.document_ids,
                (
                    terminal_reference_values.to(torch.float32).square()
                    * (
                        torch.arange(
                            terminal_reference_values.shape[1],
                            device=terminal_reference_values.device,
                        )[None]
                        < target_rows.valid_counts[:, None]
                    )
                ).sum(1),
            ),
            operating_point_to_terminal_reference_distortion,
            positive_terminal_reference_distortion_reduction,
            observation.rate_evidence,
        ),
    )


__all__ = [
    "AudioChirpletDonorPrior",
    "AudioChirpletDonorSelection",
    "AudioChirpletRateAuthorityPopulation",
    "AudioChirpletRateAuthoritySelection",
    "OpusPacketReanalysisRateAuthorityConfig",
    "PackedAudioChirpletDonorMetricReceipt",
    "audio_chirplet_donor_prior",
    "audio_chirplet_rate_authority_from_source_configuration",
    "immutable_audio_chirplet_source_intervals",
    "open_audio_chirplet_rate_authority",
    "sample_opus_packet_donor_observation",
    "sample_audio_chirplet_source_clips",
    "select_audio_chirplet_rate_authority",
]
