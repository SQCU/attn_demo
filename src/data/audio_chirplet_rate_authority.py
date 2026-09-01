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
    audio_opus_donor_rate_selection,
    decode_audio_opus_donor_selection,
    merge_audio_opus_rate_evidence,
    open_audio_opus_donor_population,
    select_audio_opus_donor_tiles_for_source_schedule,
    select_audio_opus_source_schedule,
)
from .audio_media import (
    AudioClipSchedule,
    AudioMediaPopulation,
    PackedAudioClips,
    PackedAudioSampleRows,
    immutable_audio_source_intervals,
    pack_audio_clips,
)
from .header import (
    CompleteTaskBasisDocumentLayout,
    ImmutableSourceIntervalIdentity,
    RateDistortionPriorRows,
    accumulate_rate_distortion_prior_cover_,
    allocate_rate_distortion_prior_accumulator,
    finalize_rate_distortion_prior_accumulator,
    initialize_rate_distortion_prior_reference_cover_,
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


class AudioChirpletDonorSelection(NamedTuple):
    """One immutable donor population and its selected packet ladder."""

    population: AudioOpusDonorPopulation
    selection: PackedAudioOpusDonorSelection


class AudioChirpletRateAuthoritySelection(NamedTuple):
    """One source-owned schedule selected from the immutable donor catalog."""

    media: AudioMediaPopulation
    source_schedule: AudioClipSchedule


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
    """Open PCM and the source-owned immutable donor interval catalog."""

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
    sample_ids: Sequence[int] | torch.Tensor,
) -> AudioChirpletRateAuthoritySelection:
    """Select source intervals from the source-owned donor interval catalog."""

    authority = population.authority
    source_schedule = select_audio_opus_source_schedule(
        population.donor,
        sample_ids,
        duration_classes_seconds=authority.duration_classes_seconds,
        sampling_seed=authority.sampling_seed,
    )
    return AudioChirpletRateAuthoritySelection(population.media, source_schedule)


def select_audio_chirplet_donor_prior(
    population: AudioChirpletRateAuthorityPopulation,
    source_schedule: AudioClipSchedule,
) -> AudioChirpletDonorSelection:
    """Exact-join an external Opus prior to an already planned source."""

    return AudioChirpletDonorSelection(
        population.donor,
        select_audio_opus_donor_tiles_for_source_schedule(
            population.donor,
            source_schedule,
            configured_bitrates=population.authority.configured_bitrates,
        ),
    )


def sample_audio_chirplet_source_clips(
    selected: AudioChirpletRateAuthoritySelection,
    *,
    device: torch.device | str,
) -> PackedAudioClips:
    """Stream original PCM from one already-selected source interval."""

    match selected:
        case AudioChirpletRateAuthoritySelection(
            media=media,
            source_schedule=source_schedule,
        ):
            return pack_audio_clips(
                media,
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
            media=media,
            source_schedule=source_schedule,
        ):
            return immutable_audio_source_intervals(
                media,
                source_schedule,
            )
        case unsupported:
            raise TypeError(f"unsupported audio rate selection {unsupported!r}")


def _plan_audio_chirplet_donor_rate(
    complete_layout: CompleteTaskBasisDocumentLayout,
    chirplet: AudioChirpletConfig,
    observation: PackedDecodedAudioOpusDonor,
):
    plan = compile_audio_complete_frame_analysis_plan(
        observation.refit_clips.samples.geometry,
        observation.refit_clips.sample_ids,
        chirplet,
    )
    layout = compile_audio_complete_frame_document_layout(
        chirplet,
        plan,
        sample_rate=observation.refit_clips.sample_rate,
        descriptor_width=complete_layout.prepared.geometry.descriptor_width,
    )
    return plan, layout


def _materialize_audio_chirplet_donor_rate_rows(
    chirplet: AudioChirpletConfig,
    observation: PackedDecodedAudioOpusDonor,
    plan,
    layout: CompleteTaskBasisDocumentLayout,
    complete_row_storage_positions: torch.Tensor,
) -> torch.Tensor:
    rows = layout.prepared.rows
    documents = rows.document_ids.index_select(
        0,
        complete_row_storage_positions,
    )
    complete_positions = rows.complete_row_positions.index_select(
        0,
        complete_row_storage_positions,
    )
    document_generators, generator_rows = (
        audio_chirplet_generator_requests_from_complete_rows(
            plan,
            layout.prepared.serialized_input_row_positions,
            rows.document_offsets,
            documents,
            complete_positions,
        )
    )
    request = compile_audio_chirplet_requested_analysis_plan(
        plan,
        observation.refit_clips.samples.geometry.document_offsets,
        documents,
        document_generators,
        generator_rows,
    )
    unique_source_positions, source_request_positions = torch.unique(
        request.source_sample_positions,
        sorted=True,
        return_inverse=True,
    )
    return materialize_audio_chirplet_requested_generator_rows(
        PackedAudioSampleRows(
            observation.refit_clips.samples.values.index_select(
                0,
                unique_source_positions,
            ),
            source_request_positions,
        ),
        observation.refit_clips.sample_rate,
        chirplet,
        plan,
        request,
    )


def audio_chirplet_donor_prior(
    complete_layout: CompleteTaskBasisDocumentLayout,
    chirplet: AudioChirpletConfig,
    selected: AudioChirpletDonorSelection,
    *,
    device: torch.device | str,
    maximum_rows_per_cover: int,
) -> AudioChirpletDonorPrior:
    """Stream an immutable Opus telescope to one complete-row PDF operand."""

    target_rows = complete_layout.prepared.rows
    document_count = target_rows.document_offsets.shape[0] - 1
    bitrate_count = (
        selected.selection.record_positions.shape[0] // document_count
    )
    rate_coordinates = torch.tensor(
        tuple(
            selected.population.manifest.tiles[int(position)]
            .configured_bitrate_bits_per_second
            for position in selected.selection.record_positions
        ),
        dtype=torch.int64,
        device=target_rows.addresses.device,
    ).view(bitrate_count, document_count)
    accumulator = allocate_rate_distortion_prior_accumulator(
        target_rows.addresses.shape[0],
        target_rows.document_ids,
        rate_coordinates,
    )
    terminal_observation = decode_audio_opus_donor_selection(
        selected.population,
        audio_opus_donor_rate_selection(
            selected.selection,
            bitrate_count - 1,
        ),
        device=device,
    )
    terminal_plan, terminal_layout = _plan_audio_chirplet_donor_rate(
        complete_layout,
        chirplet,
        terminal_observation,
    )
    row_count = target_rows.addresses.shape[0]
    for begin in range(0, row_count, maximum_rows_per_cover):
        positions = torch.arange(
            begin,
            min(begin + maximum_rows_per_cover, row_count),
            dtype=torch.int64,
            device=target_rows.addresses.device,
        )
        initialize_rate_distortion_prior_reference_cover_(
            accumulator,
            positions,
            _materialize_audio_chirplet_donor_rate_rows(
                chirplet,
                terminal_observation,
                terminal_plan,
                terminal_layout,
                positions,
            ),
            target_rows.valid_counts.index_select(0, positions),
        )
    evidence = []
    for rate_position in range(bitrate_count):
        match rate_position == bitrate_count - 1:
            case True:
                observation = terminal_observation
                plan, layout = terminal_plan, terminal_layout
            case False:
                observation = decode_audio_opus_donor_selection(
                    selected.population,
                    audio_opus_donor_rate_selection(
                        selected.selection,
                        rate_position,
                    ),
                    device=device,
                )
                plan, layout = _plan_audio_chirplet_donor_rate(
                    complete_layout,
                    chirplet,
                    observation,
                )
        evidence.append(observation.rate_evidence)
        for begin in range(0, row_count, maximum_rows_per_cover):
            positions = torch.arange(
                begin,
                min(begin + maximum_rows_per_cover, row_count),
                dtype=torch.int64,
                device=target_rows.addresses.device,
            )
            reference_values = _materialize_audio_chirplet_donor_rate_rows(
                chirplet,
                terminal_observation,
                terminal_plan,
                terminal_layout,
                positions,
            )
            accumulate_rate_distortion_prior_cover_(
                accumulator,
                rate_position,
                positions,
                reference_values,
                _materialize_audio_chirplet_donor_rate_rows(
                    chirplet,
                    observation,
                    plan,
                    layout,
                    positions,
                ),
                target_rows.valid_counts.index_select(0, positions),
            )
    match finalize_rate_distortion_prior_accumulator(accumulator):
        case RateDistortionPriorRows(
            terminal_zero_distortion,
            operating_point_distortion,
            positive_distortion_reduction,
            complete_coefficient_pdf,
        ):
            pass
    positive_telescope_rows = complete_coefficient_pdf.gt(0)
    return AudioChirpletDonorPrior(
        complete_coefficient_pdf=complete_coefficient_pdf,
        metrics=PackedAudioChirpletDonorMetricReceipt(
            torch.bincount(
                target_rows.document_ids[positive_telescope_rows],
                minlength=document_count,
            ),
            terminal_zero_distortion,
            operating_point_distortion,
            positive_distortion_reduction,
            merge_audio_opus_rate_evidence(tuple(evidence)),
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
    "sample_audio_chirplet_source_clips",
    "select_audio_chirplet_donor_prior",
    "select_audio_chirplet_rate_authority",
]
