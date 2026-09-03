"""Source-owned codec-rate evidence and lower-rate audio conditioning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import NamedTuple

import torch

from codec.literal_numeric import literal_integer, literal_real

from .audio_chirplet_analysis import (
    compile_audio_chirplet_pcm_request,
    compile_audio_chirplet_window_analysis_authority,
    compile_audio_compact_frame_document_layout,
    compile_audio_complete_frame_document_layout,
    materialize_audio_chirplet_requested_generator_rows,
)
from .audio_chirplet_types import AudioChirpletConfig
from .audio_opus_donor import (
    AudioOpusDonorPopulation,
    AudioOpusDonorSourceSelection,
    audio_opus_donor_rate_selection,
    decode_audio_opus_donor_selection,
    open_audio_opus_donor_population,
    select_audio_opus_donor_tiles,
    select_audio_opus_source_schedule,
)
from .audio_media import (
    AudioMediaPopulation,
    PackedAudioClips,
    pack_audio_clips,
)
from .header import (
    CompleteTaskBasisDocumentLayout,
    PackedCompactFiniteProductTaskBasisLayout,
    accumulate_rate_distortion_prior_cover_,
    allocate_rate_distortion_prior_accumulator,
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


class AudioChirpletRateAuthoritySelection(NamedTuple):
    """One source-owned schedule selected from the immutable donor catalog."""

    media: AudioMediaPopulation
    donor_source: AudioOpusDonorSourceSelection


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
                "sampling_seed": sampling_seed_value,
                "decoder_timeout_seconds": decoder_timeout_seconds_value,
                **remaining_rate_authority,
            },
        }:
            match tuple(remaining_rate_authority):
                case ():
                    configured_bitrates = tuple(
                        literal_integer(value, "configured Opus bitrate")
                        for value in bitrates
                    )
                    if (
                        not configured_bitrates
                        or configured_bitrates[0] <= 0
                        or any(
                            right <= left
                            for left, right in zip(
                                configured_bitrates,
                                configured_bitrates[1:],
                            )
                        )
                    ):
                        raise TypeError(
                            "configured Opus bitrates must be positive and "
                            "strictly increasing"
                        )
                    return OpusPacketReanalysisRateAuthorityConfig(
                        packet_manifest_blob,
                        packet_blob,
                        dataset_discovery_config_from_mapping(donor_discovery),
                        tuple(
                            literal_integer(value, "Opus duration class")
                            for value in duration_classes
                        ),
                        configured_bitrates,
                        literal_integer(sampling_seed_value, "Opus sampling seed"),
                        literal_real(
                            decoder_timeout_seconds_value,
                            "Opus decoder timeout",
                        ),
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
    donor_source = select_audio_opus_source_schedule(
        population.donor,
        sample_ids,
        duration_classes_seconds=authority.duration_classes_seconds,
        sampling_seed=authority.sampling_seed,
    )
    return AudioChirpletRateAuthoritySelection(population.media, donor_source)


def sample_audio_chirplet_source_clips(
    selected: AudioChirpletRateAuthoritySelection,
    *,
    device: torch.device | str,
) -> PackedAudioClips:
    """Stream original PCM from one already-selected source interval."""

    return pack_audio_clips(
        selected.media,
        selected.donor_source.schedule,
        device=device,
    )


def _materialize_audio_chirplet_donor_rate_rows(
    chirplet: AudioChirpletConfig,
    observation: PackedAudioClips,
    plan,
    layout: (
        CompleteTaskBasisDocumentLayout
        | PackedCompactFiniteProductTaskBasisLayout
    ),
    complete_row_storage_positions: torch.Tensor,
) -> torch.Tensor:
    request = compile_audio_chirplet_pcm_request(
        plan,
        layout,
        observation.samples.geometry.document_offsets,
        complete_row_storage_positions,
    )
    unique_source_positions, source_request_positions = torch.unique(
        request.source_sample_positions,
        sorted=True,
        return_inverse=True,
    )
    return materialize_audio_chirplet_requested_generator_rows(
        (
            observation.samples.values.index_select(
                0,
                unique_source_positions,
            ),
            source_request_positions,
        ),
        observation.sample_rate,
        chirplet,
        plan,
        request,
    )


def audio_chirplet_donor_prior(
    complete_layout: (
        CompleteTaskBasisDocumentLayout
        | PackedCompactFiniteProductTaskBasisLayout
    ),
    chirplet: AudioChirpletConfig,
    population: AudioChirpletRateAuthorityPopulation,
    donor_source: AudioOpusDonorSourceSelection,
    *,
    device: torch.device | str,
    maximum_rows_per_cover: int,
) -> torch.Tensor:
    """Stream an immutable Opus telescope to one complete-row PDF operand."""

    donor_population = population.donor
    selection = select_audio_opus_donor_tiles(
        donor_population,
        donor_source,
        configured_bitrates=population.authority.configured_bitrates,
    )
    match complete_layout:
        case CompleteTaskBasisDocumentLayout() as explicit_layout:
            target_rows = explicit_layout.prepared.rows
            document_count = target_rows.document_offsets.shape[0] - 1
            row_count = target_rows.addresses.shape[0]
            target_device = target_rows.addresses.device
            descriptor_width = explicit_layout.prepared.geometry.descriptor_width
        case PackedCompactFiniteProductTaskBasisLayout() as compact_layout:
            document_count = compact_layout.document_row_offsets.shape[0] - 1
            row_count = sum(
                math.prod(axis.shape[0] for axis in emission.coordinate_axes)
                * emission.within_node_row_count
                for emission in compact_layout.emissions
            )
            target_device = compact_layout.document_row_offsets.device
            descriptor_width = compact_layout.geometry.descriptor_width
    bitrate_count = selection.record_positions.shape[0] // document_count
    rate_coordinates = torch.tensor(
        population.authority.configured_bitrates,
        dtype=torch.int64,
        device=target_device,
    )[:, None].expand(bitrate_count, document_count)
    accumulator = allocate_rate_distortion_prior_accumulator(
        row_count,
        rate_coordinates,
    )
    observations = tuple(
        decode_audio_opus_donor_selection(
            donor_population,
            audio_opus_donor_rate_selection(selection, rate_position),
            device=device,
        )
        for rate_position in range(bitrate_count)
    )
    terminal_observation = observations[-1]
    compilation = compile_audio_chirplet_window_analysis_authority(
        terminal_observation.samples.geometry,
        terminal_observation.sample_ids,
        chirplet,
    )
    donor_plan = compilation.analysis
    layout_operands = {
        "sample_rate": terminal_observation.sample_rate,
        "descriptor_width": descriptor_width,
    }
    match complete_layout:
        case CompleteTaskBasisDocumentLayout():
            donor_layout = compile_audio_complete_frame_document_layout(
                chirplet, compilation, **layout_operands
            )
        case PackedCompactFiniteProductTaskBasisLayout():
            donor_layout = compile_audio_compact_frame_document_layout(
                chirplet, compilation, **layout_operands
            )
    for begin in range(0, row_count, maximum_rows_per_cover):
        positions = torch.arange(
            begin,
            min(begin + maximum_rows_per_cover, row_count),
            dtype=torch.int64,
            device=target_device,
        )
        reference_values = _materialize_audio_chirplet_donor_rate_rows(
            chirplet,
            terminal_observation,
            donor_plan,
            donor_layout,
            positions,
        )
        match complete_layout:
            case CompleteTaskBasisDocumentLayout() as explicit_layout:
                document_positions = (
                    explicit_layout.prepared.rows.document_ids.index_select(
                        0, positions
                    )
                )
                valid_counts = (
                    explicit_layout.prepared.rows.valid_counts.index_select(
                        0, positions
                    )
                )
            case PackedCompactFiniteProductTaskBasisLayout() as compact_layout:
                document_positions = torch.searchsorted(
                    compact_layout.document_row_offsets[1:],
                    positions,
                    right=True,
                )
                valid_counts = compact_layout.runtime_scalar_counts.index_select(
                    0, document_positions
                )
        initialize_rate_distortion_prior_reference_cover_(
            accumulator,
            positions,
            reference_values,
            valid_counts,
        )
        for rate_position, observation in enumerate(observations):
            match rate_position == bitrate_count - 1:
                case True:
                    reconstruction_values = reference_values
                case False:
                    reconstruction_values = (
                        _materialize_audio_chirplet_donor_rate_rows(
                            chirplet,
                            observation,
                            donor_plan,
                            donor_layout,
                            positions,
                        )
                    )
            accumulate_rate_distortion_prior_cover_(
                accumulator,
                rate_position,
                positions,
                document_positions,
                reference_values,
                reconstruction_values,
                valid_counts,
            )
    return accumulator.raw_complete_coefficient_row_weights


__all__ = [
    "AudioChirpletRateAuthorityPopulation",
    "AudioChirpletRateAuthoritySelection",
    "OpusPacketReanalysisRateAuthorityConfig",
    "audio_chirplet_donor_prior",
    "audio_chirplet_rate_authority_from_source_configuration",
    "open_audio_chirplet_rate_authority",
    "sample_audio_chirplet_source_clips",
    "select_audio_chirplet_rate_authority",
]
