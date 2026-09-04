"""Source-owned codec-rate evidence and lower-rate audio conditioning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from codec.literal_numeric import literal_integer, literal_real

from .audio_chirplet_analysis import (
    AudioPCMRequest,
    analyze_audio_rows,
    compile_audio_pcm_request,
)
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
    FiniteProductStructure,
    FiniteProductSourcePlan,
    CompactFiniteProductLayout,
    accumulate_rate_,
    byte_partitions,
    open_rate_distortion_fold,
    packed_owner_ids,
    rate_distortion_pdf,
    row_routes,
    sampled_field_document_byte_counts,
    set_reference_,
)
from .dataset_service import (
    DatasetDiscoveryConfig,
    dataset_discovery_config_from_mapping,
)


class OpusDonorConfig(NamedTuple):
    packet_manifest_blob: str
    packet_blob: str
    donor_discovery: DatasetDiscoveryConfig
    duration_classes_seconds: tuple[int, ...]
    configured_bitrates: tuple[int, ...]
    sampling_seed: int
    decoder_timeout_seconds: float


class AudioRatePopulation(NamedTuple):
    media: AudioMediaPopulation
    donor: AudioOpusDonorPopulation
    config: OpusDonorConfig


class AudioRateSelection(NamedTuple):
    """One source-owned schedule selected from the immutable donor catalog."""

    media: AudioMediaPopulation
    donor_source: AudioOpusDonorSourceSelection


def audio_chirplet_rate_authority_from_source_configuration(
    values: Mapping[str, object],
) -> OpusDonorConfig:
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
                    return OpusDonorConfig(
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
) -> AudioRatePopulation:
    """Open PCM and the source-owned immutable donor interval catalog."""

    config = audio_chirplet_rate_authority_from_source_configuration(
        source_configuration
    )
    donor = open_audio_opus_donor_population(
        donor_dataset_configuration,
        media,
        manifest_blob=config.packet_manifest_blob,
        packet_blob=config.packet_blob,
        discovery_configuration=config.donor_discovery,
        decoder_timeout_seconds=config.decoder_timeout_seconds,
    )
    return AudioRatePopulation(media, donor, config)


def select_audio_chirplet_rate_authority(
    population: AudioRatePopulation,
    sample_ids: Sequence[int] | torch.Tensor,
) -> AudioRateSelection:
    """Select source intervals from the source-owned donor interval catalog."""

    config = population.config
    donor_source = select_audio_opus_source_schedule(
        population.donor,
        sample_ids,
        duration_classes_seconds=config.duration_classes_seconds,
        sampling_seed=config.sampling_seed,
    )
    return AudioRateSelection(population.media, donor_source)


def sample_audio_chirplet_source_clips(
    selected: AudioRateSelection,
    *,
    device: torch.device | str,
) -> PackedAudioClips:
    """Stream original PCM from one already-selected source interval."""

    return pack_audio_clips(
        selected.media,
        selected.donor_source.schedule,
        device=device,
    )


def _rate_rows(
    observation: PackedAudioClips,
    compact: FiniteProductStructure,
    request: AudioPCMRequest,
    source_positions: torch.Tensor,
    source_request_positions: torch.Tensor,
) -> torch.Tensor:
    return analyze_audio_rows(
        (
            observation.samples.values.index_select(
                0,
                source_positions,
            ),
            source_request_positions,
        ),
        observation.sample_rate,
        compact,
        request,
    )


def _cover_widths(
    layout: CompactFiniteProductLayout,
    documents: torch.Tensor,
) -> torch.Tensor:
    return layout.runtime_scalar_counts.index_select(0, documents)


def _audio_rate_interval(
    selected: AudioRateSelection,
    interval: tuple[int, int],
) -> AudioRateSelection:
    """Project one bounded document interval without transcribing its schedule."""

    begin, limit = interval
    span = slice(begin, limit)
    source = selected.donor_source
    return selected._replace(
        donor_source=source._replace(
            schedule=source.schedule._make(
                value[span] for value in source.schedule
            ),
            tile_identities=source.tile_identities[span],
        )
    )


def _opus_prior_document_byte_counts(
    population: AudioRatePopulation,
    planned: FiniteProductSourcePlan[
        AudioRateSelection,
        FiniteProductStructure,
    ],
) -> torch.Tensor:
    """Bound the larger of donor decode and coefficient-analysis residency."""

    selected = planned.source_authority
    donor = select_audio_opus_donor_tiles(
        population.donor,
        selected.donor_source,
        configured_bitrates=population.config.configured_bitrates,
    )
    document_count = selected.donor_source.schedule.sample_ids.shape[0]
    bitrate_count = len(population.config.configured_bitrates)
    container_bytes = torch.tensor(
        tuple(
            population.donor.manifest.tiles[int(position)].container_byte_length
            for position in donor.record_positions
        ),
        dtype=torch.int64,
        device=planned.acquisition_byte_counts.device,
    ).reshape(bitrate_count, document_count).max(0).values
    sampled_field_bytes = sampled_field_document_byte_counts(
        planned.field_geometry,
        torch.float32,
    )
    container_storage = container_bytes
    decoder_input_containers = container_bytes
    decoder_stdout_fields = sampled_field_bytes
    decoder_buffer_fields = sampled_field_bytes
    pinned_donor_fields = sampled_field_bytes
    device_donor_fields = sampled_field_bytes
    donor_decode_peak = (
        container_storage
        + decoder_input_containers
        + decoder_stdout_fields
        + decoder_buffer_fields
        + pinned_donor_fields
    )
    donor_transfer_peak = (
        container_storage
        + decoder_buffer_fields
        + pinned_donor_fields
        + device_donor_fields
    )
    donor_source_peak = torch.maximum(
        donor_decode_peak,
        donor_transfer_peak,
    )

    pinned_reference_fields = sampled_field_bytes
    device_reference_fields = sampled_field_bytes
    retained_reference_results = (
        planned.task_basis.coefficient_layout.document_row_offsets.diff()
        * planned.task_basis.coefficient_layout.runtime_scalar_counts
        * torch.float32.itemsize
    )
    decode_peak = (
        pinned_reference_fields
        + device_reference_fields
        + donor_source_peak
    )
    coefficient_peak = (
        pinned_reference_fields
        + device_reference_fields
        + retained_reference_results
        + planned.acquisition_byte_counts
    )
    return torch.maximum(decode_peak, coefficient_peak)


def audio_chirplet_prior(
    population: AudioRatePopulation,
    planned: FiniteProductSourcePlan[
        AudioRateSelection,
        FiniteProductStructure,
    ],
    *,
    device: torch.device | str,
    maximum_rows_per_cover: int,
    value_acquisition_byte_capacity: int,
) -> torch.Tensor:
    """Stream an immutable Opus telescope to one complete-row PDF operand.

    Original PCM supplies ``C`` for the zero-reconstruction floor and every
    Opus rate supplies one ``C_hat[k]``. One byte-bounded document interval of
    original PCM is consumed at a time. Each rate is decoded once per interval,
    and one bounded coefficient cover at a time is folded through that rate;
    exactly one interval-local decoded Opus pack is live beside the reference.
    """

    compact_layout = planned.task_basis.coefficient_layout
    compact = planned.task_basis.analysis_plan
    selected = planned.source_authority
    donor_population = population.donor
    document_count = compact_layout.document_row_offsets.shape[0] - 1
    row_count = compact_layout.row_index.row_count
    target_device = compact_layout.document_row_offsets.device
    row_documents = packed_owner_ids(compact_layout.document_row_offsets)
    bitrate_count = len(population.config.configured_bitrates)
    rate_coordinates = torch.tensor(
        population.config.configured_bitrates,
        dtype=torch.int64,
        device=target_device,
    )[:, None].expand(bitrate_count, document_count)
    fold = open_rate_distortion_fold(
        row_count,
        rate_coordinates,
    )
    route = row_routes(
        byte_partitions(
            (_opus_prior_document_byte_counts(population, planned),),
            value_acquisition_byte_capacity,
            target_device,
        ),
        (compact_layout.document_row_offsets,),
    )[0]
    for document_begin, document_limit in route.partition.document_intervals:
        row_begin = route.row_offsets[document_begin]
        row_limit = route.row_offsets[document_limit]
        interval_source = _audio_rate_interval(
            selected,
            (document_begin, document_limit),
        )
        selection = select_audio_opus_donor_tiles(
            donor_population,
            interval_source.donor_source,
            configured_bitrates=population.config.configured_bitrates,
        )
        reference = sample_audio_chirplet_source_clips(
            interval_source,
            device=device,
        )
        document_source_starts = torch.zeros(
            document_count,
            dtype=torch.int64,
            device=target_device,
        )
        document_source_starts[document_begin:document_limit] = (
            reference.samples.geometry.document_offsets[:-1]
        )
        for rate_position in range(bitrate_count):
            reconstruction = decode_audio_opus_donor_selection(
                donor_population,
                audio_opus_donor_rate_selection(selection, rate_position),
                device=device,
            )
            for begin in range(row_begin, row_limit, maximum_rows_per_cover):
                limit = min(begin + maximum_rows_per_cover, row_limit)
                positions = torch.arange(
                    begin,
                    limit,
                    dtype=torch.int64,
                    device=target_device,
                )
                document_positions = row_documents[begin:limit]
                request = compile_audio_pcm_request(
                    compact,
                    compact_layout,
                    document_source_starts,
                    positions,
                )
                source_positions, source_request_positions = torch.unique(
                    request.source_sample_positions,
                    sorted=True,
                    return_inverse=True,
                )
                reference_values = _rate_rows(
                    reference,
                    compact,
                    request,
                    source_positions,
                    source_request_positions,
                )
                widths = _cover_widths(
                    compact_layout,
                    document_positions,
                )
                match rate_position:
                    case 0:
                        set_reference_(
                            fold,
                            positions,
                            reference_values,
                            widths,
                        )
                    case _:
                        pass
                reconstruction_values = _rate_rows(
                    reconstruction,
                    compact,
                    request,
                    source_positions,
                    source_request_positions,
                )
                accumulate_rate_(
                    fold,
                    rate_position,
                    positions,
                    document_positions,
                    reference_values,
                    reconstruction_values,
                    widths,
                )
                del (
                    positions,
                    document_positions,
                    request,
                    source_positions,
                    source_request_positions,
                    reference_values,
                    reconstruction_values,
                    widths,
                )
            del reconstruction
        del (
            interval_source,
            selection,
            reference,
            document_source_starts,
        )

    return rate_distortion_pdf(
        fold,
        row_documents,
        document_count,
    )


__all__ = [
    "AudioRatePopulation",
    "AudioRateSelection",
    "OpusDonorConfig",
    "audio_chirplet_prior",
    "audio_chirplet_rate_authority_from_source_configuration",
    "open_audio_chirplet_rate_authority",
    "sample_audio_chirplet_source_clips",
    "select_audio_chirplet_rate_authority",
]
