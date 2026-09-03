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
    CompactFiniteProductChirpletStructure,
    CompleteTaskBasisDocumentLayout,
    FiniteProductSourceDocumentPlan,
    PackedCompactFiniteProductTaskBasisLayout,
    accumulate_rate_,
    open_rate_distortion_fold,
    packed_owner_ids,
    rate_distortion_pdf,
    set_reference_,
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


class _RateCover(NamedTuple):
    positions: torch.Tensor
    documents: torch.Tensor
    widths: torch.Tensor
    request: AudioPCMRequest
    source_positions: torch.Tensor
    source_request_positions: torch.Tensor
    reference: torch.Tensor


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


def _rate_rows(
    chirplet: AudioChirpletConfig,
    observation: PackedAudioClips,
    compact: CompactFiniteProductChirpletStructure,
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
        chirplet,
        compact,
        request,
    )


def _cover_widths(
    layout: (
        CompleteTaskBasisDocumentLayout
        | PackedCompactFiniteProductTaskBasisLayout
    ),
    positions: torch.Tensor,
    documents: torch.Tensor,
) -> torch.Tensor:
    match layout:
        case CompleteTaskBasisDocumentLayout() as explicit:
            return explicit.prepared.rows.valid_counts.index_select(
                0, positions
            )
        case PackedCompactFiniteProductTaskBasisLayout() as compact:
            return compact.runtime_scalar_counts.index_select(0, documents)


def audio_chirplet_prior(
    population: AudioChirpletRateAuthorityPopulation,
    planned: FiniteProductSourceDocumentPlan[
        AudioChirpletRateAuthoritySelection,
        CompactFiniteProductChirpletStructure,
    ],
    chirplet: AudioChirpletConfig,
    *,
    device: torch.device | str,
    maximum_rows_per_cover: int,
) -> torch.Tensor:
    """Stream an immutable Opus telescope to one complete-row PDF operand.

    Original PCM supplies ``C`` for the zero-reconstruction floor and every
    Opus rate supplies one ``C_hat[k]``. Original PCM is consumed once; the
    invariant bounded requests and their reference rows then remain resident.
    Exactly one decoded Opus pack and one reconstruction cover are live at a
    time; neither source positions nor reference coefficients are recomputed.
    """

    complete_layout = planned.task_basis.coefficient_layout
    compact = planned.task_basis.analysis_plan
    selected = planned.source_authority
    donor_population = population.donor
    selection = select_audio_opus_donor_tiles(
        donor_population,
        selected.donor_source,
        configured_bitrates=population.authority.configured_bitrates,
    )
    match complete_layout:
        case CompleteTaskBasisDocumentLayout() as explicit_layout:
            target_rows = explicit_layout.prepared.rows
            document_count = target_rows.document_offsets.shape[0] - 1
            row_count = target_rows.addresses.shape[0]
            target_device = target_rows.addresses.device
            row_documents = target_rows.document_ids
        case PackedCompactFiniteProductTaskBasisLayout() as compact_layout:
            document_count = compact_layout.document_row_offsets.shape[0] - 1
            row_count = int(compact_layout.document_row_offsets[-1])
            target_device = compact_layout.document_row_offsets.device
            row_documents = packed_owner_ids(
                compact_layout.document_row_offsets
            )
    bitrate_count = selection.record_positions.shape[0] // document_count
    rate_coordinates = torch.tensor(
        population.authority.configured_bitrates,
        dtype=torch.int64,
        device=target_device,
    )[:, None].expand(bitrate_count, document_count)
    fold = open_rate_distortion_fold(
        row_count,
        rate_coordinates,
    )
    reference = sample_audio_chirplet_source_clips(selected, device=device)
    covers: list[_RateCover] = []
    for begin in range(0, row_count, maximum_rows_per_cover):
        limit = min(begin + maximum_rows_per_cover, row_count)
        positions = torch.arange(
            begin,
            limit,
            dtype=torch.int64,
            device=target_device,
        )
        document_positions = row_documents[begin:limit]
        request = compile_audio_pcm_request(
            compact,
            complete_layout,
            reference.samples.geometry.document_offsets,
            positions,
        )
        source_positions, source_request_positions = torch.unique(
            request.source_sample_positions,
            sorted=True,
            return_inverse=True,
        )
        reference_values = _rate_rows(
            chirplet,
            reference,
            compact,
            request,
            source_positions,
            source_request_positions,
        )
        widths = _cover_widths(
            complete_layout,
            positions,
            document_positions,
        )
        set_reference_(
            fold,
            positions,
            reference_values,
            widths,
        )
        covers.append(
            _RateCover(
                positions,
                document_positions,
                widths,
                request,
                source_positions,
                source_request_positions,
                reference_values,
            )
        )
    del reference

    for rate_position in range(bitrate_count):
        reconstruction = decode_audio_opus_donor_selection(
            donor_population,
            audio_opus_donor_rate_selection(selection, rate_position),
            device=device,
        )
        for cover in covers:
            reconstruction_values = (
                _rate_rows(
                    chirplet,
                    reconstruction,
                    compact,
                    cover.request,
                    cover.source_positions,
                    cover.source_request_positions,
                )
            )
            accumulate_rate_(
                fold,
                rate_position,
                cover.positions,
                cover.documents,
                cover.reference,
                reconstruction_values,
                cover.widths,
            )
        del reconstruction

    return rate_distortion_pdf(
        fold,
        row_documents,
        document_count,
    )


__all__ = [
    "AudioChirpletRateAuthorityPopulation",
    "AudioChirpletRateAuthoritySelection",
    "OpusPacketReanalysisRateAuthorityConfig",
    "audio_chirplet_prior",
    "audio_chirplet_rate_authority_from_source_configuration",
    "open_audio_chirplet_rate_authority",
    "sample_audio_chirplet_source_clips",
    "select_audio_chirplet_rate_authority",
]
