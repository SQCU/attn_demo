"""Immutable Opus allocation evidence over exact authored audio intervals.

Compressed containers exist only at the dataset transport boundary.  The
source decodes each selected range back to its declared PCM relation before
the unchanged chirplet analysis; neither bytes nor an Opus tag cross the
coefficient/model boundary.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from typing import NamedTuple

import torch

from src.artifact_publication import (
    atomic_binary_publication,
    bytes_sha256,
    file_sha256,
    write_bytes_atomic,
)
from src.literal_json import literal_json_loads

from .audio_media import (
    AUDIO_MEDIA_SCALAR_FORMAT,
    AudioClipSchedule,
    AudioMediaPopulation,
    PackedAudioClips,
    pack_audio_clips,
    resolve_audio_population_starts,
)
from .header import (
    PackedSampledFields,
    exclusive_prefix_offsets,
    mix_uint64,
    packed_sampled_field_geometry,
    unsigned_remainder,
)
from .dataset_service import (
    DatasetBlobDescriptor,
    DatasetByteRange,
    DatasetClient,
    DatasetDiscoveryConfig,
    PublishedDatasetReplica,
    content_addressed_dataset_descriptor_from_mapping,
    cpu_tensor_byte_view,
    exact_blob,
    make_dataset_descriptor,
    open_dataset_client,
    publish_dataset_descriptor,
    read_dataset_blob,
    read_dataset_ranges,
)
from .task_basis_types import (
    exact_literal_int,
    exact_literal_str,
    namedtuple_from_exact_mapping,
)


AUDIO_OPUS_DONOR_MANIFEST_FORMAT = "audio_opus_rate_donor_v1"
OPUS_DONOR_MANIFEST_BLOB = "opus_donor_manifest.json"
OPUS_DONOR_PACKET_BLOB = "opus_donor_packets.bin"
OPUS_DONOR_DESCRIPTOR_FILE = "dataset_descriptor.json"


class FFmpegLibopusEncoderLaw(NamedTuple):
    ffmpeg_executable_sha256: str
    ffmpeg_version_output_sha256: str
    ffmpeg_libopus_help_sha256: str
    application: str
    vbr_mode: str
    frame_duration_milliseconds: int
    compression_level: int


class FFmpegOpusDecoderLaw(NamedTuple):
    output_scalar_format: str
    channel_order: str


class AudioOpusDonorTile(NamedTuple):
    tile_identity: int
    source_artifact_id: int
    source_media_index: int
    source_media_start_sample: int
    source_corpus_start_sample: int
    source_sample_count: int
    duration_class_samples: int
    configured_bitrate_bits_per_second: int
    container_byte_offset: int
    container_byte_length: int
    container_sha256: str
    decoded_sample_count: int
    decoded_f32le_sha256: str


class AudioOpusDonorManifest(NamedTuple):
    source_dataset_identity: str
    source_dataset_digest: str
    source_manifest_blob: str
    source_pcm_blob: str
    packet_blob: str
    packet_blob_sha256: str
    packet_blob_byte_length: int
    sample_rate: int
    channel_count: int
    encoder_law: FFmpegLibopusEncoderLaw
    decoder_law: FFmpegOpusDecoderLaw
    tiles: tuple[AudioOpusDonorTile, ...]


class AudioOpusDonorIndex(NamedTuple):
    """One immutable indexed view of the manifest's interval-rate relation."""

    duration_samples: torch.Tensor
    duration_catalog_offsets: torch.Tensor
    duration_catalog_positions: torch.Tensor
    catalog_tile_identities: torch.Tensor
    sorted_tile_identities: torch.Tensor
    tile_identity_catalog_positions: torch.Tensor
    catalog_source_media_indices: torch.Tensor
    catalog_source_media_start_samples: torch.Tensor
    catalog_source_corpus_start_samples: torch.Tensor
    catalog_source_sample_counts: torch.Tensor
    configured_bitrates: torch.Tensor
    rate_catalog_record_positions: torch.Tensor


class AudioOpusDonorPopulation(NamedTuple):
    dataset: DatasetClient
    manifest: AudioOpusDonorManifest
    index: AudioOpusDonorIndex
    decoder_timeout_seconds: float


class AudioOpusDonorSourceSelection(NamedTuple):
    """A source schedule with its retained immutable donor foreign keys."""

    schedule: AudioClipSchedule
    tile_identities: torch.Tensor


class PackedAudioOpusDonorSelection(NamedTuple):
    sample_ids: torch.Tensor
    record_positions: torch.Tensor
    duration_indices: torch.Tensor
    document_indices: torch.Tensor
    configured_bitrate_indices: torch.Tensor


class FFmpegRuntime(NamedTuple):
    executable: str
    encoder_law: FFmpegLibopusEncoderLaw


def _require_ffmpeg_executable(context: str) -> str:
    executable = shutil.which("ffmpeg")
    match executable:
        case str() as resolved:
            return resolved
        case _:
            raise RuntimeError(f"ffmpeg is unavailable for {context}")


def _run_ffmpeg_pipe(
    command: tuple[str, ...],
    payload: bytes,
    timeout_seconds: float,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        command,
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_seconds,
        check=False,
    )


def _ffmpeg_filter(
    command: tuple[str, ...],
    payload: bytes,
    timeout_seconds: float,
) -> bytes:
    completed = _run_ffmpeg_pipe(
        command,
        payload,
        timeout_seconds,
    )
    match completed.returncode:
        case 0:
            return completed.stdout
        case _:
            raise RuntimeError(
                "ffmpeg donor construction failed: "
                f"{completed.stderr.decode(errors='replace')}"
            )


def inspect_ffmpeg_libopus_runtime(
    *,
    application: str,
    vbr_mode: str,
    frame_duration_milliseconds: int,
    compression_level: int,
) -> FFmpegRuntime:
    """Capture exact encoder runtime evidence for artifact construction."""

    resolved = _require_ffmpeg_executable("Opus donor export")
    version = subprocess.run(
        (resolved, "-version"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    encoder_help = subprocess.run(
        (resolved, "-hide_banner", "-h", "encoder=libopus"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    match (version.returncode, encoder_help.returncode):
        case (0, 0):
            return FFmpegRuntime(
                resolved,
                FFmpegLibopusEncoderLaw(
                    ffmpeg_executable_sha256=file_sha256(resolved),
                    ffmpeg_version_output_sha256=bytes_sha256(version.stdout),
                    ffmpeg_libopus_help_sha256=bytes_sha256(encoder_help.stdout),
                    application=application,
                    vbr_mode=vbr_mode,
                    frame_duration_milliseconds=frame_duration_milliseconds,
                    compression_level=compression_level,
                ),
            )
        case values:
            raise RuntimeError(f"ffmpeg/libopus inspection failed {values!r}")


def ffmpeg_libopus_encoder_command(
    executable: str,
    *,
    sample_rate: int,
    channel_count: int,
    configured_bitrate_bits_per_second: int,
    law: FFmpegLibopusEncoderLaw,
) -> tuple[str, ...]:
    """Lower the named encoder law to one exact pipe command."""

    return (
        executable,
        "-loglevel",
        "error",
        "-f",
        "f32le",
        "-ac",
        str(channel_count),
        "-ar",
        str(sample_rate),
        "-i",
        "pipe:0",
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-c:a",
        "libopus",
        "-application",
        law.application,
        "-b:a",
        str(configured_bitrate_bits_per_second),
        "-vbr",
        law.vbr_mode,
        "-frame_duration",
        str(law.frame_duration_milliseconds),
        "-compression_level",
        str(law.compression_level),
        "-f",
        "ogg",
        "pipe:1",
    )


def ffmpeg_opus_decoder_command(
    executable: str,
    *,
    sample_rate: int,
    channel_count: int,
    law: FFmpegOpusDecoderLaw,
) -> tuple[str, ...]:
    """Lower the named decoder law to one exact pipe command."""

    match law:
        case FFmpegOpusDecoderLaw(
            output_scalar_format=str() as output_scalar_format,
            channel_order="source_order",
        ) if output_scalar_format == AUDIO_MEDIA_SCALAR_FORMAT:
            return (
                executable,
                "-loglevel",
                "error",
                "-f",
                "ogg",
                "-i",
                "pipe:0",
                "-map",
                "0:a:0",
                "-vn",
                "-sn",
                "-dn",
                "-ac",
                str(channel_count),
                "-ar",
                str(sample_rate),
                "-f",
                "f32le",
                "pipe:1",
            )
        case unsupported:
            raise TypeError(f"unsupported Opus decoder law {unsupported!r}")


_ENCODER_LAW_STR_FIELDS = frozenset({
    "ffmpeg_executable_sha256",
    "ffmpeg_version_output_sha256",
    "ffmpeg_libopus_help_sha256",
    "application",
    "vbr_mode",
})
_TILE_STR_FIELDS = frozenset({"container_sha256", "decoded_f32le_sha256"})


def _literal_field_validators(
    product_type: type[tuple],
    str_fields: frozenset[str],
) -> dict[str, object]:
    scope = product_type.__name__
    return {
        field: (
            (lambda raw, _s=f"{scope}.{field}": exact_literal_str(raw, _s))
            if field in str_fields
            else (lambda raw, _s=f"{scope}.{field}": exact_literal_int(raw, _s))
        )
        for field in getattr(product_type, "_fields")
    }


def _encoder_law_from_mapping(
    values: Mapping[str, object],
) -> FFmpegLibopusEncoderLaw:
    return namedtuple_from_exact_mapping(
        FFmpegLibopusEncoderLaw,
        values,
        tag=("case", "ffmpeg_libopus_ogg_v1"),
        validators=_literal_field_validators(
            FFmpegLibopusEncoderLaw,
            _ENCODER_LAW_STR_FIELDS,
        ),
        scope="Opus encoder law",
    )


def _decoder_law_from_mapping(
    values: Mapping[str, object],
) -> FFmpegOpusDecoderLaw:
    match values:
        case {
            "case": "ffmpeg_ogg_opus_to_f32le_v1",
            "output_scalar_format": str() as scalar_format,
            "channel_order": "source_order" as channel_order,
            **remaining,
        } if not remaining and scalar_format == AUDIO_MEDIA_SCALAR_FORMAT:
            return FFmpegOpusDecoderLaw(scalar_format, channel_order)
        case _:
            raise TypeError(f"unsupported Opus decoder law {values!r}")


def _tile_from_mapping(values: Mapping[str, object]) -> AudioOpusDonorTile:
    return namedtuple_from_exact_mapping(
        AudioOpusDonorTile,
        values,
        validators=_literal_field_validators(
            AudioOpusDonorTile,
            _TILE_STR_FIELDS,
        ),
        scope="Opus donor tile",
    )


def audio_opus_donor_manifest_from_mapping(
    values: Mapping[str, object],
) -> AudioOpusDonorManifest:
    """Parse one exact source-linked immutable donor manifest."""

    match values:
        case {
            "format": str() as manifest_format,
            "source_dataset": {
                "identity": str() as source_identity,
                "digest": str() as source_digest,
                "manifest_blob": str() as source_manifest_blob,
                "pcm_blob": str() as source_pcm_blob,
                **source_remaining,
            },
            "packet_blob": {
                "name": str() as packet_blob,
                "sha256": str() as packet_sha256,
                "byte_length": int() as packet_byte_length,
                **packet_remaining,
            },
            "sample_rate": int() as sample_rate,
            "channel_count": int() as channel_count,
            "encoder_law": Mapping() as encoder_law,
            "decoder_law": Mapping() as decoder_law,
            "tiles": list() as tiles,
            **remaining,
        } if (
            not remaining
            and not source_remaining
            and not packet_remaining
            and manifest_format == AUDIO_OPUS_DONOR_MANIFEST_FORMAT
            and type(packet_byte_length) is int
            and type(sample_rate) is int
            and type(channel_count) is int
        ):
            return AudioOpusDonorManifest(
                source_identity,
                source_digest,
                source_manifest_blob,
                source_pcm_blob,
                packet_blob,
                packet_sha256,
                packet_byte_length,
                sample_rate,
                channel_count,
                _encoder_law_from_mapping(encoder_law),
                _decoder_law_from_mapping(decoder_law),
                tuple(_tile_from_mapping(tile) for tile in tiles),
            )
        case unsupported:
            raise TypeError(f"unsupported Opus donor manifest {unsupported!r}")


def audio_opus_donor_manifest_mapping(
    manifest: AudioOpusDonorManifest,
) -> dict[str, object]:
    """Publish the sole JSON schema accepted by the donor loader."""

    return {
        "format": AUDIO_OPUS_DONOR_MANIFEST_FORMAT,
        "source_dataset": {
            "identity": manifest.source_dataset_identity,
            "digest": manifest.source_dataset_digest,
            "manifest_blob": manifest.source_manifest_blob,
            "pcm_blob": manifest.source_pcm_blob,
        },
        "packet_blob": {
            "name": manifest.packet_blob,
            "sha256": manifest.packet_blob_sha256,
            "byte_length": manifest.packet_blob_byte_length,
        },
        "sample_rate": manifest.sample_rate,
        "channel_count": manifest.channel_count,
        "encoder_law": {
            "case": "ffmpeg_libopus_ogg_v1",
            **manifest.encoder_law._asdict(),
        },
        "decoder_law": {
            "case": "ffmpeg_ogg_opus_to_f32le_v1",
            **manifest.decoder_law._asdict(),
        },
        "tiles": [tile._asdict() for tile in manifest.tiles],
    }


def _require_derivative_relation(name: str, holds: bool) -> None:
    match holds:
        case True:
            return
        case False:
            raise ValueError(
                "Opus donor manifest violates its declared PCM derivative "
                f"relation: {name}"
            )


def _validate_opus_donor_manifest(
    manifest: AudioOpusDonorManifest,
    media: AudioMediaPopulation,
    donor: DatasetClient,
) -> None:
    packet_descriptor = exact_blob(
        donor,
        manifest.packet_blob,
        scope="Opus donor",
    )
    match len(manifest.tiles):
        case 0:
            raise ValueError("Opus donor manifest contains no tiles")
        case _:
            pass
    (
        media_indices,
        artifact_ids,
        media_starts,
        corpus_starts,
        sample_counts,
        duration_classes,
        decoded_counts,
        byte_offsets,
        byte_lengths,
    ) = torch.tensor(
        tuple(
            (
                tile.source_media_index,
                tile.source_artifact_id,
                tile.source_media_start_sample,
                tile.source_corpus_start_sample,
                tile.source_sample_count,
                tile.duration_class_samples,
                tile.decoded_sample_count,
                tile.container_byte_offset,
                tile.container_byte_length,
            )
            for tile in manifest.tiles
        ),
        dtype=torch.int64,
    ).unbind(1)
    valid_media = media_indices.ge(0) & media_indices.lt(len(media.records))
    match bool(valid_media.all()):
        case True:
            pass
        case False:
            raise ValueError("Opus donor tile names an absent source media row")
    expected_offsets = exclusive_prefix_offsets(byte_lengths)[:-1]
    _require_derivative_relation(
        "source_dataset_identity",
        manifest.source_dataset_identity == media.dataset.descriptor.identity,
    )
    _require_derivative_relation(
        "source_dataset_digest",
        manifest.source_dataset_digest == media.dataset.descriptor.digest,
    )
    _require_derivative_relation(
        "source_manifest_blob",
        manifest.source_manifest_blob == media.manifest_blob,
    )
    _require_derivative_relation(
        "source_pcm_blob",
        manifest.source_pcm_blob == media.corpus_blob,
    )
    _require_derivative_relation(
        "sample_rate",
        manifest.sample_rate == media.sample_rate,
    )
    _require_derivative_relation(
        "channel_count",
        manifest.channel_count == media.channel_count,
    )
    _require_derivative_relation(
        "packet_blob_sha256",
        manifest.packet_blob_sha256 == packet_descriptor.sha256,
    )
    _require_derivative_relation(
        "packet_blob_byte_length",
        manifest.packet_blob_byte_length == packet_descriptor.byte_length,
    )
    _require_derivative_relation(
        "container_byte_offsets",
        bool(byte_offsets.eq(expected_offsets).all()),
    )
    _require_derivative_relation(
        "container_byte_lengths",
        int(byte_lengths.sum()) == packet_descriptor.byte_length,
    )
    _require_derivative_relation(
        "source_artifact_ids",
        bool(
            artifact_ids.eq(
                media.artifact_ids.index_select(0, media_indices)
            ).all()
        ),
    )
    _require_derivative_relation(
        "source_corpus_starts",
        bool(
            corpus_starts.eq(
                media.media_sample_offsets.index_select(0, media_indices)
                + media_starts
            ).all()
        ),
    )
    _require_derivative_relation(
        "source_media_bounds",
        bool(
            (media_starts + sample_counts).le(
                media.media_sample_counts.index_select(0, media_indices)
            ).all()
        ),
    )
    _require_derivative_relation(
        "decoded_sample_counts",
        bool(sample_counts.eq(decoded_counts).all()),
    )
    _require_derivative_relation(
        "duration_class_samples",
        bool(sample_counts.eq(duration_classes).all()),
    )


def _index_opus_donor_manifest(
    manifest: AudioOpusDonorManifest,
) -> AudioOpusDonorIndex:
    """Validate and index the manifest's declared interval-rate product once."""

    catalog: list[AudioOpusDonorTile] = []
    catalog_positions_by_identity: dict[int, int] = {}
    record_positions_by_catalog: list[dict[int, int]] = []
    for record_position, tile in enumerate(manifest.tiles):
        match catalog_positions_by_identity.get(tile.tile_identity):
            case None:
                catalog_position = len(catalog)
                catalog_positions_by_identity[tile.tile_identity] = (
                    catalog_position
                )
                catalog.append(tile)
                record_positions_by_catalog.append({})
            case int() as catalog_position:
                _require_derivative_relation(
                    "tile_identity_source_relation",
                    tile[:7] == catalog[catalog_position][:7],
                )
        bitrate_records = record_positions_by_catalog[catalog_position]
        bitrate = tile.configured_bitrate_bits_per_second
        _require_derivative_relation(
            "unique_tile_identity_bitrate",
            bitrate not in bitrate_records,
        )
        bitrate_records[bitrate] = record_position

    configured_bitrates = tuple(sorted(record_positions_by_catalog[0]))
    _require_derivative_relation(
        "positive_configured_bitrates",
        bool(configured_bitrates) and configured_bitrates[0] > 0,
    )
    for bitrate_records in record_positions_by_catalog:
        _require_derivative_relation(
            "complete_tile_identity_bitrate_product",
            tuple(sorted(bitrate_records)) == configured_bitrates,
        )

    duration_catalog: dict[int, list[int]] = {}
    for catalog_position, tile in enumerate(catalog):
        duration_catalog.setdefault(tile.duration_class_samples, []).append(
            catalog_position
        )
    duration_samples = tuple(sorted(duration_catalog))
    duration_catalog_counts = torch.tensor(
        tuple(len(duration_catalog[duration]) for duration in duration_samples),
        dtype=torch.int64,
    )
    duration_catalog_offsets = exclusive_prefix_offsets(
        duration_catalog_counts
    )
    duration_catalog_positions = torch.tensor(
        tuple(
            catalog_position
            for duration in duration_samples
            for catalog_position in duration_catalog[duration]
        ),
        dtype=torch.int64,
    )
    rate_catalog_record_positions = torch.tensor(
        tuple(
            record_positions_by_catalog[catalog_position][bitrate]
            for bitrate in configured_bitrates
            for catalog_position in range(len(catalog))
        ),
        dtype=torch.int64,
    ).view(len(configured_bitrates), len(catalog))
    (
        catalog_tile_identities,
        catalog_source_media_indices,
        catalog_source_media_start_samples,
        catalog_source_corpus_start_samples,
        catalog_source_sample_counts,
    ) = torch.tensor(
        tuple(
            (
                tile.tile_identity,
                tile.source_media_index,
                tile.source_media_start_sample,
                tile.source_corpus_start_sample,
                tile.source_sample_count,
            )
            for tile in catalog
        ),
        dtype=torch.int64,
    ).unbind(1)
    sorted_tile_identities, tile_identity_catalog_positions = torch.sort(
        catalog_tile_identities
    )
    return AudioOpusDonorIndex(
        duration_samples=torch.tensor(duration_samples, dtype=torch.int64),
        duration_catalog_offsets=duration_catalog_offsets,
        duration_catalog_positions=duration_catalog_positions,
        catalog_tile_identities=catalog_tile_identities,
        sorted_tile_identities=sorted_tile_identities,
        tile_identity_catalog_positions=tile_identity_catalog_positions,
        catalog_source_media_indices=catalog_source_media_indices,
        catalog_source_media_start_samples=catalog_source_media_start_samples,
        catalog_source_corpus_start_samples=catalog_source_corpus_start_samples,
        catalog_source_sample_counts=catalog_source_sample_counts,
        configured_bitrates=torch.tensor(
            configured_bitrates, dtype=torch.int64
        ),
        rate_catalog_record_positions=rate_catalog_record_positions,
    )


def _exact_sorted_index_positions(
    indexed_values: torch.Tensor,
    query_values: torch.Tensor,
    *,
    relation: str,
) -> torch.Tensor:
    """Join CPU integer queries to one retained sorted manifest index."""

    positions = torch.searchsorted(indexed_values, query_values)
    within_index = positions.lt(indexed_values.shape[0])
    safe_positions = positions.clamp_max(indexed_values.shape[0] - 1)
    exact = within_index & indexed_values.index_select(
        0, safe_positions
    ).eq(query_values)
    match bool(exact.all()):
        case True:
            return positions
        case False:
            raise ValueError(f"configured {relation} is absent from donor index")


def open_audio_opus_donor_population(
    dataset_configuration: Mapping[str, object],
    media: AudioMediaPopulation,
    *,
    manifest_blob: str,
    packet_blob: str,
    discovery_configuration: DatasetDiscoveryConfig,
    decoder_timeout_seconds: float,
) -> AudioOpusDonorPopulation:
    """Open and validate one separately content-addressed donor dataset."""

    descriptor = content_addressed_dataset_descriptor_from_mapping(
        dataset_configuration
    )
    dataset = open_dataset_client(
        descriptor,
        discovery_configuration,
    )
    manifest = audio_opus_donor_manifest_from_mapping(
        literal_json_loads(read_dataset_blob(dataset, manifest_blob))
    )
    match packet_blob == manifest.packet_blob:
        case True:
            pass
        case False:
            raise ValueError("configured Opus packet blob differs from manifest")
    _validate_opus_donor_manifest(manifest, media, dataset)
    return AudioOpusDonorPopulation(
        dataset=dataset,
        manifest=manifest,
        index=_index_opus_donor_manifest(manifest),
        decoder_timeout_seconds=decoder_timeout_seconds,
    )


def select_audio_opus_source_schedule(
    population: AudioOpusDonorPopulation,
    sample_ids: Sequence[int] | torch.Tensor,
    *,
    duration_classes_seconds: tuple[int, ...],
    sampling_seed: int,
) -> AudioOpusDonorSourceSelection:
    """Select source intervals from catalog identities, independent of PDF."""

    identities = torch.as_tensor(sample_ids, dtype=torch.int64, device="cpu")
    durations = torch.tensor(
        tuple(
            seconds * population.manifest.sample_rate
            for seconds in duration_classes_seconds
        ),
        dtype=torch.int64,
    )
    configured_duration_positions = _exact_sorted_index_positions(
        population.index.duration_samples,
        durations,
        relation="audio duration",
    )
    duration_indices = unsigned_remainder(
        mix_uint64(identities ^ sampling_seed),
        torch.full_like(identities, durations.shape[0]),
    )
    selected_duration_positions = configured_duration_positions.index_select(
        0, duration_indices
    )
    selected_offsets = population.index.duration_catalog_offsets.index_select(
        0, selected_duration_positions
    )
    selected_counts = (
        population.index.duration_catalog_offsets.index_select(
            0, selected_duration_positions + 1
        )
        - selected_offsets
    )
    tile_stream = mix_uint64(identities ^ (sampling_seed + 2))
    catalog_positions = (
        population.index.duration_catalog_positions.index_select(
            0,
            selected_offsets
            + unsigned_remainder(tile_stream, selected_counts),
        )
    )
    return AudioOpusDonorSourceSelection(
        schedule=AudioClipSchedule(
            sample_ids=identities,
            duration_indices=duration_indices,
            duration_samples=(
                population.index.catalog_source_sample_counts.index_select(
                    0, catalog_positions
                )
            ),
            media_indices=(
                population.index.catalog_source_media_indices.index_select(
                    0, catalog_positions
                )
            ),
            media_start_samples=(
                population.index.catalog_source_media_start_samples.index_select(
                    0, catalog_positions
                )
            ),
            corpus_start_samples=(
                population.index.catalog_source_corpus_start_samples.index_select(
                    0, catalog_positions
                )
            ),
        ),
        tile_identities=population.index.catalog_tile_identities.index_select(
            0, catalog_positions
        ),
    )


def select_audio_opus_donor_tiles(
    population: AudioOpusDonorPopulation,
    source: AudioOpusDonorSourceSelection,
    *,
    configured_bitrates: tuple[int, ...],
) -> PackedAudioOpusDonorSelection:
    """Exact-join a planned source interval to its immutable donor ladder."""

    configured_bitrate_positions = _exact_sorted_index_positions(
        population.index.configured_bitrates,
        torch.tensor(configured_bitrates, dtype=torch.int64),
        relation="Opus bitrate",
    )
    identity_positions = _exact_sorted_index_positions(
        population.index.sorted_tile_identities,
        source.tile_identities,
        relation="Opus tile identity",
    )
    catalog_positions = (
        population.index.tile_identity_catalog_positions.index_select(
            0, identity_positions
        )
    )
    source_schedule = source.schedule
    document_count = source_schedule.sample_ids.shape[0]
    bitrate_count = len(configured_bitrates)
    record_positions = (
        population.index.rate_catalog_record_positions.index_select(
            0, configured_bitrate_positions
        )
        .index_select(1, catalog_positions)
        .reshape(-1)
    )
    return PackedAudioOpusDonorSelection(
        sample_ids=source_schedule.sample_ids,
        record_positions=record_positions,
        duration_indices=source_schedule.duration_indices,
        document_indices=torch.arange(
            document_count,
            dtype=torch.int64,
        ).repeat(bitrate_count),
        configured_bitrate_indices=torch.arange(
            bitrate_count,
            dtype=torch.int64,
        ).repeat_interleave(document_count),
    )


def audio_opus_donor_rate_selection(
    selection: PackedAudioOpusDonorSelection,
    rate_position: int,
) -> PackedAudioOpusDonorSelection:
    """Project one rate-major document cover without transcribing the product."""

    document_count = selection.sample_ids.shape[0]
    rows = slice(
        rate_position * document_count,
        (rate_position + 1) * document_count,
    )
    return selection._replace(
        record_positions=selection.record_positions[rows],
        document_indices=selection.document_indices[rows],
        configured_bitrate_indices=(
            selection.configured_bitrate_indices[rows]
        ),
    )


def _tiles_at_positions(
    population: AudioOpusDonorPopulation,
    record_positions: torch.Tensor,
) -> tuple[AudioOpusDonorTile, ...]:
    return tuple(
        population.manifest.tiles[int(position)]
        for position in record_positions
    )


def _decode_opus_tile(
    container: torch.Tensor,
    tile: AudioOpusDonorTile,
    manifest: AudioOpusDonorManifest,
    timeout_seconds: float,
) -> torch.Tensor:
    """Apply the manifest-declared decoder and verify its exact PCM digest."""

    executable = _require_ffmpeg_executable("Opus donor decode")
    command = ffmpeg_opus_decoder_command(
        executable,
        sample_rate=manifest.sample_rate,
        channel_count=manifest.channel_count,
        law=manifest.decoder_law,
    )
    container_view = cpu_tensor_byte_view(container)
    completed = _run_ffmpeg_pipe(
        command,
        bytes(container_view.view),
        timeout_seconds,
    )
    decoded = completed.stdout
    expected_bytes = (
        tile.decoded_sample_count
        * manifest.channel_count
        * torch.float32.itemsize
    )
    match (
        completed.returncode,
        len(decoded) == expected_bytes,
        bytes_sha256(decoded) == tile.decoded_f32le_sha256,
    ):
        case (0, True, True):
            values = torch.frombuffer(
                bytearray(decoded),
                dtype=torch.float32,
            ).reshape(tile.decoded_sample_count, manifest.channel_count)
            return values
        case _:
            raise RuntimeError(
                "Opus donor decode violates its declared sample-count/digest "
                f"authority for tile={tile.tile_identity}: "
                f"{completed.stderr.decode(errors='replace')}"
            )


def decode_audio_opus_donor_selection(
    population: AudioOpusDonorPopulation,
    selection: PackedAudioOpusDonorSelection,
    *,
    device: torch.device | str,
) -> PackedAudioClips:
    """Decode the selected K-by-D rate ladder as one ragged refit pack."""

    tiles = _tiles_at_positions(population, selection.record_positions)
    target = torch.device(device)
    containers = tuple(
        torch.empty(
            tile.container_byte_length,
            dtype=torch.uint8,
            pin_memory=target.type == "cuda",
        )
        for tile in tiles
    )
    ranges = tuple(
        DatasetByteRange(
            population.manifest.packet_blob,
            tile.container_byte_offset,
            tile.container_byte_length,
        )
        for tile in tiles
    )
    read_dataset_ranges(population.dataset, ranges, containers)
    for tile, container in zip(tiles, containers, strict=True):
        container_view = cpu_tensor_byte_view(container)
        match (
            bytes_sha256(bytes(container_view.view))
            == tile.container_sha256
        ):
            case True:
                pass
            case False:
                raise ValueError(
                    f"Opus tile range digest mismatch tile={tile.tile_identity}"
                )
    sample_counts = torch.tensor(
        tuple(tile.decoded_sample_count for tile in tiles),
        dtype=torch.int64,
    )
    offsets = exclusive_prefix_offsets(sample_counts)
    packed = torch.empty(
        int(offsets[-1]),
        population.manifest.channel_count,
        dtype=torch.float32,
        pin_memory=target.type == "cuda",
    )
    for document, (tile, container) in enumerate(
        zip(tiles, containers, strict=True)
    ):
        decoded = _decode_opus_tile(
            container,
            tile,
            population.manifest,
            population.decoder_timeout_seconds,
        )
        packed[offsets[document] : offsets[document + 1]].copy_(decoded)
    return PackedAudioClips(
        samples=PackedSampledFields(
            values=packed.to(
                device=target,
                non_blocking=target.type == "cuda",
            ),
            geometry=packed_sampled_field_geometry(
                sample_counts.to(device=target)[:, None],
                torch.full(
                    (sample_counts.shape[0],),
                    population.manifest.channel_count,
                    dtype=torch.int64,
                    device=target,
                ),
            ),
        ),
        sample_rate=population.manifest.sample_rate,
        sample_ids=selection.sample_ids.index_select(
            0,
            selection.document_indices,
        ).to(device=target),
        duration_indices=selection.duration_indices.index_select(
            0,
            selection.document_indices,
        ).to(device=target),
        media_indices=torch.tensor(
            tuple(tile.source_media_index for tile in tiles),
            dtype=torch.int64,
            device=target,
        ),
        media_start_samples=torch.tensor(
            tuple(tile.source_media_start_sample for tile in tiles),
            dtype=torch.int64,
            device=target,
        ),
        artifact_ids=torch.tensor(
            tuple(tile.source_artifact_id for tile in tiles),
            dtype=torch.int64,
            device=target,
        ),
    )


class AudioOpusDonorBuildConfig(NamedTuple):
    dataset_identity: str
    duration_classes_seconds: tuple[int, ...]
    source_intervals_per_duration: int
    configured_bitrates_bits_per_second: tuple[int, ...]
    application: str
    vbr_mode: str
    frame_duration_milliseconds: int
    compression_level: int
    ffmpeg_timeout_seconds: float
    maximum_pcm_bytes: int
    maximum_packet_bytes: int


class _AudioOpusSourceInterval(NamedTuple):
    media_index: int
    media_start_sample: int


def _one_tile_schedule(
    population: AudioMediaPopulation,
    *,
    tile_identity: int,
    duration_index: int,
    media_index: int,
    media_start_sample: int,
    sample_count: int,
) -> AudioClipSchedule:
    return AudioClipSchedule(
        sample_ids=torch.tensor((tile_identity,), dtype=torch.int64),
        duration_indices=torch.tensor((duration_index,), dtype=torch.int64),
        duration_samples=torch.tensor((sample_count,), dtype=torch.int64),
        media_indices=torch.tensor((media_index,), dtype=torch.int64),
        media_start_samples=torch.tensor(
            (media_start_sample,),
            dtype=torch.int64,
        ),
        corpus_start_samples=torch.tensor(
            (
                int(population.media_sample_offsets[media_index])
                + media_start_sample,
            ),
            dtype=torch.int64,
        ),
    )


def _stratified_source_intervals(
    population: AudioMediaPopulation,
    *,
    sample_count: int,
    interval_count: int,
) -> tuple[_AudioOpusSourceInterval, ...]:
    """Choose deterministic stratum midpoints from every valid corpus start."""

    if interval_count <= 0:
        raise ValueError("source intervals per duration must be a positive finite count")

    def _midpoints(total: torch.Tensor) -> torch.Tensor:
        total_valid = int(total)
        if total_valid < interval_count:
            raise ValueError(
                "source intervals per duration exceeds the number of distinct "
                f"valid starts for {sample_count} samples: requested "
                f"{interval_count}, available {total_valid}"
            )
        return (
            (2 * torch.arange(interval_count, dtype=torch.int64) + 1)
            * total_valid
            // (2 * interval_count)
        )

    media_indices, start_samples = resolve_audio_population_starts(
        population, sample_count, position_fn=_midpoints
    )
    return tuple(
        _AudioOpusSourceInterval(int(media_index), int(start_sample))
        for media_index, start_sample in zip(
            media_indices.tolist(),
            start_samples.tolist(),
            strict=True,
        )
    )


def build_audio_opus_donor_population(
    population: AudioMediaPopulation,
    output_directory: str | Path,
    config: AudioOpusDonorBuildConfig,
) -> PublishedDatasetReplica:
    """Stream, encode, verify, and publish one fresh donor replica directory."""

    directory = Path(output_directory)
    match directory.exists():
        case True:
            raise FileExistsError(
                f"Opus donor output directory already exists: {directory}"
            )
        case False:
            directory.mkdir(parents=True)
    runtime = inspect_ffmpeg_libopus_runtime(
        application=config.application,
        vbr_mode=config.vbr_mode,
        frame_duration_milliseconds=config.frame_duration_milliseconds,
        compression_level=config.compression_level,
    )
    decoder_law = FFmpegOpusDecoderLaw(
        AUDIO_MEDIA_SCALAR_FORMAT,
        "source_order",
    )
    packet_path = directory / OPUS_DONOR_PACKET_BLOB
    packet_digest = hashlib.sha256()
    packet_byte_offset = 0
    tile_identity = 0
    records: list[AudioOpusDonorTile] = []
    with atomic_binary_publication(packet_path) as packets:
        for duration_index, duration_seconds in enumerate(
            config.duration_classes_seconds
        ):
            sample_count = duration_seconds * population.sample_rate
            pcm_byte_count = (
                sample_count
                * population.channel_count
                * torch.float32.itemsize
            )
            match pcm_byte_count <= config.maximum_pcm_bytes:
                case True:
                    pass
                case False:
                    raise ValueError(
                        "configured Opus tile exceeds the declared PCM buffer"
                    )
            source_intervals = _stratified_source_intervals(
                population,
                sample_count=sample_count,
                interval_count=config.source_intervals_per_duration,
            )
            for source_interval in source_intervals:
                media_index = source_interval.media_index
                media_start = source_interval.media_start_sample
                media = population.records[media_index]
                schedule = _one_tile_schedule(
                    population,
                    tile_identity=tile_identity,
                    duration_index=duration_index,
                    media_index=media_index,
                    media_start_sample=media_start,
                    sample_count=sample_count,
                )
                clips = pack_audio_clips(
                    population,
                    schedule,
                    device="cpu",
                )
                pcm_values = clips.samples.values.contiguous()
                pcm_view = cpu_tensor_byte_view(pcm_values)
                pcm = bytes(pcm_view.view)
                for bitrate in config.configured_bitrates_bits_per_second:
                    encoded = _ffmpeg_filter(
                        ffmpeg_libopus_encoder_command(
                            runtime.executable,
                            sample_rate=population.sample_rate,
                            channel_count=population.channel_count,
                            configured_bitrate_bits_per_second=bitrate,
                            law=runtime.encoder_law,
                        ),
                        pcm,
                        config.ffmpeg_timeout_seconds,
                    )
                    match len(encoded) <= config.maximum_packet_bytes:
                        case True:
                            pass
                        case False:
                            raise ValueError(
                                "encoded Opus tile exceeds declared packet "
                                "buffer"
                            )
                    decoded = _ffmpeg_filter(
                        ffmpeg_opus_decoder_command(
                            runtime.executable,
                            sample_rate=population.sample_rate,
                            channel_count=population.channel_count,
                            law=decoder_law,
                        ),
                        encoded,
                        config.ffmpeg_timeout_seconds,
                    )
                    decoded_sample_count = len(decoded) // (
                        population.channel_count * torch.float32.itemsize
                    )
                    match (
                        len(decoded)
                        == decoded_sample_count
                        * population.channel_count
                        * torch.float32.itemsize,
                        decoded_sample_count == sample_count,
                    ):
                        case (True, True):
                            pass
                        case _:
                            raise ValueError(
                                "Opus roundtrip did not preserve the exact "
                                "tile sample relation"
                            )
                    packets.write(encoded)
                    packet_digest.update(encoded)
                    records.append(
                        AudioOpusDonorTile(
                            tile_identity=tile_identity,
                            source_artifact_id=media.artifact_id,
                            source_media_index=media_index,
                            source_media_start_sample=media_start,
                            source_corpus_start_sample=(
                                media.corpus_sample_offset + media_start
                            ),
                            source_sample_count=sample_count,
                            duration_class_samples=sample_count,
                            configured_bitrate_bits_per_second=bitrate,
                            container_byte_offset=packet_byte_offset,
                            container_byte_length=len(encoded),
                            container_sha256=bytes_sha256(encoded),
                            decoded_sample_count=decoded_sample_count,
                            decoded_f32le_sha256=bytes_sha256(decoded),
                        )
                    )
                    packet_byte_offset += len(encoded)
                tile_identity += 1
    match len(records):
        case 0:
            raise ValueError("configured donor construction produced no tiles")
        case _:
            pass
    packet_sha256 = packet_digest.hexdigest()
    manifest = AudioOpusDonorManifest(
        source_dataset_identity=population.dataset.descriptor.identity,
        source_dataset_digest=population.dataset.descriptor.digest,
        source_manifest_blob=population.manifest_blob,
        source_pcm_blob=population.corpus_blob,
        packet_blob=OPUS_DONOR_PACKET_BLOB,
        packet_blob_sha256=packet_sha256,
        packet_blob_byte_length=packet_byte_offset,
        sample_rate=population.sample_rate,
        channel_count=population.channel_count,
        encoder_law=runtime.encoder_law,
        decoder_law=decoder_law,
        tiles=tuple(records),
    )
    manifest_bytes = (
        json.dumps(
            audio_opus_donor_manifest_mapping(manifest),
            indent=2,
        )
        + "\n"
    ).encode()
    manifest_path = directory / OPUS_DONOR_MANIFEST_BLOB
    write_bytes_atomic(manifest_path, manifest_bytes)
    descriptor = make_dataset_descriptor(
        config.dataset_identity,
        (
            DatasetBlobDescriptor(
                OPUS_DONOR_MANIFEST_BLOB,
                bytes_sha256(manifest_bytes),
                len(manifest_bytes),
            ),
            DatasetBlobDescriptor(
                OPUS_DONOR_PACKET_BLOB,
                packet_sha256,
                packet_byte_offset,
            ),
        ),
    )
    return publish_dataset_descriptor(
        directory,
        descriptor,
        filename=OPUS_DONOR_DESCRIPTOR_FILE,
    )


def transcode_opus_perceptual_reference_pcm(
    raw_or_path: bytes | Path,
    *,
    executable: str = "ffmpeg",
    sample_rate: int = 24000,
    channel_count: int = 1,
    bitrate_bps: int = 24000,
    ext: str = "",
    seek_s: float = 0.0,
    max_duration_s: float = 0.0,
) -> tuple[torch.Tensor, int] | None:
    """Transcode audio through perceptual libopus (>95% compression reference) and decode to reference int16 PCM."""

    sr = max(8000, int(sample_rate))
    nch = max(1, min(2, int(channel_count)))
    br = max(6000, int(bitrate_bps))
    in_arg = str(raw_or_path) if isinstance(raw_or_path, Path) else "pipe:0"
    payload = None if isinstance(raw_or_path, Path) else bytes(raw_or_path)
    if payload is not None and not payload:
        return None
    pre = [executable, "-nostdin", "-loglevel", "error", "-threads", "1"]
    if seek_s > 0.0:
        pre.extend(["-ss", f"{seek_s:.3f}"])
    dur_args = ["-t", f"{max_duration_s:.3f}"] if max_duration_s > 0.0 else []
    fmt_in = ["-f", ext] if (payload is not None and ext in ("mp3", "wav", "ogg", "flac", "aac")) else []
    enc_tail = [
        "-i", in_arg, *dur_args, "-vn", "-sn", "-ac", str(nch), "-ar", str(sr),
        "-c:a", "libopus", "-b:a", str(br), "-vbr", "on", "-compression_level", "5",
        "-frame_duration", "20", "-application", "audio", "-f", "ogg", "pipe:1",
    ]
    enc = subprocess.run(
        [*pre, *fmt_in, *enc_tail],
        input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120, check=False,
    )
    if (enc.returncode != 0 or not enc.stdout) and fmt_in:
        enc = subprocess.run(
            [*pre, *enc_tail],
            input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120, check=False,
        )
    if enc.returncode != 0 or not enc.stdout:
        return None
    opus_b = enc.stdout
    dec = subprocess.run(
        [
            executable, "-nostdin", "-loglevel", "error", "-threads", "1", "-c:a", "libopus", "-f", "ogg",
            "-i", "pipe:0", "-vn", "-sn", "-ac", str(nch), "-ar", str(sr), "-f", "s16le", "pipe:1",
        ],
        input=opus_b, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120, check=False,
    )
    usable = (len(dec.stdout) // (2 * nch)) * (2 * nch)
    if dec.returncode != 0 or usable == 0:
        return None
    pcm = torch.frombuffer(bytearray(dec.stdout[:usable]), dtype=torch.int16).reshape(-1, nch)
    return pcm, len(opus_b)


__all__ = [
    "AUDIO_OPUS_DONOR_MANIFEST_FORMAT",
    "AudioOpusDonorBuildConfig",
    "AudioOpusDonorIndex",
    "AudioOpusDonorManifest",
    "AudioOpusDonorPopulation",
    "AudioOpusDonorSourceSelection",
    "AudioOpusDonorTile",
    "FFmpegLibopusEncoderLaw",
    "FFmpegOpusDecoderLaw",
    "FFmpegRuntime",
    "OPUS_DONOR_DESCRIPTOR_FILE",
    "OPUS_DONOR_MANIFEST_BLOB",
    "OPUS_DONOR_PACKET_BLOB",
    "PackedAudioOpusDonorSelection",
    "audio_opus_donor_rate_selection",
    "audio_opus_donor_manifest_mapping",
    "audio_opus_donor_manifest_from_mapping",
    "build_audio_opus_donor_population",
    "decode_audio_opus_donor_selection",
    "ffmpeg_libopus_encoder_command",
    "ffmpeg_opus_decoder_command",
    "inspect_ffmpeg_libopus_runtime",
    "open_audio_opus_donor_population",
    "select_audio_opus_donor_tiles",
    "select_audio_opus_source_schedule",
    "transcode_opus_perceptual_reference_pcm",
]
