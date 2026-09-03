"""Immutable Opus allocation evidence over exact authored audio intervals.

Compressed containers exist only at the dataset transport boundary.  The
source decodes each selected range back to its declared PCM relation before
the unchanged chirplet analysis; neither bytes nor an Opus tag cross the
coefficient/model boundary.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import shutil
import subprocess
from typing import NamedTuple, TypeVar

import torch

from src.artifact_publication import file_sha256
from src.literal_json import literal_json_loads

from .audio_media import (
    AudioClipSchedule,
    AudioMediaPopulation,
    PackedAudioClips,
)
from .header import (
    PackedSampledFields,
    exclusive_prefix_offsets,
    mix_uint64,
    packed_sampled_field_geometry,
    unsigned_remainder,
)
from .dataset_service import (
    DatasetByteRange,
    DatasetClient,
    DatasetDiscoveryConfig,
    content_addressed_dataset_descriptor_from_mapping,
    cpu_tensor_byte_view,
    open_dataset_client,
    read_dataset_blob,
    read_dataset_ranges,
)


AUDIO_OPUS_DONOR_MANIFEST_FORMAT = "audio_opus_rate_donor_v1"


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


_NamedProduct = TypeVar("_NamedProduct")


def _named_product_from_exact_mapping(
    product_type: type[_NamedProduct],
    values: Mapping[str, object],
) -> _NamedProduct:
    """Construct one validated immutable product without field transcription."""

    fields = getattr(product_type, "_fields")
    expected = set(fields)
    match "case" in values:
        case True:
            expected.add("case")
        case False:
            pass
    match set(values) == expected:
        case True:
            pass
        case False:
            raise TypeError(
                f"{product_type.__name__} fields differ from its exact schema: "
                f"{tuple(values)!r}"
            )
    return product_type(*(values[field] for field in fields))


def _named_product_json_mapping(
    product: tuple[object, ...],
) -> dict[str, object]:
    """Serialize a product only at the manifest's JSON publication boundary."""

    return product._asdict()


def inspect_ffmpeg_libopus_runtime(
    *,
    application: str,
    vbr_mode: str,
    frame_duration_milliseconds: int,
    compression_level: int,
) -> FFmpegRuntime:
    """Capture exact encoder runtime evidence for artifact construction."""

    executable = shutil.which("ffmpeg")
    match executable:
        case str() as resolved:
            pass
        case _:
            raise RuntimeError("ffmpeg is unavailable for Opus donor export")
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
                    ffmpeg_version_output_sha256=hashlib.sha256(
                        version.stdout
                    ).hexdigest(),
                    ffmpeg_libopus_help_sha256=hashlib.sha256(
                        encoder_help.stdout
                    ).hexdigest(),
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
            output_scalar_format="float32_le_interleaved",
            channel_order="source_order",
        ):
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


def _encoder_law_from_mapping(
    values: Mapping[str, object],
) -> FFmpegLibopusEncoderLaw:
    match values:
        case {
            "case": "ffmpeg_libopus_ogg_v1",
            "ffmpeg_executable_sha256": str(),
            "ffmpeg_version_output_sha256": str(),
            "ffmpeg_libopus_help_sha256": str(),
            "application": str(),
            "vbr_mode": str(),
            "frame_duration_milliseconds": int() as frame_duration,
            "compression_level": int() as compression_level,
        } if (
            type(frame_duration) is int
            and type(compression_level) is int
        ):
            return _named_product_from_exact_mapping(
                FFmpegLibopusEncoderLaw,
                values,
            )
        case unsupported:
            raise TypeError(f"unsupported Opus encoder law {unsupported!r}")


def _decoder_law_from_mapping(
    values: Mapping[str, object],
) -> FFmpegOpusDecoderLaw:
    match values:
        case {
            "case": "ffmpeg_ogg_opus_to_f32le_v1",
            "output_scalar_format": "float32_le_interleaved",
            "channel_order": "source_order",
        }:
            return _named_product_from_exact_mapping(
                FFmpegOpusDecoderLaw,
                values,
            )
        case unsupported:
            raise TypeError(f"unsupported Opus decoder law {unsupported!r}")


def _tile_from_mapping(values: Mapping[str, object]) -> AudioOpusDonorTile:
    match values:
        case {
            "tile_identity": int(),
            "source_artifact_id": int(),
            "source_media_index": int(),
            "source_media_start_sample": int(),
            "source_corpus_start_sample": int(),
            "source_sample_count": int(),
            "duration_class_samples": int(),
            "configured_bitrate_bits_per_second": int(),
            "container_byte_offset": int(),
            "container_byte_length": int(),
            "container_sha256": str(),
            "decoded_sample_count": int(),
            "decoded_f32le_sha256": str(),
        } if all(
            type(values[field]) is int
            for field in (
                "tile_identity",
                "source_artifact_id",
                "source_media_index",
                "source_media_start_sample",
                "source_corpus_start_sample",
                "source_sample_count",
                "duration_class_samples",
                "configured_bitrate_bits_per_second",
                "container_byte_offset",
                "container_byte_length",
                "decoded_sample_count",
            )
        ):
            return _named_product_from_exact_mapping(
                AudioOpusDonorTile,
                values,
            )
        case unsupported:
            raise TypeError(f"unsupported Opus donor tile {unsupported!r}")


def audio_opus_donor_manifest_from_mapping(
    values: Mapping[str, object],
) -> AudioOpusDonorManifest:
    """Parse one exact source-linked immutable donor manifest."""

    match values:
        case {
            "format": "audio_opus_rate_donor_v1",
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
            **_named_product_json_mapping(manifest.encoder_law),
        },
        "decoder_law": {
            "case": "ffmpeg_ogg_opus_to_f32le_v1",
            **_named_product_json_mapping(manifest.decoder_law),
        },
        "tiles": [
            _named_product_json_mapping(tile) for tile in manifest.tiles
        ],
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
    packet_descriptor = {
        blob.name: blob for blob in donor.descriptor.blobs
    }[manifest.packet_blob]
    media_indices = torch.tensor(
        tuple(tile.source_media_index for tile in manifest.tiles),
        dtype=torch.int64,
    )
    match media_indices.shape[0]:
        case 0:
            raise ValueError("Opus donor manifest contains no tiles")
        case _:
            pass
    valid_media = media_indices.ge(0) & media_indices.lt(len(media.records))
    match bool(valid_media.all()):
        case True:
            pass
        case False:
            raise ValueError("Opus donor tile names an absent source media row")
    artifact_ids = torch.tensor(
        tuple(tile.source_artifact_id for tile in manifest.tiles),
        dtype=torch.int64,
    )
    media_starts = torch.tensor(
        tuple(tile.source_media_start_sample for tile in manifest.tiles),
        dtype=torch.int64,
    )
    corpus_starts = torch.tensor(
        tuple(tile.source_corpus_start_sample for tile in manifest.tiles),
        dtype=torch.int64,
    )
    sample_counts = torch.tensor(
        tuple(tile.source_sample_count for tile in manifest.tiles),
        dtype=torch.int64,
    )
    decoded_counts = torch.tensor(
        tuple(tile.decoded_sample_count for tile in manifest.tiles),
        dtype=torch.int64,
    )
    byte_offsets = torch.tensor(
        tuple(tile.container_byte_offset for tile in manifest.tiles),
        dtype=torch.int64,
    )
    byte_lengths = torch.tensor(
        tuple(tile.container_byte_length for tile in manifest.tiles),
        dtype=torch.int64,
    )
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
        bool(
            sample_counts.eq(
                torch.tensor(
                    tuple(
                        tile.duration_class_samples
                        for tile in manifest.tiles
                    ),
                    dtype=torch.int64,
                )
            ).all()
        ),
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
    catalog_tile_identities = torch.tensor(
        tuple(tile.tile_identity for tile in catalog), dtype=torch.int64
    )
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
        catalog_source_media_indices=torch.tensor(
            tuple(tile.source_media_index for tile in catalog),
            dtype=torch.int64,
        ),
        catalog_source_media_start_samples=torch.tensor(
            tuple(tile.source_media_start_sample for tile in catalog),
            dtype=torch.int64,
        ),
        catalog_source_corpus_start_samples=torch.tensor(
            tuple(tile.source_corpus_start_sample for tile in catalog),
            dtype=torch.int64,
        ),
        catalog_source_sample_counts=torch.tensor(
            tuple(tile.source_sample_count for tile in catalog),
            dtype=torch.int64,
        ),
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

    command = ffmpeg_opus_decoder_command(
        "ffmpeg",
        sample_rate=manifest.sample_rate,
        channel_count=manifest.channel_count,
        law=manifest.decoder_law,
    )
    container_view = cpu_tensor_byte_view(container)
    completed = subprocess.run(
        command,
        input=bytes(container_view.view),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_seconds,
        check=False,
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
        hashlib.sha256(decoded).hexdigest() == tile.decoded_f32le_sha256,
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
            hashlib.sha256(bytes(container_view.view)).hexdigest()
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


__all__ = [
    "AUDIO_OPUS_DONOR_MANIFEST_FORMAT",
    "AudioOpusDonorIndex",
    "AudioOpusDonorManifest",
    "AudioOpusDonorPopulation",
    "AudioOpusDonorSourceSelection",
    "AudioOpusDonorTile",
    "FFmpegLibopusEncoderLaw",
    "FFmpegOpusDecoderLaw",
    "FFmpegRuntime",
    "PackedAudioOpusDonorSelection",
    "audio_opus_donor_rate_selection",
    "audio_opus_donor_manifest_mapping",
    "audio_opus_donor_manifest_from_mapping",
    "decode_audio_opus_donor_selection",
    "ffmpeg_libopus_encoder_command",
    "ffmpeg_opus_decoder_command",
    "inspect_ffmpeg_libopus_runtime",
    "open_audio_opus_donor_population",
    "select_audio_opus_donor_tiles",
    "select_audio_opus_source_schedule",
]
