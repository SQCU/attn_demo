"""Build immutable multi-rate Opus evidence from a served PCM population."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import NamedTuple

import torch

from .audio_media import AudioClipSchedule, AudioMediaPopulation, pack_audio_clips
from .audio_opus_donor import (
    AudioOpusDonorManifest,
    AudioOpusDonorTile,
    FFmpegOpusDecoderLaw,
    audio_opus_donor_manifest_mapping,
    ffmpeg_libopus_encoder_command,
    ffmpeg_opus_decoder_command,
    inspect_ffmpeg_libopus_runtime,
)
from .dataset_service import (
    DatasetBlobDescriptor,
    DatasetDescriptor,
    cpu_tensor_byte_view,
    dataset_descriptor_mapping,
    make_dataset_descriptor,
)


OPUS_DONOR_MANIFEST_BLOB = "opus_donor_manifest.json"
OPUS_DONOR_PACKET_BLOB = "opus_donor_packets.bin"
OPUS_DONOR_DESCRIPTOR_FILE = "dataset_descriptor.json"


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


class BuiltAudioOpusDonorArtifact(NamedTuple):
    directory: Path
    manifest_path: Path
    packet_path: Path
    descriptor_path: Path
    descriptor: DatasetDescriptor


class _AudioOpusSourceInterval(NamedTuple):
    media_index: int
    media_start_sample: int


def _ffmpeg_filter(
    command: tuple[str, ...],
    payload: bytes,
    timeout_seconds: float,
) -> bytes:
    completed = subprocess.run(
        command,
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_seconds,
        check=False,
    )
    match completed.returncode:
        case 0:
            return completed.stdout
        case _:
            raise RuntimeError(
                "ffmpeg donor construction failed: "
                f"{completed.stderr.decode(errors='replace')}"
            )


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


def _source_interval_at_population_ordinal(
    valid_start_counts: tuple[int, ...],
    population_ordinal: int,
) -> _AudioOpusSourceInterval:
    prior_start_count = 0
    for media_index, valid_start_count in enumerate(valid_start_counts):
        next_start_count = prior_start_count + valid_start_count
        match population_ordinal < next_start_count:
            case True:
                return _AudioOpusSourceInterval(
                    media_index,
                    population_ordinal - prior_start_count,
                )
            case False:
                prior_start_count = next_start_count
    raise ValueError("source interval ordinal exceeds the valid-start population")


def _stratified_source_intervals(
    population: AudioMediaPopulation,
    *,
    sample_count: int,
    interval_count: int,
) -> tuple[_AudioOpusSourceInterval, ...]:
    """Choose deterministic stratum midpoints from every valid corpus start."""

    match interval_count > 0:
        case True:
            pass
        case False:
            raise ValueError(
                "source intervals per duration must be a positive finite count"
            )
    valid_start_counts = tuple(
        max(media.sample_count - sample_count + 1, 0)
        for media in population.records
    )
    total_valid_start_count = sum(valid_start_counts)
    match total_valid_start_count >= interval_count:
        case True:
            pass
        case False:
            raise ValueError(
                "source intervals per duration exceeds the number of distinct "
                f"valid starts for {sample_count} samples: requested "
                f"{interval_count}, available {total_valid_start_count}"
            )
    return tuple(
        _source_interval_at_population_ordinal(
            valid_start_counts,
            (
                (2 * interval_ordinal + 1)
                * total_valid_start_count
                // (2 * interval_count)
            ),
        )
        for interval_ordinal in range(interval_count)
    )


def build_audio_opus_donor_population(
    population: AudioMediaPopulation,
    output_directory: str | Path,
    config: AudioOpusDonorBuildConfig,
) -> BuiltAudioOpusDonorArtifact:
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
        "float32_le_interleaved",
        "source_order",
    )
    packet_path = directory / OPUS_DONOR_PACKET_BLOB
    packet_digest = hashlib.sha256()
    packet_byte_offset = 0
    tile_identity = 0
    records: list[AudioOpusDonorTile] = []
    with packet_path.open("xb") as packets:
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
                            container_sha256=hashlib.sha256(encoded).hexdigest(),
                            decoded_sample_count=decoded_sample_count,
                            decoded_f32le_sha256=hashlib.sha256(decoded).hexdigest(),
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
        json.dumps(audio_opus_donor_manifest_mapping(manifest), indent=2)
        + "\n"
    ).encode()
    manifest_path = directory / OPUS_DONOR_MANIFEST_BLOB
    with manifest_path.open("xb") as destination:
        destination.write(manifest_bytes)
    descriptor = make_dataset_descriptor(
        config.dataset_identity,
        (
            DatasetBlobDescriptor(
                OPUS_DONOR_MANIFEST_BLOB,
                hashlib.sha256(manifest_bytes).hexdigest(),
                len(manifest_bytes),
            ),
            DatasetBlobDescriptor(
                OPUS_DONOR_PACKET_BLOB,
                packet_sha256,
                packet_byte_offset,
            ),
        ),
    )
    descriptor_path = directory / OPUS_DONOR_DESCRIPTOR_FILE
    with descriptor_path.open("x") as destination:
        json.dump(dataset_descriptor_mapping(descriptor), destination, indent=2)
        destination.write("\n")
    return BuiltAudioOpusDonorArtifact(
        directory,
        manifest_path,
        packet_path,
        descriptor_path,
        descriptor,
    )


__all__ = [
    "AudioOpusDonorBuildConfig",
    "BuiltAudioOpusDonorArtifact",
    "OPUS_DONOR_DESCRIPTOR_FILE",
    "OPUS_DONOR_MANIFEST_BLOB",
    "OPUS_DONOR_PACKET_BLOB",
    "build_audio_opus_donor_population",
]
