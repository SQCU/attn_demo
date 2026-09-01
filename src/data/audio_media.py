"""Authored audio populations and start-time-uniform clip schedules."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import NamedTuple

import torch

from .header import (
    ImmutableSourceIntervalIdentity,
    PackedSampledFieldGeometry,
    PackedSampledFields,
    canonical_immutable_tensor_product_sha256,
    exclusive_prefix_offsets,
    mix_uint64,
    unsigned_remainder,
)
from .dataset_service import (
    DatasetByteRange,
    DatasetClient,
    dataset_discovery_config_from_mapping,
    dataset_descriptor_from_mapping,
    open_dataset_client,
    read_dataset_blob,
    read_dataset_ranges,
)


class AudioMediaRecord(NamedTuple):
    artifact_id: int
    source_path: str
    stream_index: int
    corpus_sample_offset: int
    sample_count: int


class AudioMediaPopulation(NamedTuple):
    records: tuple[AudioMediaRecord, ...]
    dataset: DatasetClient
    manifest_blob: str
    corpus_blob: str
    sample_rate: int
    channel_count: int
    corpus_sample_count: int
    media_sample_offsets: torch.Tensor
    media_sample_counts: torch.Tensor
    artifact_ids: torch.Tensor


class AudioClipSchedule(NamedTuple):
    sample_ids: torch.Tensor
    duration_indices: torch.Tensor
    duration_samples: torch.Tensor
    media_indices: torch.Tensor
    media_start_samples: torch.Tensor
    corpus_start_samples: torch.Tensor


class PackedAudioClips(NamedTuple):
    samples: PackedSampledFields
    sample_rate: int
    sample_ids: torch.Tensor
    duration_indices: torch.Tensor
    media_indices: torch.Tensor
    media_start_samples: torch.Tensor
    artifact_ids: torch.Tensor


class PackedAudioSampleRows(NamedTuple):
    """Unique source sample values plus request-order alignment positions."""

    values: torch.Tensor
    request_positions: torch.Tensor


def audio_clip_schedule_geometry(
    population: AudioMediaPopulation,
    schedule: AudioClipSchedule,
    *,
    device: torch.device | str,
) -> PackedSampledFieldGeometry:
    """Materialize value-free ragged geometry from one immutable schedule."""

    counts = schedule.duration_samples
    return PackedSampledFieldGeometry(
        document_offsets=exclusive_prefix_offsets(counts).to(device=device),
        domain_extents=counts.to(device=device)[:, None],
        runtime_scalar_counts=torch.full(
            (counts.shape[0],),
            population.channel_count,
            dtype=torch.int64,
            device=device,
        ),
    )


def immutable_audio_source_intervals(
    population: AudioMediaPopulation,
    schedule: AudioClipSchedule,
) -> tuple[ImmutableSourceIntervalIdentity, ...]:
    """Bind scheduled PCM intervals to the existing immutable identity type.

    The interval digest covers the content-addressed blob and exact byte range,
    plus the authored-media coordinates that selected it.  It deliberately
    carries no live ``DatasetClient`` or tensor-object identity.  The same
    product can therefore bind a later value-free coefficient plan before any
    PCM range is read.
    """

    corpus = next(
        blob
        for blob in population.dataset.descriptor.blobs
        if blob.name == population.corpus_blob
    )
    scalar_bytes = population.channel_count * torch.float32.itemsize
    return tuple(
        ImmutableSourceIntervalIdentity(
            dataset_identity=population.dataset.descriptor.identity,
            dataset_digest=population.dataset.descriptor.digest,
            source_identity=int(schedule.sample_ids[document]),
            interval_identity=canonical_immutable_tensor_product_sha256(
                (
                    "audio_pcm_interval_v1",
                    (
                        "artifact_id",
                        int(
                            population.artifact_ids[
                                schedule.media_indices[document]
                            ]
                        ),
                    ),
                    ("blob", population.corpus_blob),
                    ("blob_sha256", corpus.sha256),
                    (
                        "byte_length",
                        int(schedule.duration_samples[document])
                        * scalar_bytes,
                    ),
                    (
                        "byte_offset",
                        int(schedule.corpus_start_samples[document])
                        * scalar_bytes,
                    ),
                    ("channel_count", population.channel_count),
                    (
                        "media_index",
                        int(schedule.media_indices[document]),
                    ),
                    (
                        "media_start_sample",
                        int(schedule.media_start_samples[document]),
                    ),
                    (
                        "sample_count",
                        int(schedule.duration_samples[document]),
                    ),
                    ("sample_rate", population.sample_rate),
                )
            ),
        )
        for document in range(schedule.sample_ids.shape[0])
    )


def load_audio_media_population(
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
) -> AudioMediaPopulation:
    """Resolve one normalized audio population from any fabric replica."""

    match dataset_configuration:
        case {
            "case": "content_addressed_blobs_v1",
            "descriptor": Mapping() as descriptor_values,
        }:
            descriptor = dataset_descriptor_from_mapping(descriptor_values)
        case values:
            raise TypeError(f"unsupported audio dataset configuration {values!r}")
    match source_configuration:
        case {
            "case": "audio_chirplet_codec_rate_authority_v1",
            "manifest_blob": str() as manifest_blob,
            "discovery": Mapping() as discovery,
        }:
            pass
        case values:
            raise TypeError(f"unsupported audio source configuration {values!r}")
    dataset = open_dataset_client(
        descriptor,
        dataset_discovery_config_from_mapping(discovery),
    )
    manifest = json.loads(
        read_dataset_blob(dataset, manifest_blob)
    )
    match (manifest["format"], manifest["scalar_format"]):
        case ("audio_media_population_v1", "float32_le_interleaved"):
            pass
        case values:
            raise ValueError(f"unsupported audio population representation {values!r}")
    records = tuple(
        AudioMediaRecord(
            artifact_id=int(item["artifact_id"]),
            source_path=str(item["source_path"]),
            stream_index=int(item["stream_index"]),
            corpus_sample_offset=int(item["corpus_sample_offset"]),
            sample_count=int(item["sample_count"]),
        )
        for item in manifest["media"]
    )
    return AudioMediaPopulation(
        records=records,
        dataset=dataset,
        manifest_blob=manifest_blob,
        corpus_blob=str(manifest["corpus"]),
        sample_rate=int(manifest["sample_rate"]),
        channel_count=int(manifest["channel_count"]),
        corpus_sample_count=int(manifest["corpus_sample_count"]),
        media_sample_offsets=torch.tensor(
            tuple(item.corpus_sample_offset for item in records),
            dtype=torch.int64,
        ),
        media_sample_counts=torch.tensor(
            tuple(item.sample_count for item in records),
            dtype=torch.int64,
        ),
        artifact_ids=torch.tensor(
            tuple(item.artifact_id for item in records),
            dtype=torch.int64,
        ),
    )


def compile_uniform_audio_clip_schedule(
    sample_ids: torch.Tensor,
    population: AudioMediaPopulation,
    *,
    durations_seconds: tuple[int, ...],
    sampling_seed: int,
) -> AudioClipSchedule:
    """Map identities uniformly over duration class and valid start time.

    Each duration class is selected uniformly.  Within that class every
    admissible start sample across the complete authored media population has
    equal mass; media are consequently weighted by their number of valid
    starts rather than selected uniformly by file.
    """

    match (sample_ids.device.type, sample_ids.dtype):
        case ("cpu", torch.int64):
            pass
        case values:
            raise TypeError(f"audio schedules consume CPU int64 identities, got {values!r}")
    flat = sample_ids.reshape(-1)
    durations = torch.tensor(
        tuple(
            int(seconds) * population.sample_rate
            for seconds in durations_seconds
        ),
        dtype=torch.int64,
    )
    duration_indices = unsigned_remainder(
        mix_uint64(flat ^ sampling_seed),
        torch.full_like(flat, durations.shape[0]),
    )
    selected_durations = durations[duration_indices]
    media_indices = torch.empty_like(flat)
    media_starts = torch.empty_like(flat)
    for duration_index, duration in enumerate(durations):
        selected = duration_indices.eq(duration_index)
        valid_starts = torch.clamp(
            population.media_sample_counts - duration + 1,
            min=0,
        )
        cumulative = torch.cumsum(valid_starts, dim=0)
        total = cumulative[-1]
        population_positions = unsigned_remainder(
            mix_uint64(flat[selected] + sampling_seed + 1),
            total.expand_as(flat[selected]),
        )
        selected_media = torch.searchsorted(
            cumulative,
            population_positions,
            right=True,
        )
        prior = torch.where(
            selected_media.eq(0),
            torch.zeros_like(population_positions),
            cumulative[(selected_media - 1).clamp_min(0)],
        )
        media_indices[selected] = selected_media
        media_starts[selected] = population_positions - prior
    corpus_starts = (
        population.media_sample_offsets[media_indices] + media_starts
    )
    return AudioClipSchedule(
        sample_ids=flat,
        duration_indices=duration_indices,
        duration_samples=selected_durations,
        media_indices=media_indices,
        media_start_samples=media_starts,
        corpus_start_samples=corpus_starts,
    )


def pack_audio_clips(
    population: AudioMediaPopulation,
    schedule: AudioClipSchedule,
    *,
    device: torch.device | str,
) -> PackedAudioClips:
    """Stream a ragged clip pack into one bounded pinned destination."""

    counts = schedule.duration_samples
    offsets = exclusive_prefix_offsets(counts)
    target = torch.device(device)
    packed = torch.empty(
        int(offsets[-1]),
        population.channel_count,
        dtype=torch.float32,
        pin_memory=target.type == "cuda",
    )
    ranges = tuple(
        DatasetByteRange(
            blob_name=population.corpus_blob,
            byte_offset=(
                int(schedule.corpus_start_samples[document])
                * population.channel_count
                * torch.float32.itemsize
            ),
            byte_length=(
                int(counts[document])
                * population.channel_count
                * torch.float32.itemsize
            ),
        )
        for document in range(counts.shape[0])
    )
    destinations = tuple(
        packed[offsets[document] : offsets[document + 1]]
        .view(torch.uint8)
        .reshape(-1)
        for document in range(counts.shape[0])
    )
    read_dataset_ranges(population.dataset, ranges, destinations)
    values = packed.to(device=target, non_blocking=target.type == "cuda")
    return PackedAudioClips(
        samples=PackedSampledFields(
            values=values,
            geometry=audio_clip_schedule_geometry(
                population,
                schedule,
                device=device,
            ),
        ),
        sample_rate=population.sample_rate,
        sample_ids=schedule.sample_ids.to(device=device),
        duration_indices=schedule.duration_indices.to(device=device),
        media_indices=schedule.media_indices.to(device=device),
        media_start_samples=schedule.media_start_samples.to(device=device),
        artifact_ids=population.artifact_ids[
            schedule.media_indices
        ].to(device=device),
    )


def read_audio_sample_rows(
    population: AudioMediaPopulation,
    source_sample_positions: torch.Tensor,
    *,
    device: torch.device | str,
) -> PackedAudioSampleRows:
    """Read only requested corpus rows through coalesced immutable ranges."""

    target = torch.device(device)
    cpu_positions = source_sample_positions.detach().to(
        device="cpu",
        dtype=torch.int64,
    )
    unique_positions, request_positions = torch.unique(
        cpu_positions,
        sorted=True,
        return_inverse=True,
    )
    packed = torch.empty(
        unique_positions.shape[0],
        population.channel_count,
        dtype=torch.float32,
        pin_memory=target.type == "cuda",
    )
    match unique_positions.shape[0]:
        case 0:
            pass
        case _:
            run_starts = torch.cat(
                (
                    unique_positions.new_zeros(1),
                    torch.nonzero(unique_positions.diff().ne(1)).flatten() + 1,
                )
            )
            run_stops = torch.cat(
                (
                    run_starts[1:],
                    unique_positions.new_tensor((unique_positions.shape[0],)),
                )
            )
            scalar_bytes = population.channel_count * torch.float32.itemsize
            ranges = tuple(
                DatasetByteRange(
                    blob_name=population.corpus_blob,
                    byte_offset=int(unique_positions[begin]) * scalar_bytes,
                    byte_length=(end - begin) * scalar_bytes,
                )
                for begin, end in zip(
                    run_starts.tolist(),
                    run_stops.tolist(),
                    strict=True,
                )
            )
            destinations = tuple(
                packed[begin:end].view(torch.uint8).reshape(-1)
                for begin, end in zip(
                    run_starts.tolist(),
                    run_stops.tolist(),
                    strict=True,
                )
            )
            read_dataset_ranges(population.dataset, ranges, destinations)
    return PackedAudioSampleRows(
        values=packed.to(device=target, non_blocking=target.type == "cuda"),
        request_positions=request_positions.to(
            device=target,
            non_blocking=target.type == "cuda",
        ),
    )


__all__ = [
    "AudioClipSchedule",
    "AudioMediaPopulation",
    "AudioMediaRecord",
    "PackedAudioClips",
    "PackedAudioSampleRows",
    "audio_clip_schedule_geometry",
    "compile_uniform_audio_clip_schedule",
    "immutable_audio_source_intervals",
    "load_audio_media_population",
    "pack_audio_clips",
    "read_audio_sample_rows",
]
