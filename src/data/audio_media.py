"""Authored audio populations and start-time-uniform clip schedules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from src.literal_json import literal_json_loads

from .sampled_fields import (
    PackedSampledFieldGeometry,
    PackedSampledFields,
    packed_sampled_field_geometry,
)
from .source_sampling import (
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


def _audio_media_record_from_mapping(values: object) -> AudioMediaRecord:
    match values:
        case {
            "artifact_id": int() as artifact_id,
            "stream_index": int() as stream_index,
            "corpus_sample_offset": int() as corpus_sample_offset,
            "sample_count": int() as sample_count,
            **remaining,
        } if (
            not remaining
            and type(artifact_id) is int
            and type(stream_index) is int
            and type(corpus_sample_offset) is int
            and type(sample_count) is int
        ):
            return AudioMediaRecord(
                artifact_id,
                stream_index,
                corpus_sample_offset,
                sample_count,
            )
        case malformed:
            raise TypeError(f"unsupported audio media record {malformed!r}")


def audio_clip_schedule_geometry(
    population: AudioMediaPopulation,
    schedule: AudioClipSchedule,
    *,
    device: torch.device | str,
) -> PackedSampledFieldGeometry:
    """Materialize value-free ragged geometry from one immutable schedule."""

    domain_extents = schedule.duration_samples.to(device=device)[:, None]
    return packed_sampled_field_geometry(
        domain_extents,
        torch.full(
            (domain_extents.shape[0],),
            population.channel_count,
            dtype=torch.int64,
            device=device,
        ),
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
            **remaining,
        } if not remaining:
            descriptor = dataset_descriptor_from_mapping(descriptor_values)
        case values:
            raise TypeError(f"unsupported audio dataset configuration {values!r}")
    match source_configuration:
        case {
            "case": "audio_chirplet_codec_rate_authority_v1",
            "manifest_blob": str() as manifest_blob,
            "discovery": Mapping() as discovery,
            **remaining,
        } if not remaining:
            pass
        case values:
            raise TypeError(f"unsupported audio source configuration {values!r}")
    dataset = open_dataset_client(
        descriptor,
        dataset_discovery_config_from_mapping(discovery),
    )
    match literal_json_loads(read_dataset_blob(dataset, manifest_blob)):
        case {
            "format": "audio_media_population_v1",
            "scalar_format": "float32_le_interleaved",
            "corpus": str() as corpus_blob,
            "sample_rate": int() as sample_rate,
            "channel_count": int() as channel_count,
            "media": list() as media,
            **remaining,
        } if (
            not remaining
            and type(sample_rate) is int
            and type(channel_count) is int
        ):
            records = tuple(
                _audio_media_record_from_mapping(item) for item in media
            )
        case malformed:
            raise TypeError(
                f"unsupported audio population manifest {malformed!r}"
            )
    return AudioMediaPopulation(
        records=records,
        dataset=dataset,
        manifest_blob=manifest_blob,
        corpus_blob=corpus_blob,
        sample_rate=sample_rate,
        channel_count=channel_count,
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


__all__ = [
    "AudioClipSchedule",
    "AudioMediaPopulation",
    "AudioMediaRecord",
    "PackedAudioClips",
    "audio_clip_schedule_geometry",
    "compile_uniform_audio_clip_schedule",
    "load_audio_media_population",
    "pack_audio_clips",
]
