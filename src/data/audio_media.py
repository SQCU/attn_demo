"""Authored audio populations and start-time-uniform clip schedules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import torch

from .source_sampling import (
    exclusive_prefix_offsets,
    mix_uint64,
    unsigned_remainder,
)


class AudioMediaRecord(NamedTuple):
    artifact_id: int
    source_path: str
    stream_index: int
    corpus_sample_offset: int
    sample_count: int


class AudioMediaPopulation(NamedTuple):
    records: tuple[AudioMediaRecord, ...]
    corpus_path: str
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
    values: torch.Tensor
    document_offsets: torch.Tensor
    channel_counts: torch.Tensor
    sample_rate: int
    sample_ids: torch.Tensor
    duration_indices: torch.Tensor
    media_indices: torch.Tensor
    media_start_samples: torch.Tensor
    artifact_ids: torch.Tensor


def load_audio_media_population(
    manifest_path: str | Path,
) -> AudioMediaPopulation:
    """Load one normalized, interleaved float32 audio population."""

    path = Path(manifest_path)
    manifest = json.loads(path.read_text())
    if manifest["format"] != "audio_media_population_v1":
        raise ValueError("audio source requires audio_media_population_v1")
    if manifest["scalar_format"] != "float32_le_interleaved":
        raise ValueError("audio source requires float32_le_interleaved")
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
    corpus_path = path.parent / str(manifest["corpus"])
    return AudioMediaPopulation(
        records=records,
        corpus_path=str(corpus_path),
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

    if sample_ids.device.type != "cpu" or sample_ids.dtype != torch.int64:
        raise TypeError("audio schedules consume CPU int64 identities")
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
    """Gather a ragged clip pack from one normalized memory-mapped corpus."""

    counts = schedule.duration_samples
    offsets = exclusive_prefix_offsets(counts)
    document_ids = torch.repeat_interleave(
        torch.arange(counts.shape[0], dtype=torch.int64),
        counts,
    )
    local_samples = torch.arange(offsets[-1], dtype=torch.int64) - offsets[
        document_ids
    ]
    corpus_samples = schedule.corpus_start_samples[document_ids] + local_samples
    mapped = torch.from_file(
        population.corpus_path,
        shared=False,
        size=population.corpus_sample_count * population.channel_count,
        dtype=torch.float32,
    ).view(population.corpus_sample_count, population.channel_count)
    values = mapped.index_select(0, corpus_samples).to(device=device)
    return PackedAudioClips(
        values=values,
        document_offsets=offsets.to(device=device),
        channel_counts=torch.full(
            (counts.shape[0],),
            population.channel_count,
            dtype=torch.int64,
            device=device,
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
    "compile_uniform_audio_clip_schedule",
    "load_audio_media_population",
    "pack_audio_clips",
]
