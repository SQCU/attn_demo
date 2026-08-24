"""Deterministic video demands with independent presentation/decode order.

The sampler authors one tensor relation for a horizon of future batches.  Its
presentation ordinal is the training order; its decode ordinal groups the same
draws by encoded artifact and aligned decode span.  Reordering transport work
therefore never redraws or changes a training sample.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .source_sampling import mix_uint64, unsigned_remainder
from .video_manifest import VideoMediaRecord


class VideoMediaCatalog(NamedTuple):
    records: tuple[VideoMediaRecord, ...]
    population_offsets: torch.Tensor
    population_counts: torch.Tensor
    frame_counts: torch.Tensor
    artifact_ids: torch.Tensor
    image_sizes: torch.Tensor


class VideoSamplingSchedule(NamedTuple):
    sample_ids: torch.Tensor
    media_indices: torch.Tensor
    frame_indices: torch.Tensor
    span_starts: torch.Tensor
    span_offsets: torch.Tensor
    decode_order: torch.Tensor
    decode_keys: torch.Tensor
    batch_offsets: torch.Tensor


class ScheduledVideoBatch(NamedTuple):
    media_indices: torch.Tensor
    frame_indices: torch.Tensor
    span_starts: torch.Tensor
    span_offsets: torch.Tensor
    presentation_indices: torch.Tensor


def compile_video_media_catalog(
    populations: tuple[tuple[VideoMediaRecord, ...], ...],
) -> VideoMediaCatalog:
    records = tuple(media for population in populations for media in population)
    counts = torch.tensor(
        tuple(len(population) for population in populations),
        dtype=torch.int64,
    )
    offsets = torch.empty(len(populations), dtype=torch.int64)
    offsets[0] = 0
    if len(populations) > 1:
        torch.cumsum(counts[:-1], dim=0, out=offsets[1:])
    return VideoMediaCatalog(
        records=records,
        population_offsets=offsets,
        population_counts=counts,
        frame_counts=torch.tensor(
            tuple(media.frame_count for media in records), dtype=torch.int64
        ),
        artifact_ids=torch.tensor(
            tuple(media.artifact_id for media in records), dtype=torch.int64
        ),
        image_sizes=torch.tensor(
            tuple((media.height, media.width) for media in records),
            dtype=torch.int64,
        ),
    )


def compile_video_sampling_schedule(
    sample_ids: torch.Tensor,
    catalog: VideoMediaCatalog,
    *,
    population_stride: int,
    decode_span: int,
    sampling_seed: int,
) -> VideoSamplingSchedule:
    """Compile one future sample relation without decoding or Python rows."""

    if sample_ids.device.type != "cpu" or sample_ids.dtype != torch.int64:
        raise TypeError("video sampling schedules consume CPU int64 identities")
    if sample_ids.ndim != 2:
        raise ValueError("video sampling schedules are [batch, document] tensors")
    flat = sample_ids.reshape(-1)
    population_count = catalog.population_counts.shape[0]
    population_indices = torch.remainder(
        torch.div(flat, population_stride, rounding_mode="floor"),
        population_count,
    )
    local = torch.remainder(flat, population_stride)
    span_keys = torch.div(local, decode_span, rounding_mode="floor")
    source_offsets = torch.remainder(local, decode_span)
    population_sizes = catalog.population_counts[population_indices]
    media_local = unsigned_remainder(
        mix_uint64(span_keys ^ sampling_seed), population_sizes
    )
    media_indices = catalog.population_offsets[population_indices] + media_local
    frame_counts = catalog.frame_counts[media_indices]
    available = torch.clamp(frame_counts - decode_span, min=1)
    first = unsigned_remainder(
        mix_uint64(span_keys + sampling_seed), available
    )
    frame_indices = first + torch.minimum(
        source_offsets, frame_counts - first - 1
    )
    span_starts = first
    span_offsets = frame_indices - span_starts

    decode_order = torch.argsort(frame_indices, stable=True)
    decode_order = decode_order[
        torch.argsort(media_indices[decode_order], stable=True)
    ]
    decode_keys = (
        media_indices[decode_order] * (1 << 48)
        + span_starts[decode_order]
    )
    batch_offsets = torch.arange(
        0,
        flat.shape[0] + 1,
        sample_ids.shape[1],
        dtype=torch.int64,
    )
    return VideoSamplingSchedule(
        sample_ids=flat,
        media_indices=media_indices,
        frame_indices=frame_indices,
        span_starts=span_starts,
        span_offsets=span_offsets,
        decode_order=decode_order,
        decode_keys=decode_keys,
        batch_offsets=batch_offsets,
    )


def select_scheduled_video_batch(
    schedule: VideoSamplingSchedule,
    sample_ids: torch.Tensor,
) -> ScheduledVideoBatch:
    """Select a presentation batch and expose its media-local decode order."""

    positions = torch.searchsorted(schedule.sample_ids, sample_ids)
    media = schedule.media_indices[positions]
    frames = schedule.frame_indices[positions]
    starts = schedule.span_starts[positions]
    offsets = schedule.span_offsets[positions]
    order = torch.argsort(frames, stable=True)
    order = order[torch.argsort(media[order], stable=True)]
    return ScheduledVideoBatch(
        media_indices=media[order],
        frame_indices=frames[order],
        span_starts=starts[order],
        span_offsets=offsets[order],
        presentation_indices=order,
    )


def scheduled_span_positions(
    schedule: VideoSamplingSchedule,
    media_index: int,
    span_start: int,
) -> torch.Tensor:
    """Return future presentation rows sharing one encoded decode span."""

    key = media_index * (1 << 48) + span_start
    bounds = torch.searchsorted(
        schedule.decode_keys,
        torch.tensor((key, key + 1), dtype=torch.int64),
    )
    return schedule.decode_order[bounds[0] : bounds[1]]


__all__ = [
    "ScheduledVideoBatch",
    "VideoMediaCatalog",
    "VideoSamplingSchedule",
    "compile_video_media_catalog",
    "compile_video_sampling_schedule",
    "select_scheduled_video_batch",
    "scheduled_span_positions",
]
