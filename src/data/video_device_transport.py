"""Batched hardware video decoding into device-resident DLPack surfaces."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
from types import SimpleNamespace

import torch

from .video_manifest import VideoMediaRecord
from .video_sampling_schedule import (
    ScheduledVideoBatch,
    VideoSamplingSchedule,
    compile_video_media_catalog,
    compile_video_sampling_schedule,
    select_scheduled_video_batch,
)


DeviceVideoTransport = SimpleNamespace
DeviceVideoSlot = SimpleNamespace


def open_device_video_transport(
    *,
    device: torch.device,
    stream: torch.cuda.Stream,
    populations: tuple[tuple[VideoMediaRecord, ...], ...],
    population_stride: int,
    decode_span: int,
    decoder_cache_size: int,
    sampling_seed: int,
) -> DeviceVideoTransport:
    """Construct two independent decoder slots for double-buffered staging."""

    pynv = importlib.import_module("PyNvVideoCodec")
    return DeviceVideoTransport(
        pynv=pynv,
        device=device,
        stream=stream,
        populations=populations,
        catalog=compile_video_media_catalog(populations),
        population_stride=population_stride,
        decode_span=decode_span,
        decoder_cache_size=decoder_cache_size,
        sampling_seed=sampling_seed,
        executor=ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="device-video-decode",
        ),
        schedule=None,
        slots=(DeviceVideoSlot(decoders={}), DeviceVideoSlot(decoders={})),
    )


def plan_device_video_transport(
    transport: DeviceVideoTransport,
    sample_ids: torch.Tensor,
) -> None:
    """Author the deterministic future demand relation once per horizon."""

    transport.schedule = compile_video_sampling_schedule(
        sample_ids,
        transport.catalog,
        population_stride=transport.population_stride,
        decode_span=transport.decode_span,
        sampling_seed=transport.sampling_seed,
    )


def _scheduled_batch(
    transport: DeviceVideoTransport, sample_ids: torch.Tensor
) -> ScheduledVideoBatch:
    schedule: VideoSamplingSchedule | None = transport.schedule
    if schedule is None:
        plan_device_video_transport(transport, sample_ids.reshape(1, -1))
        schedule = transport.schedule
    positions = torch.searchsorted(schedule.sample_ids, sample_ids)
    matched = (
        positions[-1] < schedule.sample_ids.shape[0]
        and torch.equal(schedule.sample_ids[positions], sample_ids)
    )
    if not matched:
        plan_device_video_transport(transport, sample_ids.reshape(1, -1))
        schedule = transport.schedule
    return select_scheduled_video_batch(schedule, sample_ids)


def _decoder(
    transport: DeviceVideoTransport,
    slot: DeviceVideoSlot,
    media_index: int,
):
    decoder = slot.decoders.get(media_index)
    if decoder is None:
        decoder = transport.pynv.CreateSimpleDecoder(
            transport.catalog.records[media_index].path,
            transport.device.index or 0,
            0,
            transport.stream.cuda_stream,
            True,
            0,
            0,
            False,
            transport.decoder_cache_size,
            transport.pynv.OutputColorType.RGB,
            True,
            False,
        )
        slot.decoders[media_index] = decoder
    return decoder


def decode_device_video_batch(
    transport: DeviceVideoTransport,
    slot_index: int,
    sample_ids: torch.Tensor,
) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...]]:
    """Decode one deterministic request relation without host image storage."""

    batch = _scheduled_batch(transport, sample_ids)
    count = sample_ids.shape[0]
    output: list[torch.Tensor | None] = [None] * count
    artifact_ids = [0] * count
    slot = transport.slots[slot_index]
    group_keys = batch.media_indices * (1 << 48) + batch.span_starts
    group_starts = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64),
            torch.nonzero(group_keys[1:] != group_keys[:-1]).flatten() + 1,
            torch.tensor((count,), dtype=torch.int64),
        )
    ).tolist()
    for group_begin, group_end in zip(group_starts[:-1], group_starts[1:]):
        media_index = int(batch.media_indices[group_begin])
        first = int(batch.span_starts[group_begin])
        decoder = _decoder(transport, slot, media_index)
        decoder.seek_to_index(first)
        maximum_offset = int(batch.span_offsets[group_begin:group_end].max())
        frames = decoder.get_batch_frames(maximum_offset + 1)
        tensors = tuple(torch.from_dlpack(frame) for frame in frames)
        media = transport.catalog.records[media_index]
        for row in range(group_begin, group_end):
            presentation = int(batch.presentation_indices[row])
            output[presentation] = tensors[int(batch.span_offsets[row])]
            artifact_ids[presentation] = media.artifact_id
    return tuple(output), tuple(artifact_ids)


__all__ = [
    "DeviceVideoTransport",
    "decode_device_video_batch",
    "open_device_video_transport",
    "plan_device_video_transport",
]
