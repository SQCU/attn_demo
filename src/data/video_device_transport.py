"""Planned concurrent video decoding into device-resident DLPack surfaces."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import importlib
from types import SimpleNamespace
from typing import NamedTuple

import torch

from .video_manifest import VideoMediaRecord
from .video_sampling_schedule import (
    VideoSamplingSchedule,
    compile_video_media_catalog,
    compile_video_sampling_schedule,
    select_scheduled_video_batch,
)


DeviceVideoTransport = SimpleNamespace
DeviceVideoWorker = SimpleNamespace


class DecodedVideoBatch(NamedTuple):
    ordinal: int
    sample_ids: torch.Tensor
    frames: tuple[torch.Tensor, ...]
    artifact_ids: tuple[int, ...]
    ready: torch.cuda.Event


def open_device_video_transport(
    *,
    device: torch.device,
    stream: torch.cuda.Stream,
    populations: tuple[tuple[VideoMediaRecord, ...], ...],
    population_stride: int,
    decode_span: int,
    decoder_cache_size: int,
    decode_worker_count: int,
    decode_batch_group_size: int,
    sampling_seed: int,
) -> DeviceVideoTransport:
    """Construct a bounded decoder ring independent of source publication."""

    pynv = importlib.import_module("PyNvVideoCodec")
    workers = tuple(
        DeviceVideoWorker(
            stream=torch.cuda.Stream(device=device),
            decoders={},
        )
        for _ in range(decode_worker_count)
    )
    return DeviceVideoTransport(
        pynv=pynv,
        device=device,
        stream=stream,
        populations=populations,
        catalog=compile_video_media_catalog(populations),
        population_stride=population_stride,
        decode_span=decode_span,
        decoder_cache_size=decoder_cache_size,
        decode_batch_group_size=decode_batch_group_size,
        sampling_seed=sampling_seed,
        executor=ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="device-video-stage",
        ),
        decode_executor=ThreadPoolExecutor(
            max_workers=decode_worker_count,
            thread_name_prefix="device-video-decode",
        ),
        workers=workers,
        schedule=None,
        futures=[None] * decode_worker_count,
        future_ordinals=[-1] * decode_worker_count,
    )


def _decoder(
    transport: DeviceVideoTransport,
    worker: DeviceVideoWorker,
    media_index: int,
):
    decoder = worker.decoders.get(media_index)
    if decoder is None:
        decoder = transport.pynv.CreateSimpleDecoder(
            transport.catalog.records[media_index].path,
            transport.device.index or 0,
            0,
            worker.stream.cuda_stream,
            True,
            0,
            0,
            False,
            transport.decoder_cache_size,
            transport.pynv.OutputColorType.RGB,
            True,
            False,
        )
        worker.decoders[media_index] = decoder
    return decoder


def _decode_scheduled_group(
    transport: DeviceVideoTransport,
    worker_index: int,
    task_ordinal: int,
) -> tuple[DecodedVideoBatch, ...]:
    schedule: VideoSamplingSchedule = transport.schedule
    first_batch = task_ordinal * transport.decode_batch_group_size
    batch_count = schedule.batch_offsets.shape[0] - 1
    stop_batch = min(
        first_batch + transport.decode_batch_group_size,
        batch_count,
    )
    begin = int(schedule.batch_offsets[first_batch])
    end = int(schedule.batch_offsets[stop_batch])
    sample_ids = schedule.sample_ids[begin:end]
    batch = select_scheduled_video_batch(schedule, sample_ids)
    count = sample_ids.shape[0]
    output: list[torch.Tensor | None] = [None] * count
    artifact_ids = [0] * count
    worker = transport.workers[worker_index]
    group_boundaries = (
        (batch.media_indices[1:] != batch.media_indices[:-1])
        | (batch.span_starts[1:] != batch.span_starts[:-1])
    )
    group_starts = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64),
            torch.nonzero(group_boundaries).flatten() + 1,
            torch.tensor((count,), dtype=torch.int64),
        )
    ).tolist()
    with torch.cuda.device(transport.device), torch.cuda.stream(worker.stream):
        for group_begin, group_end in zip(
            group_starts[:-1], group_starts[1:], strict=True
        ):
            media_index = int(batch.media_indices[group_begin])
            first = int(batch.span_starts[group_begin])
            offsets = batch.span_offsets[group_begin:group_end]
            decoder = _decoder(transport, worker, media_index)
            decoder.seek_to_index(first)
            decoded = decoder.get_batch_frames(int(offsets[-1]) + 1)
            frames = tuple(torch.from_dlpack(frame) for frame in decoded)
            media = transport.catalog.records[media_index]
            for row, offset in zip(
                range(group_begin, group_end), offsets.tolist(), strict=True
            ):
                presentation = int(batch.presentation_indices[row])
                output[presentation] = frames[offset]
                artifact_ids[presentation] = media.artifact_id
        ready = torch.cuda.Event(blocking=False)
        ready.record(worker.stream)
    batch_width = int(schedule.batch_offsets[1] - schedule.batch_offsets[0])
    return tuple(
        DecodedVideoBatch(
            ordinal=first_batch + local_batch,
            sample_ids=sample_ids[
                local_batch * batch_width : (local_batch + 1) * batch_width
            ],
            frames=tuple(output[
                local_batch * batch_width : (local_batch + 1) * batch_width
            ]),
            artifact_ids=tuple(artifact_ids[
                local_batch * batch_width : (local_batch + 1) * batch_width
            ]),
            ready=ready,
        )
        for local_batch in range(stop_batch - first_batch)
    )


def _submit_scheduled_group(
    transport: DeviceVideoTransport,
    task_ordinal: int,
) -> None:
    schedule: VideoSamplingSchedule = transport.schedule
    batch_count = schedule.batch_offsets.shape[0] - 1
    task_count = (
        batch_count + transport.decode_batch_group_size - 1
    ) // transport.decode_batch_group_size
    if task_ordinal >= task_count:
        return
    worker_index = task_ordinal % len(transport.workers)
    transport.future_ordinals[worker_index] = task_ordinal
    transport.futures[worker_index] = transport.decode_executor.submit(
        _decode_scheduled_group,
        transport,
        worker_index,
        task_ordinal,
    )


def plan_device_video_transport(
    transport: DeviceVideoTransport,
    sample_ids: torch.Tensor,
) -> None:
    """Compile a horizon and immediately fill the bounded decoder ring."""

    for future in transport.futures:
        if future is not None:
            future.result()
    transport.schedule = compile_video_sampling_schedule(
        sample_ids,
        transport.catalog,
        population_stride=transport.population_stride,
        decode_span=transport.decode_span,
        sampling_seed=transport.sampling_seed,
    )
    transport.futures[:] = [None] * len(transport.workers)
    transport.future_ordinals[:] = [-1] * len(transport.workers)
    batch_count = transport.schedule.batch_offsets.shape[0] - 1
    task_count = (
        batch_count + transport.decode_batch_group_size - 1
    ) // transport.decode_batch_group_size
    for task_ordinal in range(min(len(transport.workers), task_count)):
        _submit_scheduled_group(transport, task_ordinal)


def _scheduled_batch_ordinal(
    transport: DeviceVideoTransport,
    sample_ids: torch.Tensor,
) -> int:
    schedule: VideoSamplingSchedule | None = transport.schedule
    if schedule is None:
        plan_device_video_transport(transport, sample_ids.reshape(1, -1))
        return 0
    positions = torch.searchsorted(schedule.sample_ids, sample_ids)
    matched = (
        positions[-1] < schedule.sample_ids.shape[0]
        and torch.equal(schedule.sample_ids[positions], sample_ids)
    )
    if not matched:
        plan_device_video_transport(transport, sample_ids.reshape(1, -1))
        return 0
    batch_width = int(schedule.batch_offsets[1] - schedule.batch_offsets[0])
    return int(positions[0]) // batch_width


def decode_device_video_batch(
    transport: DeviceVideoTransport,
    slot_index: int,
    sample_ids: torch.Tensor,
) -> DecodedVideoBatch:
    """Consume one planned decode while keeping all decoder workers ahead."""

    del slot_index
    ordinal = _scheduled_batch_ordinal(transport, sample_ids)
    task_ordinal = ordinal // transport.decode_batch_group_size
    worker_index = task_ordinal % len(transport.workers)
    future: Future[tuple[DecodedVideoBatch, ...]] = transport.futures[
        worker_index
    ]
    if transport.future_ordinals[worker_index] != task_ordinal:
        raise RuntimeError("video decode horizon was consumed out of order")
    decoded = future.result()[ordinal % transport.decode_batch_group_size]
    with torch.cuda.device(transport.device):
        transport.stream.wait_event(decoded.ready)
    return decoded


def release_device_video_batch(
    transport: DeviceVideoTransport,
    ordinal: int,
) -> None:
    """Return one decoder worker after all consumers release its surfaces."""

    schedule: VideoSamplingSchedule = transport.schedule
    batch_count = schedule.batch_offsets.shape[0] - 1
    group_size = transport.decode_batch_group_size
    group_terminal = (ordinal + 1) % group_size == 0 or ordinal + 1 == batch_count
    if group_terminal:
        task_ordinal = ordinal // group_size
        _submit_scheduled_group(
            transport,
            task_ordinal + len(transport.workers),
        )


__all__ = [
    "DecodedVideoBatch",
    "DeviceVideoTransport",
    "decode_device_video_batch",
    "open_device_video_transport",
    "plan_device_video_transport",
    "release_device_video_batch",
]
