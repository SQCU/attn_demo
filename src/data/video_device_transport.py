"""Batched hardware video decoding into device-resident DLPack surfaces."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
from types import SimpleNamespace

import torch

from .video_manifest import VideoMediaRecord


DeviceVideoTransport = SimpleNamespace
DeviceVideoSlot = SimpleNamespace


def _mix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return value ^ (value >> 31)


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
        population_stride=population_stride,
        decode_span=decode_span,
        decoder_cache_size=decoder_cache_size,
        sampling_seed=sampling_seed,
        executor=ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="device-video-decode",
        ),
        slots=(
            DeviceVideoSlot(decoder=None, media_path=None),
            DeviceVideoSlot(decoder=None, media_path=None),
        ),
    )


def _requests(
    transport: DeviceVideoTransport,
    sample_ids: torch.Tensor,
) -> tuple[tuple[int, VideoMediaRecord, int, int], ...]:
    requests = []
    for document, key in enumerate(sample_ids.tolist()):
        population_index = (
            int(key) // transport.population_stride
        ) % len(transport.populations)
        population = transport.populations[population_index]
        local = int(key) % transport.population_stride
        span_key = local // transport.decode_span
        offset = local % transport.decode_span
        media = population[
            _mix64(span_key ^ transport.sampling_seed) % len(population)
        ]
        available = max(media.frame_count - transport.decode_span, 1)
        first = _mix64(span_key + transport.sampling_seed) % available
        requests.append(
            (
                document,
                media,
                first,
                min(offset, media.frame_count - first - 1),
            )
        )
    return tuple(requests)


def _decoder(
    transport: DeviceVideoTransport,
    slot: DeviceVideoSlot,
    path: str,
):
    if slot.decoder is None:
        slot.decoder = transport.pynv.CreateSimpleDecoder(
            path,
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
        slot.media_path = path
    elif slot.media_path != path:
        slot.decoder.reconfigure_decoder(path)
        slot.media_path = path
    return slot.decoder


def decode_device_video_batch(
    transport: DeviceVideoTransport,
    slot_index: int,
    sample_ids: torch.Tensor,
) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...]]:
    """Decode one deterministic request relation without host image storage."""

    requests = _requests(transport, sample_ids)
    groups: dict[tuple[str, int], list[tuple[int, VideoMediaRecord, int, int]]] = {}
    for request in requests:
        groups.setdefault((request[1].path, request[2]), []).append(request)
    output: list[torch.Tensor | None] = [None] * len(requests)
    artifact_ids = [0] * len(requests)
    slot = transport.slots[slot_index]
    for (path, first), group in groups.items():
        decoder = _decoder(transport, slot, path)
        decoder.seek_to_index(first)
        frames = decoder.get_batch_frames(
            max(request[3] for request in group) + 1
        )
        tensors = tuple(torch.from_dlpack(frame) for frame in frames)
        for request in group:
            output[request[0]] = tensors[request[3]]
            artifact_ids[request[0]] = request[1].artifact_id
    return tuple(output), tuple(artifact_ids)


__all__ = [
    "DeviceVideoTransport",
    "decode_device_video_batch",
    "open_device_video_transport",
]
