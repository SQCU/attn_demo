"""Online video stream ingestion into coefficient-native training documents."""

from collections.abc import Mapping
import queue
import subprocess
import threading
from typing import NamedTuple

import torch

from src.terminal_host import terminal_host_array

from src.data.coefficients import (
    CoefficientBatch,
    CoefficientDocument,
    CoefficientLayout,
    pack_documents,
    pack_packed_subbands,
)
from src.data.haar import analyze_single_scanlines
from src.data.image_serialization import ImageCoefficientSerialization


class LiveVideoFrameParameters(NamedTuple):
    stream_identifier: str
    frame_ordinal: int
    request_key: int


class _ReadyFrame(NamedTuple):
    slot: int
    ordinal: int


class _ReaderFailure(NamedTuple):
    error: BaseException


class _DecodedFrameRing:
    def __init__(
        self,
        *,
        command: tuple[str, ...],
        frame_bytes: int,
        depth: int,
        end_of_stream: str,
    ) -> None:
        self.command = command
        self.frame_bytes = frame_bytes
        self.end_of_stream = end_of_stream
        self.slots = tuple(
            torch.empty(frame_bytes, dtype=torch.uint8, pin_memory=True)
            for _ in range(depth)
        )
        self.free: queue.Queue[int] = queue.Queue()
        self.ready: queue.Queue[_ReadyFrame | _ReaderFailure] = queue.Queue()
        for slot in range(depth):
            self.free.put(slot)
        self.worker = threading.Thread(
            target=self._read_frames,
            name="coefficient-video-decode",
            daemon=True,
        )
        self.worker.start()

    def _open(self) -> subprocess.Popen:
        return subprocess.Popen(
            self.command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )

    def _read_one(self, stream, slot: torch.Tensor) -> bool:
        target = memoryview(terminal_host_array(slot))
        offset = 0
        while offset < self.frame_bytes:
            count = stream.readinto(target[offset:])
            if count == 0:
                return False
            offset += count
        return True

    def _read_frames(self) -> None:
        ordinal = 0
        decoder = self._open()
        try:
            while True:
                slot_index = self.free.get()
                stream = decoder.stdout
                complete = self._read_one(stream, self.slots[slot_index])
                if not complete:
                    self.free.put(slot_index)
                    if self.end_of_stream == "restart":
                        decoder.wait()
                        decoder = self._open()
                        continue
                    raise EOFError("configured live video decoder ended")
                self.ready.put(_ReadyFrame(slot_index, ordinal))
                ordinal += 1
        except BaseException as error:
            self.ready.put(_ReaderFailure(error))
        finally:
            decoder.terminate()


class LiveVideoSource:
    def __init__(
        self,
        *,
        ring: _DecodedFrameRing,
        layout: CoefficientLayout,
        device: torch.device,
        dtype: torch.dtype,
        stream_identifier: str,
        pending: list[tuple[torch.cuda.Event, tuple[int, ...]]],
        pending_lock: threading.Lock,
    ) -> None:
        self.ring = ring
        self.layout = layout
        self.device = device
        self.dtype = dtype
        self.stream_identifier = stream_identifier
        self.pending = pending
        self.pending_lock = pending_lock


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization | None = None,
) -> LiveVideoSource:
    values = config if isinstance(config, Mapping) else vars(config)
    height = int(values["height"])
    width = int(values["width"])
    channels = int(values["channels"])
    levels = int(values["levels"])
    cells_per_brick = int(values["cells_per_brick"])
    transform = str(values["transform"])
    ordering = str(values["ordering"])
    if (
        serialization is not None
        and (
            transform != serialization.transform
            or ordering != serialization.ordering
            or levels != serialization.levels
            or cells_per_brick != serialization.cells_per_brick
        )
    ):
        raise ValueError(
            "live video coefficient serialization differs from the "
            "configured model serialization"
        )
    return LiveVideoSource(
        ring=_DecodedFrameRing(
            command=tuple(str(value) for value in values["decoder_command"]),
            frame_bytes=height * width * channels,
            depth=int(values["ring_depth"]),
            end_of_stream=str(values["end_of_stream"]),
        ),
        layout=CoefficientLayout(
            height=height,
            width=width,
            channels=channels,
            levels=levels,
            cells_per_brick=cells_per_brick,
            transform=transform,
            scalar_order=serialization.scalar_order,
        ),
        device=device,
        dtype=getattr(torch, str(values["dtype"])),
        stream_identifier=str(values["stream_identifier"]),
        pending=[],
        pending_lock=threading.Lock(),
    )


def _reclaim_completed(source: LiveVideoSource) -> None:
    retained = []
    with source.pending_lock:
        for event, slots in source.pending:
            if event.query():
                for slot in slots:
                    source.ring.free.put(slot)
            else:
                retained.append((event, slots))
        source.pending[:] = retained


def prepare(
    source: LiveVideoSource,
    sample_keys: tuple[object, ...],
) -> CoefficientBatch:
    _reclaim_completed(source)
    selected = tuple(source.ring.ready.get() for _ in sample_keys)
    for frame in selected:
        if isinstance(frame, _ReaderFailure):
            raise frame.error
    frames = tuple(frame for frame in selected if isinstance(frame, _ReadyFrame))
    frame_bytes = source.layout.coefficient_count * source.layout.channels
    packed_bytes = torch.empty(
        len(frames) * frame_bytes,
        dtype=torch.uint8,
        device=source.device,
    )
    for document, frame in enumerate(frames):
        packed_bytes[
            document * frame_bytes : (document + 1) * frame_bytes
        ].copy_(
            source.ring.slots[frame.slot],
            non_blocking=source.device.type == "cuda",
        )
    field_values = (
        packed_bytes.to(source.dtype)
        .mul_(1.0 / 255.0)
        .view(-1, source.layout.channels)
    )
    documents = []
    for document, (frame, sample_key) in enumerate(
        zip(frames, sample_keys)
    ):
        values = field_values[
            document
            * source.layout.coefficient_count : (document + 1)
            * source.layout.coefficient_count
        ]
        bands = analyze_single_scanlines(
            lambda start, stop, values=values: values[start:stop],
            shape=(source.layout.height, source.layout.width),
            levels=source.layout.levels,
            maximum_points_per_call=source.layout.coefficient_count,
        )
        documents.append(
            CoefficientDocument(
                bricks=pack_packed_subbands(bands, (source.layout,)),
                layout=source.layout,
                source_parameters=LiveVideoFrameParameters(
                    stream_identifier=source.stream_identifier,
                    frame_ordinal=frame.ordinal,
                    request_key=int(sample_key),
                ),
            )
        )
    coefficients = pack_documents(tuple(documents))
    if source.device.type == "cuda":
        copied = torch.cuda.Event()
        copied.record(torch.cuda.current_stream(source.device))
        with source.pending_lock:
            source.pending.append(
                (copied, tuple(frame.slot for frame in frames))
            )
    else:
        for frame in frames:
            source.ring.free.put(frame.slot)
    return coefficients


__all__ = [
    "LiveVideoFrameParameters",
    "LiveVideoSource",
    "open_source",
    "prepare",
]
