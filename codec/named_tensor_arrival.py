"""Fixed-layout tensor observations published through DFT arrivals."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from de_fault_transformer.arrival import Arrival
from de_fault_transformer.cuda_arrival import (
    CudaDoubleBufferedArrivalPublisher,
)


class _NamedTensorLayout:
    __slots__ = ("lengths", "names", "scalar_type")

    def __init__(
        self,
        names: tuple[str, ...],
        lengths: tuple[int, ...],
        scalar_type,
    ) -> None:
        self.names = names
        self.lengths = lengths
        self.scalar_type = scalar_type

    def decode(
        self, host: torch.Tensor
    ) -> dict[str, tuple[float | int, ...]]:
        numbers = host.tolist()
        result = {}
        offset = 0
        for name, length in zip(self.names, self.lengths, strict=True):
            result[name] = tuple(
                self.scalar_type(value)
                for value in numbers[offset : offset + length]
            )
            offset += length
        return result


class CudaNamedTensorArrivalPublisher:
    """Publish one ordered set of tensors through one packed float32 slab."""

    __slots__ = ("_backend", "_device", "_dtype", "_length")

    def __init__(self, device: torch.device, dtype: torch.dtype) -> None:
        self._device = device
        self._dtype = dtype
        self._backend = None
        self._length = 0

    def publish(
        self,
        values: Sequence[tuple[str, torch.Tensor]],
        *,
        producer_stream: Any | None = None,
    ) -> Arrival[dict[str, tuple[float | int, ...]]] | None:
        names = tuple(name for name, _value in values)
        sources = tuple(value.detach().reshape(-1) for _name, value in values)
        lengths = tuple(value.numel() for value in sources)
        total_length = sum(lengths)
        if total_length != self._length:
            self._backend = CudaDoubleBufferedArrivalPublisher(
                shape=(total_length,),
                dtype=self._dtype,
                device=self._device,
            )
            self._length = total_length
        backend = self._backend
        if backend is None:
            return None
        write = backend.try_acquire()
        if write is None:
            return None
        stream = (
            producer_stream
            if producer_stream is not None
            else torch.cuda.current_stream(self._device)
        )
        with torch.cuda.stream(stream):
            flattened = tuple(value.to(self._dtype) for value in sources)
            torch.cat(flattened, out=write.tensor)
        scalar_type = (
            float
            if self._dtype.is_floating_point
            else int
        )
        layout = _NamedTensorLayout(names, lengths, scalar_type)
        return write.publish(producer_stream=stream).map(layout.decode)


__all__ = ["CudaNamedTensorArrivalPublisher"]
