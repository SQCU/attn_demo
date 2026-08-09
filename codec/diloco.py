"""Peer DiLoCo for independent local learner islands.

The local process group is deliberately not the federation process group.
Every local accelerator performs independent inner optimization.  At an outer
boundary, local ranks reduce their parameter deltas once, island leaders
exchange those aggregates, and the Nesterov-updated shared base is dispatched
before another inner interval starts.  There is no inner-step synchronization;
the infrequent outer boundary is synchronous as required by DiLoCo Algorithm 1.

No model, DDP wrapper, optimizer, socket operation, or adoption state machine
is a ``torch.compile`` boundary.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import socket
import struct
import threading
import time
from typing import Literal

import torch
import torch.distributed as distributed


_MAGIC = b"MPSDLC1\0"
_HELLO = 1
_DELTA = 2
_DTYPE_BFLOAT16 = 1
_DTYPE_FLOAT32 = 2
_HEADER = struct.Struct("!8sIIIIQQQQQ")


@dataclass(frozen=True, slots=True)
class DiLoCoDeltaMetadata:
    base_generation: int
    inner_step_begin: int
    inner_step_end: int
    sample_count: int
    terminal: bool = False


@dataclass(frozen=True, slots=True)
class PeerDelta:
    values: torch.Tensor
    ready: torch.cuda.Event
    local_metadata: DiLoCoDeltaMetadata
    peer_metadata: DiLoCoDeltaMetadata
    exchange_seconds: float


@dataclass(frozen=True, slots=True)
class DiLoCoAdoption:
    """One outer optimizer delta plus leader-only telemetry."""

    parameter_deltas: tuple[torch.Tensor, ...]
    telemetry: dict[str, object] | None


@dataclass(frozen=True, slots=True)
class _Frame:
    kind: int
    dtype_code: int
    island_id: int
    terminal: int
    base_generation: int
    inner_step_begin: int
    inner_step_end: int
    sample_count: int
    element_count: int

    def encode(self) -> bytes:
        return _HEADER.pack(
            _MAGIC,
            self.kind,
            self.dtype_code,
            self.island_id,
            self.terminal,
            self.base_generation,
            self.inner_step_begin,
            self.inner_step_end,
            self.sample_count,
            self.element_count,
        )

    @classmethod
    def decode(cls, payload: bytes) -> "_Frame":
        fields = _HEADER.unpack(payload)
        if fields[0] != _MAGIC:
            raise RuntimeError("DiLoCo peer uses another transport protocol")
        return cls(*fields[1:])


@dataclass(slots=True)
class _PendingDelta:
    metadata: DiLoCoDeltaMetadata
    ready: torch.cuda.Event


def _tensor_bytes(value: torch.Tensor) -> memoryview:
    return memoryview(value.view(torch.uint8).numpy()).cast("B")


def _receive_exact(stream: socket.socket, byte_count: int) -> bytes:
    payload = bytearray(byte_count)
    view = memoryview(payload)
    offset = 0
    while offset < byte_count:
        received = stream.recv_into(view[offset:])
        if received == 0:
            raise EOFError("DiLoCo peer closed during a frame")
        offset += received
    return bytes(payload)


def _send_payload(
    stream: socket.socket,
    payload: memoryview,
    chunk_bytes: int,
) -> None:
    offset = 0
    while offset < len(payload):
        end = min(offset + chunk_bytes, len(payload))
        stream.sendall(payload[offset:end])
        offset = end


def _receive_payload(
    stream: socket.socket,
    payload: memoryview,
    chunk_bytes: int,
) -> None:
    offset = 0
    while offset < len(payload):
        end = min(offset + chunk_bytes, len(payload))
        received = stream.recv_into(payload[offset:end])
        if received == 0:
            raise EOFError("DiLoCo peer closed during a delta")
        offset += received


class AsyncPeerDeltaTransport:
    """Persistent one-credit transport independent of torch.distributed."""

    def __init__(
        self,
        *,
        role: Literal["listen", "connect"],
        address: str,
        port: int,
        island_id: int,
        element_count: int,
        wire_dtype: torch.dtype,
        chunk_bytes: int,
        socket_buffer_bytes: int,
        timeout_seconds: float,
        device: torch.device,
    ) -> None:
        self.role = role
        self.address = address
        self.port = port
        self.island_id = island_id
        self.element_count = element_count
        self.wire_dtype = wire_dtype
        self.dtype_code = (
            _DTYPE_BFLOAT16
            if wire_dtype == torch.bfloat16
            else _DTYPE_FLOAT32
        )
        self.chunk_bytes = chunk_bytes
        self.socket_buffer_bytes = socket_buffer_bytes
        self.timeout_seconds = timeout_seconds
        self.device = device
        self.payload_bytes = (
            element_count
            * torch.empty((), dtype=wire_dtype).element_size()
        )

        self.local = torch.empty(
            element_count,
            dtype=wire_dtype,
            pin_memory=True,
        )
        self.peer = torch.empty_like(self.local)
        self.peer_device = torch.empty(
            element_count,
            dtype=wire_dtype,
            device=device,
        )
        self.copy_stream = torch.cuda.Stream(device=device)

        self._condition = threading.Condition()
        self._pending: _PendingDelta | None = None
        self._result: PeerDelta | None = None
        self._reuse_event: torch.cuda.Event | None = None
        self._result_is_borrowed = False
        self._started = False
        self._stopping = False
        self._error: BaseException | None = None
        self._socket: socket.socket | None = None
        self._thread = threading.Thread(
            target=self._worker,
            name=f"mpsae-diloco-island-{island_id}",
            daemon=False,
        )
        self._thread.start()

    def start(self) -> None:
        deadline = time.monotonic() + self.timeout_seconds
        with self._condition:
            while not self._started and self._error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("DiLoCo peer start timed out")
                self._condition.wait(remaining)
            self._raise_worker_error()

    def idle(self) -> bool:
        with self._condition:
            self._raise_worker_error()
            return (
                self._pending is None
                and self._result is None
                and not self._result_is_borrowed
            )

    def submit(
        self,
        delta: torch.Tensor,
        metadata: DiLoCoDeltaMetadata,
    ) -> bool:
        with self._condition:
            self._raise_worker_error()
            if (
                self._pending is not None
                or self._result is not None
                or self._result_is_borrowed
            ):
                return False
            producer = torch.cuda.current_stream(self.device)
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_stream(producer)
                self.local.copy_(delta, non_blocking=True)
                ready = torch.cuda.Event()
                ready.record(self.copy_stream)
            self._pending = _PendingDelta(metadata, ready)
            self._condition.notify_all()
            return True

    def poll(self) -> PeerDelta | None:
        with self._condition:
            self._raise_worker_error()
            result = self._result
            if result is not None:
                self._result = None
                self._pending = None
                self._result_is_borrowed = True
                self._condition.notify_all()
            return result

    def wait(self) -> PeerDelta:
        deadline = time.monotonic() + self.timeout_seconds
        with self._condition:
            while self._result is None and self._error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("DiLoCo peer exchange timed out")
                self._condition.wait(remaining)
            self._raise_worker_error()
            result = self._result
            if result is None:
                raise RuntimeError("DiLoCo exchange completed without a result")
            self._result = None
            self._pending = None
            self._result_is_borrowed = True
            self._condition.notify_all()
            return result

    def release(self, consumed: torch.cuda.Event) -> None:
        with self._condition:
            self._reuse_event = consumed
            self._result_is_borrowed = False
            self._condition.notify_all()

    def close(self) -> BaseException | None:
        """Cancel any unmatched proposal and close at a training boundary.

        Inner learners do not necessarily reach another outer boundary before
        their wall-clock budgets expire.  One peer may therefore be blocked in
        a final send while the other has no matching delta to publish.  That
        proposal has not been adopted and is safe to cancel.  Connection-close
        errors observed while performing this explicit cancellation are
        returned for telemetry; protocol and CUDA errors remain fatal.
        """

        with self._condition:
            self._stopping = True
            stream = self._socket
            self._condition.notify_all()
        if stream is not None:
            try:
                stream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self._thread.join(timeout=self.timeout_seconds)
        if self._thread.is_alive():
            raise TimeoutError("asynchronous DiLoCo transport did not stop")
        error = self._error
        if error is not None and not isinstance(
            error,
            (BrokenPipeError, ConnectionError, EOFError),
        ):
            raise RuntimeError("asynchronous DiLoCo transport failed") from (
                error
            )
        return error

    def _raise_worker_error(self) -> None:
        if self._error is not None:
            raise RuntimeError("asynchronous DiLoCo transport failed") from (
                self._error
            )

    def _connect(self) -> socket.socket:
        if self.role == "listen":
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((self.address, self.port))
            listener.listen(1)
            listener.settimeout(self.timeout_seconds)
            stream, _ = listener.accept()
            listener.close()
        else:
            deadline = time.monotonic() + self.timeout_seconds
            stream = None
            while stream is None:
                try:
                    stream = socket.create_connection(
                        (self.address, self.port),
                        timeout=min(5.0, self.timeout_seconds),
                    )
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
        stream.settimeout(self.timeout_seconds)
        stream.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_SNDBUF,
            self.socket_buffer_bytes,
        )
        stream.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_RCVBUF,
            self.socket_buffer_bytes,
        )
        return stream

    def _hello(self, stream: socket.socket) -> None:
        frame = _Frame(
            _HELLO,
            self.dtype_code,
            self.island_id,
            0,
            0,
            0,
            0,
            0,
            self.element_count,
        )
        if self.role == "connect":
            stream.sendall(frame.encode())
            peer = _Frame.decode(_receive_exact(stream, _HEADER.size))
        else:
            peer = _Frame.decode(_receive_exact(stream, _HEADER.size))
            stream.sendall(frame.encode())
        if (
            peer.kind != _HELLO
            or peer.dtype_code != self.dtype_code
            or peer.element_count != self.element_count
            or peer.island_id == self.island_id
        ):
            raise RuntimeError("DiLoCo peers disagree on fixed transport shape")

    def _exchange(
        self,
        stream: socket.socket,
        pending: _PendingDelta,
    ) -> PeerDelta:
        pending.ready.synchronize()
        metadata = pending.metadata
        frame = _Frame(
            _DELTA,
            self.dtype_code,
            self.island_id,
            1 if metadata.terminal else 0,
            metadata.base_generation,
            metadata.inner_step_begin,
            metadata.inner_step_end,
            metadata.sample_count,
            self.element_count,
        )
        local_bytes = _tensor_bytes(self.local)
        peer_bytes = _tensor_bytes(self.peer)
        started = time.perf_counter()
        if self.role == "connect":
            stream.sendall(frame.encode())
            _send_payload(stream, local_bytes, self.chunk_bytes)
            peer_frame = _Frame.decode(
                _receive_exact(stream, _HEADER.size)
            )
            _receive_payload(stream, peer_bytes, self.chunk_bytes)
        else:
            peer_frame = _Frame.decode(
                _receive_exact(stream, _HEADER.size)
            )
            _receive_payload(stream, peer_bytes, self.chunk_bytes)
            stream.sendall(frame.encode())
            _send_payload(stream, local_bytes, self.chunk_bytes)
        if (
            peer_frame.kind != _DELTA
            or peer_frame.dtype_code != self.dtype_code
            or peer_frame.element_count != self.element_count
            or peer_frame.base_generation != metadata.base_generation
        ):
            raise RuntimeError("DiLoCo peers submitted incompatible generations")
        with torch.cuda.stream(self.copy_stream):
            reuse = self._reuse_event
            if reuse is not None:
                self.copy_stream.wait_event(reuse)
            self.peer_device.copy_(self.peer, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record(self.copy_stream)
        self._reuse_event = None
        return PeerDelta(
            values=self.peer_device,
            ready=ready,
            local_metadata=metadata,
            peer_metadata=DiLoCoDeltaMetadata(
                base_generation=peer_frame.base_generation,
                inner_step_begin=peer_frame.inner_step_begin,
                inner_step_end=peer_frame.inner_step_end,
                sample_count=peer_frame.sample_count,
                terminal=bool(peer_frame.terminal),
            ),
            exchange_seconds=time.perf_counter() - started,
        )

    def _worker(self) -> None:
        stream = None
        try:
            stream = self._connect()
            with self._condition:
                self._socket = stream
            self._hello(stream)
            with self._condition:
                self._started = True
                self._condition.notify_all()
            while True:
                with self._condition:
                    while self._pending is None and not self._stopping:
                        self._condition.wait()
                    if self._stopping:
                        return
                    pending = self._pending
                if pending is None:
                    continue
                result = self._exchange(stream, pending)
                with self._condition:
                    self._result = result
                    self._condition.notify_all()
                    while (
                        self._pending is pending
                        and not self._stopping
                    ):
                        self._condition.wait()
        except BaseException as error:
            with self._condition:
                if not self._stopping:
                    self._error = error
                self._condition.notify_all()
        finally:
            if stream is not None:
                stream.close()


def _parameter_layout(
    parameters: Iterable[torch.nn.Parameter],
) -> tuple[tuple[torch.nn.Parameter, ...], tuple[int, ...], int]:
    parameters = tuple(parameters)
    offsets = []
    element_count = 0
    for parameter in parameters:
        offsets.append(element_count)
        element_count += parameter.numel()
    return parameters, tuple(offsets), element_count


def _pack_parameters(
    parameters: tuple[torch.nn.Parameter, ...],
    offsets: tuple[int, ...],
    destination: torch.Tensor,
) -> None:
    destination_views = tuple(
        destination.narrow(0, offset, parameter.numel())
        for parameter, offset in zip(parameters, offsets)
    )
    source_views = tuple(
        parameter.detach().reshape(-1) for parameter in parameters
    )
    torch._foreach_copy_(destination_views, source_views)


def _parameter_views(
    source: torch.Tensor,
    parameters: tuple[torch.nn.Parameter, ...],
    offsets: tuple[int, ...],
) -> tuple[torch.Tensor, ...]:
    return tuple(
        source.narrow(0, offset, parameter.numel()).view_as(parameter)
        for parameter, offset in zip(parameters, offsets, strict=True)
    )


class DiLoCoIsland:
    """Synchronous outer optimizer around independent local learners.

    Full-model deltas are boundary-temporary.  Keeping them resident throughout
    the inner interval would charge sparse examples for outer-optimizer memory
    that performs no inner-loop work.
    """

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        *,
        rank: int,
        world_size: int,
        device: torch.device,
        configuration: dict[str, object],
        deployment: dict[str, object],
    ) -> None:
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.configuration = configuration
        self.parameters, self.offsets, element_count = _parameter_layout(
            parameters
        )
        parameter_dtype = self.parameters[0].dtype
        self.base = torch.empty(
            element_count,
            dtype=parameter_dtype,
            device="cpu",
            pin_memory=True,
        )
        self.local_sample_count = torch.empty(
            (), dtype=torch.int64, device=device
        )
        self.outer_velocity = (
            torch.zeros(
                element_count,
                dtype=parameter_dtype,
                device="cpu",
                pin_memory=True,
            )
            if rank == 0
            else None
        )
        self.pending_local_delta: torch.Tensor | None = None
        initial_base = torch.empty(
            element_count,
            dtype=parameter_dtype,
            device=device,
        )
        _pack_parameters(self.parameters, self.offsets, initial_base)
        self.base.copy_(initial_base)
        del initial_base

        self.base_generation = 0
        self.delta_step_begin = 0
        self.delta_example_begin = 0
        self.submitted_step_end = 0
        self.submitted_example_end = 0
        self.snapshot_live = False
        self.publications = 0
        self.adoptions = 0
        self.busy_boundaries = 0
        self.exchange_seconds = 0.0
        self.shutdown_canceled_proposal = False

        wire_dtype = (
            torch.bfloat16
            if configuration["wire_dtype"] == "bfloat16"
            else torch.float32
        )
        self.transport = (
            AsyncPeerDeltaTransport(
                role=deployment["role"],
                address=str(deployment["address"]),
                port=int(deployment["port"]),
                island_id=int(deployment["island_id"]),
                element_count=element_count,
                wire_dtype=wire_dtype,
                chunk_bytes=int(configuration["chunk_bytes"]),
                socket_buffer_bytes=int(
                    configuration["socket_buffer_bytes"]
                ),
                timeout_seconds=float(configuration["timeout_seconds"]),
                device=device,
            )
            if rank == 0
            else None
        )

    def start(self) -> None:
        if self.rank == 0:
            self.transport.start()
        if self.world_size > 1:
            distributed.barrier()

    def maybe_exchange(
        self,
        *,
        step_end: int,
        example_end: int,
    ) -> DiLoCoAdoption | None:
        interval = int(self.configuration["outer_interval_optimizer_steps"])
        if step_end % interval:
            return None
        published = self._publish(
            step_end=step_end,
            example_end=example_end,
        )
        if not published:
            self.busy_boundaries += 1
            return None
        return self._adopt(
            self.transport.wait() if self.rank == 0 else None
        )

    def finish(
        self,
        *,
        step_end: int,
        example_end: int,
    ) -> tuple[dict[str, object], ...]:
        """Close transport after the final completed inner/outer boundary."""

        if self.rank == 0:
            had_unadopted_proposal = self.snapshot_live
            self.transport.close()
            self.shutdown_canceled_proposal = had_unadopted_proposal
        if self.pending_local_delta is not None:
            self.pending_local_delta = None
        return ()

    def _publish(
        self,
        *,
        step_end: int,
        example_end: int,
        terminal: bool = False,
    ) -> bool:
        decision = torch.zeros(
            1,
            dtype=torch.int64,
            device=self.device,
        )
        if self.rank == 0:
            decision[0] = 1 if self.transport.idle() else 0
        if self.world_size > 1:
            distributed.broadcast(decision, src=0)
        if not bool(decision.item()):
            return False
        local_delta = torch.empty(
            self.base.shape,
            dtype=torch.float32,
            device=self.device,
        )
        _pack_parameters(
            self.parameters,
            self.offsets,
            local_delta,
        )
        base_device = torch.empty_like(local_delta)
        base_device.copy_(self.base, non_blocking=True)
        local_delta.sub_(base_device)
        del base_device
        self.local_sample_count.fill_(
            example_end - self.delta_example_begin
        )
        local_delta.mul_(self.local_sample_count)
        if self.world_size > 1:
            distributed.reduce(
                local_delta,
                dst=0,
                op=distributed.ReduceOp.SUM,
            )
            distributed.reduce(
                self.local_sample_count,
                dst=0,
                op=distributed.ReduceOp.SUM,
            )
        if self.rank == 0:
            local_delta.div_(self.local_sample_count.clamp_min(1))
        self.submitted_step_end = step_end
        self.submitted_example_end = example_end
        self.snapshot_live = True
        self.pending_local_delta = local_delta
        if self.rank == 0:
            island_sample_count = int(self.local_sample_count.item())
            self.transport.submit(
                local_delta,
                DiLoCoDeltaMetadata(
                    base_generation=self.base_generation,
                    inner_step_begin=self.delta_step_begin,
                    inner_step_end=step_end,
                    sample_count=island_sample_count,
                    terminal=terminal,
                ),
            )
        self.publications += 1
        return True

    def _adopt(
        self,
        result: PeerDelta | None,
    ) -> DiLoCoAdoption | None:
        aggregate = self.pending_local_delta
        if aggregate is None:
            raise RuntimeError("DiLoCo adoption has no published local delta")
        base_device = torch.empty(
            self.base.shape,
            dtype=self.base.dtype,
            device=self.device,
        )
        if self.rank == 0:
            if result is None:
                raise RuntimeError("DiLoCo leader adoption requires a peer delta")
            torch.cuda.current_stream(self.device).wait_event(result.ready)
            local_mass = float(result.local_metadata.sample_count)
            peer_mass = float(result.peer_metadata.sample_count)
            total_mass = local_mass + peer_mass
            aggregate.mul_(local_mass)
            if peer_mass:
                aggregate.add_(
                    result.values,
                    alpha=peer_mass,
                )
            if total_mass:
                aggregate.div_(total_mass)
            else:
                aggregate.zero_()
            momentum = float(self.configuration["outer_momentum"])
            learning_rate = float(
                self.configuration["outer_learning_rate"]
            )
            outer_velocity_device = torch.empty_like(base_device)
            base_device.copy_(self.base, non_blocking=True)
            outer_velocity_device.copy_(
                self.outer_velocity,
                non_blocking=True,
            )
            outer_velocity_device.mul_(momentum).add_(aggregate)
            base_device.add_(aggregate, alpha=learning_rate)
            base_device.add_(
                outer_velocity_device,
                alpha=learning_rate * momentum,
            )
            self.base.copy_(base_device, non_blocking=True)
            self.outer_velocity.copy_(
                outer_velocity_device,
                non_blocking=True,
            )
            del outer_velocity_device
        if self.world_size > 1:
            distributed.broadcast(base_device, src=0)
        if self.rank != 0:
            self.base.copy_(base_device, non_blocking=True)
        current_parameters = torch.empty_like(base_device)
        _pack_parameters(
            self.parameters,
            self.offsets,
            current_parameters,
        )
        current_parameters.neg_().add_(base_device)
        parameter_deltas = _parameter_views(
            current_parameters,
            self.parameters,
            self.offsets,
        )
        del base_device
        self.base_generation += 1
        self.delta_step_begin = self.submitted_step_end
        self.delta_example_begin = self.submitted_example_end
        self.snapshot_live = False
        self.adoptions += 1
        self.pending_local_delta = None
        telemetry = None
        if self.rank == 0:
            consumed = torch.cuda.Event()
            consumed.record(torch.cuda.current_stream(self.device))
            self.transport.release(consumed)
            self.exchange_seconds += result.exchange_seconds
            telemetry = {
                "base_generation": self.base_generation,
                "inner_step_begin": result.local_metadata.inner_step_begin,
                "inner_step_end": result.local_metadata.inner_step_end,
                "local_sample_count": result.local_metadata.sample_count,
                "peer_sample_count": result.peer_metadata.sample_count,
                "exchange_seconds": result.exchange_seconds,
            }
        del aggregate
        return DiLoCoAdoption(
            parameter_deltas=parameter_deltas,
            telemetry=telemetry,
        )

    def telemetry(self) -> dict[str, object]:
        return {
            "base_generation": self.base_generation,
            "publications": self.publications,
            "adoptions": self.adoptions,
            "busy_boundaries": self.busy_boundaries,
            "exchange_seconds": self.exchange_seconds,
            "shutdown_canceled_proposal": (
                self.shutdown_canceled_proposal
            ),
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "base": self.base.detach(),
            "outer_velocity": (
                None
                if self.outer_velocity is None
                else self.outer_velocity.detach()
            ),
            "base_generation": self.base_generation,
            "delta_step_begin": self.delta_step_begin,
            "delta_example_begin": self.delta_example_begin,
            "publications": self.publications,
            "adoptions": self.adoptions,
            "busy_boundaries": self.busy_boundaries,
            "exchange_seconds": self.exchange_seconds,
            "shutdown_canceled_proposal": (
                self.shutdown_canceled_proposal
            ),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.base.copy_(state["base"])
        if self.rank == 0:
            self.outer_velocity.copy_(state["outer_velocity"])
        self.base_generation = int(state["base_generation"])
        self.delta_step_begin = int(state["delta_step_begin"])
        self.delta_example_begin = int(state["delta_example_begin"])
        self.publications = int(state["publications"])
        self.adoptions = int(state["adoptions"])
        self.busy_boundaries = int(state["busy_boundaries"])
        self.exchange_seconds = float(state["exchange_seconds"])
        self.shutdown_canceled_proposal = bool(
            state["shutdown_canceled_proposal"]
        )


__all__ = [
    "AsyncPeerDeltaTransport",
    "DiLoCoAdoption",
    "DiLoCoDeltaMetadata",
    "DiLoCoIsland",
    "PeerDelta",
]
