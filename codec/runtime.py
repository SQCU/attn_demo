"""Named tensor arrival transport and frozen epsilon-ZTC online runtime."""


from __future__ import annotations


from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import torch
from de_fault_transformer.arrival import Arrival
from de_fault_transformer.cuda_arrival import (
    CudaDoubleBufferedArrivalPublisher,
)

from src.data.header import (
    DatasetDiscoveryConfig,
    FrozenEpsilonZTCModelArtifactCatalog,
    FrozenEpsilonZTCModelArtifactReference,
    FrozenEpsilonZTCModelAuthority,
    load_verified_frozen_epsilon_ztc_checkpoint_envelope,
    open_frozen_epsilon_ztc_model_artifact_catalog,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
    task_basis_source_members_from_mapping,
)
from src.dnn.modules.task_basis_modules import TaskBasisSpectralTokenizer


# --- named_tensor_arrival ---

class _NamedTensorSpan(NamedTuple):
    name: str
    integer: bool
    start: int
    stop: int


class NamedTensorArrival(NamedTuple):
    """Two exact-typed host arrivals and their original named layout."""

    spans: tuple[_NamedTensorSpan, ...]
    integers: Arrival[torch.Tensor]
    floating: Arrival[torch.Tensor]


class _TypedTensorArrival(NamedTuple):
    integers: Arrival[torch.Tensor]
    floating: Arrival[torch.Tensor]


class _TypedTensorPublication(NamedTuple):
    context: object
    layout: object
    arrival: _TypedTensorArrival


class TypedTensorReceipt(NamedTuple):
    """One caller-owned context/layout plus its consumed typed host tensors."""

    context: object
    layout: object
    integers: torch.Tensor
    floating: torch.Tensor


class _CudaTypedTensorArrivalPublisher:
    """Own the two exact-typed CUDA arrival slabs used by every publisher."""

    __slots__ = ("_device", "_floating_backend", "_floating_dtype", "_integer_backend")

    def __init__(
        self,
        device: torch.device,
        floating_dtype: torch.dtype,
    ) -> None:
        self._device = device
        self._floating_dtype = floating_dtype
        self._integer_backend = None
        self._floating_backend = None

    def _allocate(self, integer_length: int, floating_length: int) -> None:
        self._integer_backend = CudaDoubleBufferedArrivalPublisher(
            shape=(integer_length,),
            dtype=torch.int64,
            device=self._device,
        )
        self._floating_backend = CudaDoubleBufferedArrivalPublisher(
            shape=(floating_length,),
            dtype=self._floating_dtype,
            device=self._device,
        )

    def acquire(self, integer_length: int, floating_length: int):
        desired_shapes = (
            torch.Size((integer_length,)),
            torch.Size((floating_length,)),
        )
        match self._integer_backend, self._floating_backend:
            case None, None:
                self._allocate(integer_length, floating_length)
            case (
                CudaDoubleBufferedArrivalPublisher() as integers,
                CudaDoubleBufferedArrivalPublisher() as floating,
            ) if (integers.shape, floating.shape) != desired_shapes:
                match integers.leased, floating.leased:
                    case 0, 0:
                        self._allocate(integer_length, floating_length)
                    case _:
                        return None
            case (
                CudaDoubleBufferedArrivalPublisher(),
                CudaDoubleBufferedArrivalPublisher(),
            ):
                pass
            case malformed:
                raise RuntimeError(
                    f"typed arrival publisher lost one backend {malformed!r}"
                )
        integer_write = self._integer_backend.try_acquire()
        match integer_write:
            case None:
                return None
            case _:
                pass
        floating_write = self._floating_backend.try_acquire()
        match floating_write:
            case None:
                integer_write.cancel()
                return None
            case _:
                return integer_write, floating_write

    @staticmethod
    def publish(writes, producer_stream) -> _TypedTensorArrival:
        integer_write, floating_write = writes
        return _TypedTensorArrival(
            integer_write.publish(producer_stream=producer_stream),
            floating_write.publish(producer_stream=producer_stream),
        )


class CudaTypedTensorArrivalQueue:
    """Own typed publication, backpressure, and terminal host consumption."""

    __slots__ = ("_pending", "_publisher", "_receipts")

    def __init__(self, device: torch.device, floating_dtype: torch.dtype) -> None:
        self._publisher = _CudaTypedTensorArrivalPublisher(
            device,
            floating_dtype,
        )
        self._pending: deque[_TypedTensorPublication] = deque()
        self._receipts: list[TypedTensorReceipt] = []

    def _consume_oldest(self) -> None:
        if not self._pending:
            raise RuntimeError(
                "typed tensor publisher reported backpressure without "
                "a live arrival"
            )
        publication = self._pending.popleft()
        self._receipts.append(
            TypedTensorReceipt(
                publication.context,
                publication.layout,
                publication.arrival.integers.wait_consume(torch.Tensor.clone),
                publication.arrival.floating.wait_consume(torch.Tensor.clone),
            )
        )

    def acquire(self, integer_length: int, floating_length: int):
        writes = self._publisher.acquire(integer_length, floating_length)
        while writes is None:
            self._consume_oldest()
            writes = self._publisher.acquire(integer_length, floating_length)
        return writes

    def publish(
        self,
        context: object,
        layout: object,
        writes,
        producer_stream,
    ) -> None:
        self._pending.append(
            _TypedTensorPublication(
                context,
                layout,
                self._publisher.publish(writes, producer_stream),
            )
        )

    def take_ready_receipts(self) -> tuple[TypedTensorReceipt, ...]:
        ready = tuple(self._receipts)
        self._receipts.clear()
        return ready

    def finish(self) -> tuple[TypedTensorReceipt, ...]:
        while self._pending:
            self._consume_oldest()
        return self.take_ready_receipts()


class CudaNamedTensorArrivalPublisher:
    """Publish named integer and floating tensors without dtype erasure."""

    __slots__ = ("_device", "_publisher")

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._publisher = _CudaTypedTensorArrivalPublisher(
            device,
            torch.float32,
        )

    def publish(
        self,
        values: Sequence[tuple[str, torch.Tensor]],
        *,
        producer_stream: Any | None = None,
    ) -> NamedTensorArrival | None:
        integer_length = 0
        floating_length = 0
        spans = []
        integer_sources = []
        floating_sources = []
        for name, value in values:
            source = value.detach().reshape(-1)
            match source.dtype.is_floating_point:
                case True:
                    start = floating_length
                    floating_length += source.numel()
                    floating_sources.append(source)
                    spans.append(
                        _NamedTensorSpan(name, False, start, floating_length)
                    )
                case False:
                    start = integer_length
                    integer_length += source.numel()
                    integer_sources.append(source)
                    spans.append(
                        _NamedTensorSpan(name, True, start, integer_length)
                    )
        writes = self._publisher.acquire(integer_length, floating_length)
        match writes:
            case None:
                return None
            case (integer_write, floating_write):
                pass
        stream = (
            producer_stream
            if producer_stream is not None
            else torch.cuda.current_stream(self._device)
        )
        with torch.cuda.stream(stream):
            if integer_sources:
                torch.cat(
                    tuple(value.to(torch.int64) for value in integer_sources),
                    out=integer_write.tensor,
                )
            if floating_sources:
                torch.cat(
                    tuple(value.to(torch.float32) for value in floating_sources),
                    out=floating_write.tensor,
                )
        arrivals = self._publisher.publish(writes, stream)
        return NamedTensorArrival(tuple(spans), *arrivals)


def consume_named_tensor_arrival(
    arrival: NamedTensorArrival,
) -> dict[str, tuple[float | int, ...]]:
    """Consume both typed slabs and reconstruct the original named tensors."""

    integers = arrival.integers.wait_consume(torch.Tensor.clone).tolist()
    floating = arrival.floating.wait_consume(torch.Tensor.clone).tolist()
    return {
        span.name: tuple(
            int(value) if span.integer else float(value)
            for value in (integers if span.integer else floating)[
                span.start : span.stop
            ]
        )
        for span in arrival.spans
    }


# --- frozen_epsilon_ztc_online_runtime ---

class FrozenEpsilonZTCOnlineRuntime(NamedTuple):
    """Separate model and retained preconditioning authority for online fields.

    This product has no document identities or finite identity catalog.  Once
    resolved, its estimator can consume packed present-edge inputs for arbitrary
    source identities admitted by the retained source-member contracts.
    """

    authority: FrozenEpsilonZTCModelAuthority
    artifact: FrozenEpsilonZTCModelArtifactCatalog
    model: TaskBasisSpectralTokenizer
    retained_training_contract: Mapping[str, object]
    retained_source_members: tuple[TaskBasisSourceMember, ...]


def _bound_frozen_epsilon_ztc_checkpoint_contract(
    envelope: Mapping[str, object],
    authority: FrozenEpsilonZTCModelAuthority,
) -> tuple[Mapping[str, object], Mapping[str, object], Mapping[str, object]]:
    from codec.experiment import bind_task_basis_checkpoint_envelope

    bound = bind_task_basis_checkpoint_envelope(
        envelope,
        "complete_autoencoder",
    )
    match (
        authority.training_contract_sha256 == bound.training_contract_sha256,
        authority.model_configuration_sha256
        == bound.model_configuration_sha256,
    ):
        case True, True:
            return (
                bound.training_contract,
                bound.training_contract["model"],
                bound.model_state,
            )
        case _:
            raise ValueError(
                "frozen epsilon-ZTC checkpoint format or retained authority "
                "does not match its verified artifact"
            )


def open_frozen_epsilon_ztc_online_runtime(
    reference: FrozenEpsilonZTCModelArtifactReference,
    discovery_configuration: DatasetDiscoveryConfig,
    *,
    device: torch.device | str,
) -> FrozenEpsilonZTCOnlineRuntime:
    """Resolve one immutable artifact and instantiate one separate eval model."""

    # Keep runtime at Layer 0 so source operations and presentation can import
    # it directly without cycles; resolve experiment helpers only on open.
    from codec.experiment import build_task_basis_codec, dtype_from_name

    target = torch.device(device)
    artifact = open_frozen_epsilon_ztc_model_artifact_catalog(
        reference,
        discovery_configuration,
    )
    envelope = load_verified_frozen_epsilon_ztc_checkpoint_envelope(
        artifact,
        pin_memory=target.type == "cuda",
    )
    training_contract, model_configuration, model_state = (
        _bound_frozen_epsilon_ztc_checkpoint_contract(
            envelope,
            artifact.manifest.model,
        )
    )
    source_members = task_basis_source_members_from_mapping(training_contract)
    rng_devices = (
        list(range(torch.cuda.device_count()))
        if target.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=rng_devices):
        model = build_task_basis_codec(
            model_configuration,
            device=target,
            dtype=dtype_from_name(
                model_configuration["dtype"], "frozen model dtype"
            ),
        )
        model.load_state_dict(model_state, strict=True)
    model.eval()
    return FrozenEpsilonZTCOnlineRuntime(
        artifact.manifest.model,
        artifact,
        model,
        training_contract,
        source_members,
    )


__all__ = [
    "CudaNamedTensorArrivalPublisher",
    "CudaTypedTensorArrivalQueue",
    "FrozenEpsilonZTCOnlineRuntime",
    "NamedTensorArrival",
    "TypedTensorReceipt",
    "consume_named_tensor_arrival",
    "open_frozen_epsilon_ztc_online_runtime",
]
