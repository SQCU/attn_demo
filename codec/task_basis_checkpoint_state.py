"""Source-neutral checkpoint model-state validation and receipts."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, NamedTuple, TypeAlias

import torch
from torch.utils._pytree import tree_leaves

from src.artifact_publication import atomic_binary_publication
from codec.task_basis_formats import (
    TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT,
    TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE,
    TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT,
    TASK_BASIS_CHECKPOINT_FORMAT,
    TASK_BASIS_MODEL_STATE_SCOPE,
    TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
)
from codec.task_basis_autoembedding import (
    PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES,
)
from src.data.immutable_artifact_identity import canonical_json_sha256


def task_basis_training_contract(
    configuration: Mapping[str, object],
) -> dict[str, object]:
    """Retain every resolved operand that determines one optimizer run."""

    match configuration:
        case {
            "name": str() as name,
            "model": Mapping() as model,
            "training": Mapping() as training,
            "execution": Mapping() as execution,
            "task_basis_source_members": Mapping() as source_members,
            "population": {"training": Mapping() as population},
        }:
            return {
                "name": name,
                "model": model,
                "training": training,
                "execution": execution,
                "task_basis_source_members": source_members,
                "population": population,
            }
        case malformed:
            raise TypeError(
                f"unsupported resolved task-basis training contract {malformed!r}"
            )


TaskBasisCheckpointPolicy: TypeAlias = Literal[
    "complete_autoencoder",
    "production_autoembedding",
]


class CheckpointModelStateFiniteness(NamedTuple):
    floating_tensor_count: int
    floating_element_count: int
    nonfinite_tensor_count: int
    nonfinite_element_count: int


class TaskBasisCheckpointTensorState(NamedTuple):
    model_state: Mapping[str, object]
    optimizer_state: Mapping[str, object]


class TaskBasisCheckpointSnapshot:
    """Retain the last committed update in reusable device-owned tensor storage."""

    def __init__(self, state: TaskBasisCheckpointTensorState) -> None:
        self._buffers = tuple(
            torch.empty_like(value) for value in tree_leaves(state)
            if isinstance(value, torch.Tensor)
        )
        self.capture(state)

    @torch.no_grad()
    def capture(self, state: TaskBasisCheckpointTensorState) -> None:
        tensors = tuple(value for value in tree_leaves(state)
                        if isinstance(value, torch.Tensor))
        torch._foreach_copy_(self._buffers, tensors)
        # Keep state_dict attributes (including _metadata), optimizer scalar
        # state and mapping structure. Only tensor storage is substituted.
        self.state = deepcopy(state, memo={
            id(value): buffer for value, buffer in zip(tensors, self._buffers, strict=True)
        })


class BoundTaskBasisCheckpoint(NamedTuple):
    """One verified checkpoint envelope reduced to its live authorities."""

    policy: TaskBasisCheckpointPolicy
    configuration_reference: str
    training_state: Mapping[str, object]
    training_contract: Mapping[str, object]
    model_state: Mapping[str, object]
    training_contract_sha256: str
    model_configuration_sha256: str
    finiteness: CheckpointModelStateFiniteness


def task_basis_checkpoint_policy(
    configuration: Mapping[str, object],
) -> TaskBasisCheckpointPolicy:
    """Select the checkpoint interpretation authored by training config."""

    match configuration:
        case {
            "training": {
                "policy": (
                    "complete_autoencoder" | "production_autoembedding"
                ) as policy
            }
        }:
            return policy
        case {"training": {"policy": unsupported}}:
            raise ValueError(
                f"unsupported task-basis checkpoint policy: {unsupported!r}"
            )
        case malformed:
            raise TypeError(
                "task-basis configuration lacks a literal checkpoint policy: "
                f"{malformed!r}"
            )


def task_basis_telemetry_record_format(
    policy: TaskBasisCheckpointPolicy,
) -> str:
    """Return the telemetry relation authored by one training policy."""

    match policy:
        case "complete_autoencoder":
            return TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT
        case "production_autoembedding":
            return TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT
        case unsupported:
            raise TypeError(f"unsupported training policy: {unsupported!r}")


class TaskBasisCheckpointPublication:
    """One bounded CPU snapshot and durable writer owned by a training run."""

    def __init__(self, directory: Path, envelope: Mapping[str, object]) -> None:
        self.directory = directory
        self.envelope = envelope
        self._writer = ThreadPoolExecutor(max_workers=1)
        self._pending = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        try:
            if self._pending is not None:
                self._pending.result()
        finally:
            self._writer.shutdown(wait=True)

    def publish(self, path: Path, payload: Mapping[str, object]) -> Path:
        if self._pending is not None:
            self._pending.result()
        # Snapshot on the producing streams before later optimizer mutations.
        # Only the writer waits for D2H completion; training can enqueue its
        # next work while serialization and durable filesystem flush proceed.
        tensors = {id(value): value for value in tree_leaves(payload)
                   if isinstance(value, torch.Tensor)}
        copies = tuple(torch.empty_like(value, device="cpu", pin_memory=True)
                       for value in tensors.values())
        torch._foreach_copy_(copies, tuple(tensors.values()), non_blocking=True)
        events = []
        for device in dict.fromkeys(value.device for value in tensors.values() if value.is_cuda):
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
            events.append(event)
        snapshot = deepcopy(payload, memo=dict(zip(tensors, copies, strict=True)))
        self._pending = self._writer.submit(self._write, path, snapshot, tuple(events))
        return path

    @staticmethod
    def _write(path: Path, snapshot, events) -> None:
        for event in events:
            event.synchronize()
        with atomic_binary_publication(path) as stream:
            torch.save(snapshot, stream)


def task_basis_checkpoint_publication(
    directory: str | Path,
    checkpoint_format: str,
    model_state_scope: str,
    configuration: Mapping[str, object],
    configuration_reference: str,
    **additional_envelope: object,
) -> TaskBasisCheckpointPublication:
    """Bind one checkpoint series' immutable envelope fields once."""

    contract = task_basis_training_contract(configuration)
    return TaskBasisCheckpointPublication(
        Path(directory),
        {
            **additional_envelope,
            "format": checkpoint_format,
            "model_state_scope": model_state_scope,
            "configuration": configuration,
            "configuration_reference": configuration_reference,
            "training_contract": contract,
            "training_contract_sha256": canonical_json_sha256(contract),
        },
    )


def publish_task_basis_checkpoint(
    publication: TaskBasisCheckpointPublication,
    checkpoint_label: str,
    model_state: Mapping[str, object],
    optimizer_state: Mapping[str, object],
    *,
    step: int,
    training_seconds: float,
    presented_documents: int,
    presented_documents_by_source: Mapping[str, int],
    **policy_state: object,
) -> Path:
    """Publish one initial, middle, or final checkpoint from shared identity."""

    path = publication.directory / f"{checkpoint_label}.pt"
    return publication.publish(path, {
        **publication.envelope,
        "model_state": model_state,
        "optimizer_state": optimizer_state,
        "training_state": {
            **policy_state,
            "step": step,
            "training_seconds": training_seconds,
            "presented_documents": presented_documents,
            "presented_documents_by_source": dict(presented_documents_by_source),
        },
    })


def _finite_checkpoint_model_state(
    model_state: Mapping[str, object],
) -> CheckpointModelStateFiniteness:
    """Return a compact receipt after validating every state value."""

    floating_tensor_count = 0
    floating_element_count = 0
    nonfinite_tensor_count = 0
    nonfinite_element_count = 0
    for value in model_state.values():
        match value:
            case torch.Tensor() as tensor:
                match torch.is_floating_point(tensor):
                    case True:
                        floating_tensor_count += 1
                        floating_element_count += tensor.numel()
                        tensor_nonfinite = int(
                            torch.logical_not(torch.isfinite(tensor))
                            .count_nonzero()
                        )
                        match tensor_nonfinite:
                            case 0:
                                pass
                            case _:
                                nonfinite_tensor_count += 1
                                nonfinite_element_count += tensor_nonfinite
                    case False:
                        pass
            case unsupported:
                raise TypeError(
                    "checkpoint model state contains a non-tensor value "
                    f"{unsupported!r}"
                )
    receipt = CheckpointModelStateFiniteness(
        floating_tensor_count,
        floating_element_count,
        nonfinite_tensor_count,
        nonfinite_element_count,
    )
    match receipt.nonfinite_element_count:
        case 0:
            return receipt
        case _:
            raise ValueError(
                "checkpoint model state is non-finite: "
                f"{receipt.nonfinite_tensor_count} tensors contain "
                f"{receipt.nonfinite_element_count} non-finite elements"
            )


def bind_task_basis_checkpoint_envelope(
    envelope: Mapping[str, object],
    policy: TaskBasisCheckpointPolicy,
) -> BoundTaskBasisCheckpoint:
    """Reduce common envelope identity before selecting its strict policy type."""

    match envelope:
        case {
            "format": str() as checkpoint_format,
            "model_state_scope": str() as model_state_scope,
            "model_state": Mapping() as model_state,
            "configuration_reference": str() as configuration_reference,
            "training_state": Mapping() as training_state,
            "training_contract": Mapping() as training_contract,
            "training_contract_sha256": str() as retained_contract_sha256,
        }:
            pass
        case malformed:
            raise TypeError(
                "task-basis checkpoint lacks required report metadata, model "
                f"state, or retained training contract: {malformed!r}"
            )
    match training_contract:
        case {"model": Mapping() as model_configuration}:
            pass
        case malformed:
            raise TypeError(
                "task-basis checkpoint training contract has no model "
                f"mapping: {malformed!r}"
            )
    computed_contract_sha256 = canonical_json_sha256(training_contract)
    match policy:
        case "complete_autoencoder":
            expected_format = TASK_BASIS_CHECKPOINT_FORMAT
            expected_scope = TASK_BASIS_MODEL_STATE_SCOPE
        case "production_autoembedding":
            expected_format = TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT
            expected_scope = TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE
        case unsupported:
            raise TypeError(f"unsupported checkpoint policy {unsupported!r}")
    match (
        checkpoint_format == expected_format,
        model_state_scope == expected_scope,
        retained_contract_sha256 == computed_contract_sha256,
    ):
        case True, True, True:
            pass
        case _:
            raise ValueError(
                "task-basis checkpoint format, model-state scope, or retained "
                "training contract digest is invalid"
            )
    fields = (
        configuration_reference,
        training_state,
        training_contract,
        model_state,
        computed_contract_sha256,
        canonical_json_sha256(model_configuration),
        _finite_checkpoint_model_state(model_state),
    )
    match policy:
        case "complete_autoencoder":
            return BoundTaskBasisCheckpoint(policy, *fields)
        case "production_autoembedding":
            covered_prefixes = tuple(
                prefix
                for prefix in PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES
                if any(
                    name.startswith(f"{prefix}.") for name in model_state
                )
            )
            unsupported_names = tuple(
                name
                for name in model_state
                if not any(
                    name.startswith(f"{prefix}.")
                    for prefix in PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES
                )
            )
            match covered_prefixes, unsupported_names:
                case prefixes, () if (
                    prefixes == PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES
                ):
                    return BoundTaskBasisCheckpoint(policy, *fields)
                case malformed:
                    raise ValueError(
                        "production autoembedding state does not bind exactly "
                        f"the four affine-module prefixes: {malformed!r}"
                    )


def load_task_basis_checkpoint(
    path: str | Path,
    policy: TaskBasisCheckpointPolicy,
) -> BoundTaskBasisCheckpoint:
    """Load one envelope once before its strict policy reduction."""

    source = Path(path).expanduser().resolve()
    envelope = torch.load(source, map_location="cpu", weights_only=True)
    match envelope:
        case Mapping():
            return bind_task_basis_checkpoint_envelope(envelope, policy)
        case malformed:
            raise TypeError(
                f"task-basis checkpoint envelope is not a mapping: {malformed!r}"
            )


__all__ = [
    "BoundTaskBasisCheckpoint",
    "CheckpointModelStateFiniteness",
    "TaskBasisCheckpointPublication",
    "TaskBasisCheckpointTensorState",
    "TaskBasisCheckpointSnapshot",
    "TaskBasisCheckpointPolicy",
    "bind_task_basis_checkpoint_envelope",
    "load_task_basis_checkpoint",
    "publish_task_basis_checkpoint",
    "task_basis_checkpoint_policy",
    "task_basis_checkpoint_publication",
    "task_basis_telemetry_record_format",
    "task_basis_training_contract",
]
