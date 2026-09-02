"""Source-neutral checkpoint model-state validation and receipts."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import torch

from src.artifact_publication import publish_file_atomic
from codec.task_basis_formats import (
    TASK_BASIS_CHECKPOINT_FORMAT,
    TASK_BASIS_MODEL_STATE_SCOPE,
)
from codec.task_basis_training_contract import task_basis_training_contract_sha256
from src.data.immutable_artifact_identity import canonical_json_sha256


class CheckpointModelStateFiniteness(NamedTuple):
    floating_tensor_count: int
    floating_element_count: int
    nonfinite_tensor_count: int
    nonfinite_element_count: int


class BoundTaskBasisCheckpoint(NamedTuple):
    """One verified checkpoint envelope reduced to its live authorities."""

    envelope: Mapping[str, object]
    training_contract: Mapping[str, object]
    model_configuration: Mapping[str, object]
    model_state: Mapping[str, object]
    training_contract_sha256: str
    model_configuration_sha256: str
    finiteness: CheckpointModelStateFiniteness


def publish_checkpoint_envelope(
    path: str | Path,
    envelope: Mapping[str, object],
) -> None:
    """Serialize any declared checkpoint envelope through one durable owner."""

    publish_file_atomic(path, lambda stream: torch.save(envelope, stream))


def checkpoint_model_state_finiteness_mapping(
    receipt: CheckpointModelStateFiniteness,
) -> dict[str, int]:
    """Serialize the one retained checkpoint-finiteness receipt."""

    return dict(receipt._asdict())


def finite_checkpoint_model_state(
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
) -> BoundTaskBasisCheckpoint:
    """Bind format, contract, model configuration, and finite model state once."""

    match envelope:
        case {
            "format": str() as checkpoint_format,
            "model_state_scope": str() as model_state_scope,
            "model_state": Mapping() as model_state,
            "training_contract": Mapping() as training_contract,
            "training_contract_sha256": str() as retained_contract_sha256,
        }:
            pass
        case malformed:
            raise TypeError(
                "task-basis checkpoint lacks its model state and retained "
                f"training contract: {malformed!r}"
            )
    match training_contract:
        case {"model": Mapping() as model_configuration}:
            pass
        case malformed:
            raise TypeError(
                "task-basis checkpoint training contract has no model "
                f"mapping: {malformed!r}"
            )
    computed_contract_sha256 = task_basis_training_contract_sha256(
        training_contract
    )
    match (
        checkpoint_format == TASK_BASIS_CHECKPOINT_FORMAT,
        model_state_scope == TASK_BASIS_MODEL_STATE_SCOPE,
        retained_contract_sha256 == computed_contract_sha256,
    ):
        case True, True, True:
            pass
        case _:
            raise ValueError(
                "task-basis checkpoint format, model-state scope, or retained "
                "training contract digest is invalid"
            )
    return BoundTaskBasisCheckpoint(
        envelope,
        training_contract,
        model_configuration,
        model_state,
        computed_contract_sha256,
        canonical_json_sha256(model_configuration),
        finite_checkpoint_model_state(model_state),
    )


def load_task_basis_checkpoint_envelope(
    path: str | Path,
) -> Mapping[str, object]:
    """Load a checkpoint through the sole safe envelope deserializer."""

    source = Path(path).expanduser().resolve()
    envelope = torch.load(source, map_location="cpu", weights_only=True)
    match envelope:
        case Mapping():
            bind_task_basis_checkpoint_envelope(envelope)
            return envelope
        case malformed:
            raise TypeError(
                f"task-basis checkpoint envelope is not a mapping: {malformed!r}"
            )


__all__ = [
    "BoundTaskBasisCheckpoint",
    "CheckpointModelStateFiniteness",
    "bind_task_basis_checkpoint_envelope",
    "checkpoint_model_state_finiteness_mapping",
    "finite_checkpoint_model_state",
    "load_task_basis_checkpoint_envelope",
    "publish_checkpoint_envelope",
]
