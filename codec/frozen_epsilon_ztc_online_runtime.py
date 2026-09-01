"""Resolved-once runtime for one frozen epsilon-ZTC estimator model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.task_basis_checkpoint_state import finite_checkpoint_model_state
from codec.task_basis_configuration import DTYPES
from codec.task_basis_formats import TASK_BASIS_CHECKPOINT_FORMAT
from codec.task_basis_training_contract import (
    task_basis_training_contract_sha256,
)
from src.data.dataset_service import DatasetDiscoveryConfig
from src.data.header import (
    FrozenEpsilonZTCModelArtifactCatalog,
    FrozenEpsilonZTCModelArtifactReference,
    FrozenEpsilonZTCModelAuthority,
    canonical_json_sha256,
    load_verified_frozen_epsilon_ztc_checkpoint_envelope,
    open_frozen_epsilon_ztc_model_artifact_catalog,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
    task_basis_source_members_from_mapping,
)
from src.dnn.modules.task_basis_tokenizer import TaskBasisSpectralTokenizer


class FrozenEpsilonZTCOnlineRuntime(NamedTuple):
    """Separate model and retained preconditioning authority for online fields.

    This product has no document identities or finite identity catalog.  Once
    resolved, its estimator can consume full-frontier documents for arbitrary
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
    match envelope:
        case {
            "format": str() as checkpoint_format,
            "model_state": Mapping() as model_state,
            "training_contract": Mapping() as training_contract,
            "training_contract_sha256": str() as retained_contract_digest,
        }:
            model_configuration = training_contract.get("model")
        case malformed:
            raise TypeError(
                "frozen epsilon-ZTC checkpoint lacks its retained model and "
                f"training contract: {malformed!r}"
            )
    match model_configuration:
        case Mapping() as model_values:
            computed_contract_digest = task_basis_training_contract_sha256(
                training_contract
            )
            computed_model_digest = canonical_json_sha256(model_values)
            finite_checkpoint_model_state(model_state)
        case unsupported:
            raise TypeError(
                "frozen epsilon-ZTC training contract has no model mapping: "
                f"{unsupported!r}"
            )
    match (
        checkpoint_format == TASK_BASIS_CHECKPOINT_FORMAT,
        retained_contract_digest == computed_contract_digest,
        authority.training_contract_sha256 == computed_contract_digest,
        authority.model_configuration_sha256 == computed_model_digest,
    ):
        case True, True, True, True:
            return training_contract, model_values, model_state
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

    # Keep the artifact/runtime product importable by source operations.  The
    # experiment module itself imports those operations, so its sole model
    # constructor is resolved only when this opener is actually called.
    from codec.task_basis_experiment import build_task_basis_codec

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
            dtype=DTYPES[str(model_configuration["dtype"])],
        )
        model.load_state_dict(model_state, strict=True)
    model.eval()
    finite_checkpoint_model_state(model.state_dict())
    return FrozenEpsilonZTCOnlineRuntime(
        artifact.manifest.model,
        artifact,
        model,
        training_contract,
        source_members,
    )


__all__ = [
    "FrozenEpsilonZTCOnlineRuntime",
    "open_frozen_epsilon_ztc_online_runtime",
]
