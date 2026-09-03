"""Resolved-once runtime for one frozen epsilon-ZTC estimator model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.task_basis_checkpoint_state import bind_task_basis_checkpoint_envelope
from codec.task_basis_configuration import dtype_from_name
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
from src.dnn.modules.task_basis_tokenizer import TaskBasisSpectralTokenizer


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
    "FrozenEpsilonZTCOnlineRuntime",
    "open_frozen_epsilon_ztc_online_runtime",
]
