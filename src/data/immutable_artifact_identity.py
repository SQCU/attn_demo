"""Canonical digests for explicit immutable artifact products."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import NamedTuple

class FrozenEpsilonZTCModelAuthority(NamedTuple):
    """Exact code, checkpoint, and resolved model identities of one producer."""

    producer_revision: str
    checkpoint_sha256: str
    training_contract_sha256: str
    model_configuration_sha256: str


def frozen_epsilon_ztc_model_authority_from_mapping(
    values: Mapping[str, object],
) -> FrozenEpsilonZTCModelAuthority:
    """Parse the one strict model-authority product shared by frozen artifacts."""

    match values:
        case {
            "producer_revision": str() as producer_revision,
            "checkpoint_sha256": str() as checkpoint_sha256,
            "training_contract_sha256": str() as training_contract_sha256,
            "model_configuration_sha256": str() as model_configuration_sha256,
            **remaining,
        }:
            match tuple(remaining):
                case () if (
                    len(producer_revision) in (40, 64)
                    and all(
                        character in "0123456789abcdef"
                        for character in producer_revision
                    )
                    and valid_sha256_identity(checkpoint_sha256)
                    and valid_sha256_identity(training_contract_sha256)
                    and valid_sha256_identity(model_configuration_sha256)
                ):
                    return FrozenEpsilonZTCModelAuthority(
                        producer_revision,
                        checkpoint_sha256,
                        training_contract_sha256,
                        model_configuration_sha256,
                    )
    raise TypeError(f"unsupported frozen epsilon-ZTC model authority {values!r}")


def canonical_json_sha256(values: object) -> str:
    """Hash one exact JSON product with mapping order removed."""

    payload = json.dumps(
        values,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def valid_sha256_identity(value: str) -> bool:
    """Return whether text is one canonical lowercase SHA-256 identity."""

    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _immutable_source_member_semantic_authority(value: object) -> object:
    """Remove dataset-service transport from immutable source semantics."""

    match value:
        case Mapping() as values:
            return {
                key: _immutable_source_member_semantic_authority(member)
                for key, member in values.items()
                if key not in ("discovery", "donor_discovery")
            }
        case list() as values:
            return [
                _immutable_source_member_semantic_authority(member)
                for member in values
            ]
        case tuple() as values:
            return tuple(
                _immutable_source_member_semantic_authority(member)
                for member in values
            )
        case literal:
            return literal


def immutable_source_member_authority_sha256(
    values: Mapping[str, object],
) -> str:
    """Hash source semantics without replica-discovery deployment operands."""

    return canonical_json_sha256(
        _immutable_source_member_semantic_authority(values)
    )


__all__ = [
    "FrozenEpsilonZTCModelAuthority",
    "canonical_json_sha256",
    "frozen_epsilon_ztc_model_authority_from_mapping",
    "immutable_source_member_authority_sha256",
    "valid_sha256_identity",
]
