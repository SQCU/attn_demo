"""Pure-data identity for one resolved task-basis training contract."""

from __future__ import annotations

from collections.abc import Mapping

from src.data.header import canonical_json_sha256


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
                "model": dict(model),
                "training": dict(training),
                "execution": dict(execution),
                "task_basis_source_members": dict(source_members),
                "population": dict(population),
            }
        case malformed:
            raise TypeError(
                f"unsupported resolved task-basis training contract {malformed!r}"
            )


def task_basis_training_contract_sha256(
    contract: Mapping[str, object],
) -> str:
    return canonical_json_sha256(contract)


__all__ = [
    "task_basis_training_contract",
    "task_basis_training_contract_sha256",
]
