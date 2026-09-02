"""Pure-data identity for one resolved task-basis training contract."""

from __future__ import annotations

from collections.abc import Mapping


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


__all__ = [
    "task_basis_training_contract",
]
