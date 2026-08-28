"""Permutation-invariant sampling and physical cover coordinates."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from typing import NamedTuple

from .task_basis_source_case import (
    TaskBasisSourceMember,
)


class BasisDocumentCoverCursor(NamedTuple):
    """One physical cover visit inside one already sampled document."""

    source_identity: int
    visit_ordinal: int
    cover_ordinal: int


class TaskBasisMicrobatchSelection(NamedTuple):
    """One member's sampled source document in an update cover."""

    microbatch_ordinal: int
    member_name: str
    source_identity: int


class _TaskBasisUpdateExecutionScore(NamedTuple):
    """One order-independent execution score inside an optimizer update."""

    digest: str
    member_name: str


def _update_execution_score(
    sampling_seed: int,
    optimizer_update_ordinal: int,
    member_name: str,
) -> _TaskBasisUpdateExecutionScore:
    """Give every declared source one unbiased execution position.

    Sorting independent hash scores makes each permutation equiprobable while
    configuration/import order has no authority over execution order.
    """

    payload = (
        "task_basis_seed_permuted_update_cover_v1\0"
        f"{sampling_seed}\0{optimizer_update_ordinal}\0{member_name}"
    ).encode("utf-8")
    return _TaskBasisUpdateExecutionScore(
        digest=hashlib.sha256(payload).hexdigest(),
        member_name=member_name,
    )


def task_basis_source_identity_for_visit(
    population: Mapping[str, object],
    member_name: str,
    visit_ordinal: int,
) -> int:
    match population:
        case {
            "case": "seed_permuted_task_basis_source_update_cover_v1",
            "members": Mapping() as population_members,
        }:
            population_member = population_members[member_name]
        case unsupported:
            raise TypeError(
                f"unsupported task-basis update-cover population {unsupported!r}"
            )
    match population_member:
        case {
            "first_source_identity": int() as first,
            "source_identity_period": None,
        }:
            return first + visit_ordinal
        case {
            "first_source_identity": int() as first,
            "source_identity_period": int() as period,
        }:
            return first + visit_ordinal % period
        case unsupported:
            raise TypeError(
                f"unsupported source identity population {unsupported!r}"
            )


def task_basis_update_cover(
    population: Mapping[str, object],
    members: tuple[TaskBasisSourceMember, ...],
    presented_documents_by_source: Mapping[str, int],
    optimizer_update_ordinal: int,
    first_microbatch_ordinal: int,
) -> tuple[TaskBasisMicrobatchSelection, ...]:
    """Select one document per member in a seeded random execution order."""

    match population, members:
        case (
            {
                "case": "seed_permuted_task_basis_source_update_cover_v1",
                "sampling_seed": int() as sampling_seed,
                "members": Mapping() as population_members,
            },
            (_first, *_rest) as declared_members,
        ):
            declared_names = frozenset(
                member.name for member in declared_members
            )
            binding = (
                frozenset(str(name) for name in population_members),
                frozenset(str(name) for name in presented_documents_by_source),
            )
            match binding == (declared_names, declared_names):
                case True:
                    pass
                case False:
                    raise ValueError(
                        "task-basis sampler operands name different source sets: "
                        f"declared={declared_names!r}, operands={binding!r}"
                    )
            execution_order = sorted(
                _update_execution_score(
                    sampling_seed,
                    optimizer_update_ordinal,
                    member.name,
                )
                for member in declared_members
            )
            return tuple(
                TaskBasisMicrobatchSelection(
                    microbatch_ordinal=first_microbatch_ordinal + local_ordinal,
                    member_name=score.member_name,
                    source_identity=task_basis_source_identity_for_visit(
                        population,
                        score.member_name,
                        int(presented_documents_by_source[score.member_name]),
                    ),
                )
                for local_ordinal, score in enumerate(execution_order)
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis update-cover population {unsupported!r}"
            )


__all__ = [
    "BasisDocumentCoverCursor",
    "TaskBasisMicrobatchSelection",
    "task_basis_update_cover",
    "task_basis_source_identity_for_visit",
]
