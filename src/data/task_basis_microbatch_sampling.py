"""Permutation-invariant sampling of independent task-basis microbatches."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from typing import NamedTuple

from .task_basis_source_case import (
    TaskBasisSourceMember,
    task_basis_source_member_by_name,
)


class TaskBasisMicrobatchSelection(NamedTuple):
    """One uniformly sampled source document for gradient accumulation."""

    microbatch_ordinal: int
    member_name: str
    source_identity: int


class TaskBasisSourceDocumentGroup(NamedTuple):
    """Independently drawn identities sharing one source preparation call."""

    member: TaskBasisSourceMember
    source_identities: tuple[int, ...]


class _TaskBasisSourceDrawScore(NamedTuple):
    """One order-independent score in the configured source sample space."""

    digest: str
    member_name: str


def _source_draw_score(
    sampling_seed: int,
    microbatch_ordinal: int,
    member_name: str,
) -> _TaskBasisSourceDrawScore:
    """Give every named source an independent score for one uniform draw."""

    payload = (
        "task_basis_uniform_source_microbatch_v1\0"
        f"{sampling_seed}\0{microbatch_ordinal}\0{member_name}"
    ).encode("utf-8")
    return _TaskBasisSourceDrawScore(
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
            "case": "uniform_task_basis_source_microbatches_v1",
            "members": Mapping() as population_members,
        }:
            population_member = population_members[member_name]
        case unsupported:
            raise TypeError(
                f"unsupported task-basis microbatch population {unsupported!r}"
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


def uniform_task_basis_microbatch(
    population: Mapping[str, object],
    members: tuple[TaskBasisSourceMember, ...],
    presented_documents_by_source: Mapping[str, int],
    microbatch_ordinal: int,
) -> TaskBasisMicrobatchSelection:
    """Select one source uniformly without constructing a source sequence."""

    match population, members:
        case (
            {
                "case": "uniform_task_basis_source_microbatches_v1",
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
            selected_score = min(
                _source_draw_score(
                    sampling_seed,
                    microbatch_ordinal,
                    member.name,
                )
                for member in declared_members
            )
            selected = task_basis_source_member_by_name(
                declared_members,
                selected_score.member_name,
            )
            visit_ordinal = int(
                presented_documents_by_source[selected.name]
            )
            return TaskBasisMicrobatchSelection(
                microbatch_ordinal=microbatch_ordinal,
                member_name=selected.name,
                source_identity=task_basis_source_identity_for_visit(
                    population,
                    selected.name,
                    visit_ordinal,
                ),
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis microbatch population {unsupported!r}"
            )


def uniform_task_basis_microbatch_selections(
    population: Mapping[str, object],
    members: tuple[TaskBasisSourceMember, ...],
    presented_documents_by_source: Mapping[str, int],
    first_microbatch_ordinal: int,
    document_count: int,
) -> tuple[TaskBasisMicrobatchSelection, ...]:
    """Draw a complete physical or optimizer batch before source grouping."""

    sampled_counts = dict(presented_documents_by_source)
    selections = []
    for local_ordinal in range(document_count):
        selection = uniform_task_basis_microbatch(
            population,
            members,
            sampled_counts,
            first_microbatch_ordinal + local_ordinal,
        )
        selections.append(selection)
        sampled_counts[selection.member_name] += 1
    return tuple(selections)


def task_basis_microbatch_source_groups(
    members: tuple[TaskBasisSourceMember, ...],
    selections: tuple[TaskBasisMicrobatchSelection, ...],
) -> tuple[TaskBasisSourceDocumentGroup, ...]:
    """Group completed independent draws only for vectorized source analysis.

    Group order follows each source's first sampled occurrence.  It is an
    execution schedule over mutually isolated document causal domains, never a
    population order, quota, or model-visible cross-document sequence.
    """

    member_names = []
    identities_by_member: dict[str, list[int]] = {}
    for selection in selections:
        match selection.member_name in identities_by_member:
            case True:
                pass
            case False:
                member_names.append(selection.member_name)
                identities_by_member[selection.member_name] = []
        identities_by_member[selection.member_name].append(
            selection.source_identity
        )
    return tuple(
        TaskBasisSourceDocumentGroup(
            member=task_basis_source_member_by_name(members, member_name),
            source_identities=tuple(identities_by_member[member_name]),
        )
        for member_name in member_names
    )


__all__ = [
    "TaskBasisMicrobatchSelection",
    "TaskBasisSourceDocumentGroup",
    "task_basis_microbatch_source_groups",
    "task_basis_source_identity_for_visit",
    "uniform_task_basis_microbatch",
    "uniform_task_basis_microbatch_selections",
]
