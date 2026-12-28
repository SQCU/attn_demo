"""Permutation-invariant sampling of independent task-basis microbatches."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math
from typing import NamedTuple

from .task_basis_types import exact_literal_int, namedtuple_from_exact_mapping


class TaskBasisMicrobatchSelection(NamedTuple):
    """One uniformly sampled source document for gradient accumulation."""

    microbatch_ordinal: int
    member_name: str
    source_identity: int


class TaskBasisSourceDocumentGroup(NamedTuple):
    """Independently drawn identities sharing one source preparation call."""

    member_name: str
    source_identities: tuple[int, ...]


class TaskBasisSourceIdentityPopulation(NamedTuple):
    """One source's already-realized open or finite identity progression."""

    member_name: str
    first_source_identity: int
    source_identity_period: int | None
    permutation_multiplier: int
    permutation_offset: int


class TaskBasisMicrobatchPopulation(NamedTuple):
    """One validated uniform population with invariant permutations bound."""

    sampling_seed: int
    members: tuple[TaskBasisSourceIdentityPopulation, ...]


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


class _IdentityRangeMapping(NamedTuple):
    first_source_identity: int
    source_identity_period: int | None


def _source_identity_population_from_mapping(
    sampling_seed: int,
    member_name: str,
    values: object,
) -> TaskBasisSourceIdentityPopulation:
    def _period(raw: object) -> int | None:
        if raw is None:
            return None
        period = exact_literal_int(raw, "source identity period")
        if period <= 0:
            raise ValueError("source identity period must be positive")
        return period

    parsed = namedtuple_from_exact_mapping(
        _IdentityRangeMapping,
        values,
        validators={
            "first_source_identity": lambda v: exact_literal_int(v, "first source identity"),
            "source_identity_period": _period,
        },
        scope="source identity population",
    )
    if parsed.source_identity_period is None:
        return TaskBasisSourceIdentityPopulation(member_name, parsed.first_source_identity, None, 1, 0)
    period = parsed.source_identity_period
    permutation_key = hashlib.sha256(
        (
            "task_basis_finite_population_permutation_v1\0"
            f"{sampling_seed}\0{member_name}"
        ).encode("utf-8")
    ).digest()
    multiplier = int.from_bytes(permutation_key[:16], "big") % period
    while math.gcd(multiplier, period) != 1:
        multiplier = (multiplier + 1) % period
    return TaskBasisSourceIdentityPopulation(
        member_name,
        parsed.first_source_identity,
        period,
        multiplier,
        int.from_bytes(permutation_key[16:], "big") % period,
    )


def task_basis_microbatch_population_from_mapping(
    population: Mapping[str, object],
    member_names: tuple[str, ...],
    presented_documents_by_source: Mapping[str, int],
) -> TaskBasisMicrobatchPopulation:
    """Bind invariant finite-population permutations once per draw cover."""

    match population, member_names:
        case {
            "case": "uniform_task_basis_source_microbatches_v1",
            "sampling_seed": int() as sampling_seed,
            "members": Mapping() as population_members,
        }, (_first, *_rest) as declared_names if type(sampling_seed) is int:
            declared_name_set = frozenset(declared_names)
            binding = (
                frozenset(str(name) for name in population_members),
                frozenset(str(name) for name in presented_documents_by_source),
            )
            if binding != (declared_name_set, declared_name_set):
                raise ValueError(
                    "task-basis sampler operands name different source sets: "
                    f"declared={declared_name_set!r}, operands={binding!r}"
                )
        case unsupported:
            raise TypeError(f"unsupported task-basis microbatch population {unsupported!r}")
    return TaskBasisMicrobatchPopulation(
        sampling_seed,
        tuple(
            _source_identity_population_from_mapping(
                sampling_seed, member_name, population_members[member_name]
            )
            for member_name in declared_names
        ),
    )


def _task_basis_source_identity_for_visit(
    population: TaskBasisSourceIdentityPopulation,
    visit_ordinal: int,
) -> int:
    match population:
        case TaskBasisSourceIdentityPopulation(_, first, None, _, _):
            return first + visit_ordinal
        case TaskBasisSourceIdentityPopulation(
            _, first, int() as period, multiplier, offset
        ):
            return first + (
                multiplier * (visit_ordinal % period) + offset
            ) % period


def _uniform_task_basis_microbatch(
    population: TaskBasisMicrobatchPopulation,
    presented_documents_by_source: Mapping[str, int],
    microbatch_ordinal: int,
) -> TaskBasisMicrobatchSelection:
    """Select one source uniformly without constructing a source sequence."""

    selected_score = min(
        _source_draw_score(
            population.sampling_seed,
            microbatch_ordinal,
            member.member_name,
        )
        for member in population.members
    )
    match tuple(
        member
        for member in population.members
        if member.member_name == selected_score.member_name
    ):
        case (selected_population,):
            visit_ordinal = int(
                presented_documents_by_source[selected_score.member_name]
            )
            return TaskBasisMicrobatchSelection(
                microbatch_ordinal,
                selected_score.member_name,
                _task_basis_source_identity_for_visit(
                    selected_population,
                    visit_ordinal,
                ),
            )
        case malformed:
            raise RuntimeError(
                "realized task-basis population member is not singular: "
                f"{malformed!r}"
            )


def uniform_task_basis_microbatch_selections(
    population: Mapping[str, object],
    member_names: tuple[str, ...],
    presented_documents_by_source: Mapping[str, int],
    first_microbatch_ordinal: int,
    document_count: int,
) -> tuple[TaskBasisMicrobatchSelection, ...]:
    """Draw a complete physical or optimizer batch before source grouping."""

    realized_population = task_basis_microbatch_population_from_mapping(
        population,
        member_names,
        presented_documents_by_source,
    )
    sampled_counts = dict(presented_documents_by_source)
    selections = []
    for local_ordinal in range(document_count):
        selection = _uniform_task_basis_microbatch(
            realized_population,
            sampled_counts,
            first_microbatch_ordinal + local_ordinal,
        )
        selections.append(selection)
        sampled_counts[selection.member_name] += 1
    return tuple(selections)


def task_basis_microbatch_source_groups(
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
            member_name=member_name,
            source_identities=tuple(identities_by_member[member_name]),
        )
        for member_name in member_names
    )


__all__ = [
    "TaskBasisMicrobatchPopulation",
    "TaskBasisMicrobatchSelection",
    "TaskBasisSourceIdentityPopulation",
    "TaskBasisSourceDocumentGroup",
    "task_basis_microbatch_source_groups",
    "task_basis_microbatch_population_from_mapping",
    "uniform_task_basis_microbatch_selections",
]
