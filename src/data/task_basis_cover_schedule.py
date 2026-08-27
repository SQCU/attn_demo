"""Deterministic physical cover visits for the joint task-basis population."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

from .task_basis_source_case import TaskBasisSourceMember


class BasisDocumentCoverCursor(NamedTuple):
    """One source identity held fixed while its physical covers are visited."""

    source_identity: int
    visit_ordinal: int
    cover_ordinal: int


class TaskBasisMemberCoverCursors(NamedTuple):
    """Independent deterministic cursor lanes for one declared source member."""

    member_ordinal: int
    member_name: str
    cursors: tuple[BasisDocumentCoverCursor, ...]


class TaskBasisMemberCoverAllocation(NamedTuple):
    """The cover visits physically presented by one member in one update."""

    member_ordinal: int
    member_name: str
    visits: tuple[BasisDocumentCoverCursor, ...]


class TaskBasisMemberPreparedCoverCounts(NamedTuple):
    """Source-declared cover counts aligned with one member allocation."""

    member_ordinal: int
    member_name: str
    cover_counts: tuple[int, ...]


def _initial_source_identity(
    start: int,
    period: object,
    lane_ordinal: int,
) -> int:
    match period:
        case None:
            return start + lane_ordinal
        case int() as identity_period:
            return start + lane_ordinal % identity_period
        case unsupported:
            raise TypeError(
                f"unsupported source identity period {unsupported!r}"
            )


def _initial_member_cover_cursors(
    member_ordinal: int,
    member: TaskBasisSourceMember,
    population_values: object,
) -> TaskBasisMemberCoverCursors:
    match population_values:
        case {
            "documents_per_update": int() as document_count,
            "first_source_identity": int() as start,
            "source_identity_period": period,
        }:
            return TaskBasisMemberCoverCursors(
                member_ordinal=member_ordinal,
                member_name=member.name,
                cursors=tuple(
                    BasisDocumentCoverCursor(
                        source_identity=_initial_source_identity(
                            start,
                            period,
                            lane_ordinal,
                        ),
                        visit_ordinal=0,
                        cover_ordinal=0,
                    )
                    for lane_ordinal in range(document_count)
                ),
            )
        case unsupported:
            raise TypeError(
                "unsupported joint source-member cover population "
                f"{unsupported!r}"
            )


def initial_task_basis_cover_cursors(
    population: Mapping[str, object],
    members: tuple[TaskBasisSourceMember, ...],
) -> tuple[TaskBasisMemberCoverCursors, ...]:
    """Begin every cursor lane at cover zero of one independent identity."""

    match population:
        case {
            "case": "joint_task_basis_sources_v1",
            "members": Mapping() as population_members,
        }:
            return tuple(
                _initial_member_cover_cursors(
                    member_ordinal,
                    member,
                    population_members[member.name],
                )
                for member_ordinal, member in enumerate(members)
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis cover population {unsupported!r}"
            )


def task_basis_cover_allocations(
    cursors: tuple[TaskBasisMemberCoverCursors, ...],
) -> tuple[TaskBasisMemberCoverAllocation, ...]:
    """Expose the current physical visit from every member cursor lane."""

    return tuple(
        TaskBasisMemberCoverAllocation(
            member_ordinal=member.member_ordinal,
            member_name=member.member_name,
            visits=member.cursors,
        )
        for member in cursors
    )


def _next_source_identity(
    current: int,
    lane_count: int,
    start: int,
    period: object,
) -> int:
    match period:
        case None:
            return current + lane_count
        case int() as identity_period:
            return start + (current - start + lane_count) % identity_period
        case unsupported:
            raise TypeError(
                f"unsupported source identity period {unsupported!r}"
            )


def _advance_cover_cursor(
    cursor: BasisDocumentCoverCursor,
    cover_count: int,
    lane_count: int,
    population_values: object,
) -> BasisDocumentCoverCursor:
    match population_values:
        case {
            "first_source_identity": int() as start,
            "source_identity_period": period,
        }:
            match cursor.cover_ordinal + 1 < cover_count:
                case True:
                    return BasisDocumentCoverCursor(
                        source_identity=cursor.source_identity,
                        visit_ordinal=cursor.visit_ordinal + 1,
                        cover_ordinal=cursor.cover_ordinal + 1,
                    )
                case False:
                    return BasisDocumentCoverCursor(
                        source_identity=_next_source_identity(
                            cursor.source_identity,
                            lane_count,
                            start,
                            period,
                        ),
                        visit_ordinal=cursor.visit_ordinal + 1,
                        cover_ordinal=0,
                    )
        case unsupported:
            raise TypeError(
                "unsupported joint source-member cursor advance "
                f"{unsupported!r}"
            )


def advance_task_basis_cover_cursors(
    population: Mapping[str, object],
    cursors: tuple[TaskBasisMemberCoverCursors, ...],
    prepared_cover_counts: tuple[TaskBasisMemberPreparedCoverCounts, ...],
) -> tuple[TaskBasisMemberCoverCursors, ...]:
    """Advance only after exhausting every cover of the current identity.

    A lane never observes cover zero of a fresh identity until all declared
    covers of its current identity have been presented.  Cover count is
    source-owned physical scheduling information and never enters a token.
    """

    match population:
        case {
            "case": "joint_task_basis_sources_v1",
            "members": Mapping() as population_members,
        }:
            return tuple(
                TaskBasisMemberCoverCursors(
                    member_ordinal=member.member_ordinal,
                    member_name=member.member_name,
                    cursors=tuple(
                        _advance_cover_cursor(
                            member.cursors[lane_ordinal],
                            counts.cover_counts[lane_ordinal],
                            len(member.cursors),
                            population_members[member.member_name],
                        )
                        for lane_ordinal in range(len(member.cursors))
                    ),
                )
                for member, counts in zip(cursors, prepared_cover_counts)
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis cover population {unsupported!r}"
            )


__all__ = [
    "BasisDocumentCoverCursor",
    "TaskBasisMemberCoverAllocation",
    "TaskBasisMemberCoverCursors",
    "TaskBasisMemberPreparedCoverCounts",
    "advance_task_basis_cover_cursors",
    "initial_task_basis_cover_cursors",
    "task_basis_cover_allocations",
]
