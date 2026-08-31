"""Source-neutral task-basis interpretation handoff."""

from __future__ import annotations

from typing import NamedTuple

from src.data.header import TaskMetricRelation


class TaskBasisInterpretation(NamedTuple):
    """One secondary relation and its optional source-form pair."""

    relation: TaskMetricRelation
    target: object | None
    reconstruction: object | None


__all__ = ["TaskBasisInterpretation"]
