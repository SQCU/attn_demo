"""Tensor tables shared by task losses and terminal evaluation."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch


class TaskMetricTable(NamedTuple):
    """A retained device relation with explicit row coordinates."""

    name: str
    axis_names: tuple[str, ...]
    axis_coordinates: torch.Tensor
    metric_names: tuple[str, ...]
    metric_columns: torch.Tensor


class TaskMetricRelation(NamedTuple):
    """Measured tables plus the populations allowed to cross the host seam."""

    basis_name: str
    retained_population_tables: tuple[str, ...]
    tables: tuple[TaskMetricTable, ...]


class TaskMetricFunctional(NamedTuple):
    """Invariant task measure applied to every loss-bearing policy output."""

    name: str
    measure: Callable[[object, object], TaskMetricRelation]


__all__ = [
    "TaskMetricFunctional",
    "TaskMetricRelation",
    "TaskMetricTable",
]
