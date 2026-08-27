"""Dependency-neutral tensor products shared by task-basis evaluators."""

from typing import NamedTuple

import torch


class TaskBasisSecondaryRelation(NamedTuple):
    """One named secondary measurement table shared by every source."""

    source_identities: torch.Tensor
    metric_names: tuple[str, ...]
    metric_columns: torch.Tensor


__all__ = ["TaskBasisSecondaryRelation"]
