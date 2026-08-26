"""Shared selection operations for bounded task-basis artifacts."""

import torch

from src.data.task_metric_relation import TaskMetricRelation, TaskMetricTable


def task_metric_table(
    relation: TaskMetricRelation,
    name: str,
) -> TaskMetricTable:
    for table in relation.tables:
        match table.name == name:
            case True:
                return table
            case False:
                pass
    raise KeyError(f"task metric relation has no {name!r} table")


def representative_document_indices(
    document_relation: TaskMetricTable,
    source_identities: tuple[int, ...],
) -> torch.Tensor:
    """Resolve configured identities on device without source-type inference."""

    requested = torch.tensor(
        source_identities,
        dtype=document_relation.axis_coordinates.dtype,
        device=document_relation.axis_coordinates.device,
    )
    return (
        document_relation.axis_coordinates[:, 0, None]
        == requested[None, :]
    ).to(torch.int64).argmax(0)


__all__ = ["representative_document_indices", "task_metric_table"]
