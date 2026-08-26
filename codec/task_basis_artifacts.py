"""Shared selection operations for bounded task-basis artifacts."""

import torch

from src.data.task_metric_relation import TaskMetricTable


def representative_document_indices(
    document_relation: TaskMetricTable,
    sample_ids: tuple[int, ...],
) -> torch.Tensor:
    """Resolve configured identities on device without source-type inference."""

    requested = torch.tensor(
        sample_ids,
        dtype=document_relation.axis_coordinates.dtype,
        device=document_relation.axis_coordinates.device,
    )
    return (
        document_relation.axis_coordinates[:, 0, None]
        == requested[None, :]
    ).to(torch.int64).argmax(0)


__all__ = ["representative_document_indices"]
