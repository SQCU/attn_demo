"""Shared selection operations for bounded task-basis artifacts."""

import torch

from src.data.header import (
    TaskMetricTable,
    task_metric_coordinate_column,
)


def representative_document_indices(
    document_relation: TaskMetricTable,
    source_identities: tuple[int, ...],
) -> torch.Tensor:
    """Resolve configured identities on device without source-type inference."""

    requested = torch.tensor(
        source_identities,
        dtype=document_relation.axis_coordinates.values.dtype,
        device=document_relation.axis_coordinates.values.device,
    )
    document_source_identities = task_metric_coordinate_column(
        document_relation.axis_coordinates,
        0,
    )
    matches = (
        document_source_identities[:, None]
        == requested[None, :]
    )
    match bool(matches.sum(0).eq(1).all().to("cpu")):
        case True:
            return matches.to(torch.int64).argmax(0)
        case False:
            raise KeyError(
                "representative identities are absent or non-unique: "
                f"{matches.sum(0).to('cpu').tolist()!r}"
            )


__all__ = [
    "representative_document_indices",
]
