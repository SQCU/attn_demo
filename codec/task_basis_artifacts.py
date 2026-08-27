"""Shared selection operations for bounded task-basis artifacts."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from src.data.basis_rows import PackedBasisRows
from src.data.task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
    basis_coefficient_union,
)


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


def representative_document_ordinals(
    source_identities: Sequence[int],
    requested_source_identities: tuple[int, ...],
) -> tuple[int, ...]:
    """Resolve source-owned host identities before any device arrival."""

    selected = []
    for requested in requested_source_identities:
        matches = []
        for position, source_identity in enumerate(source_identities):
            match source_identity == requested:
                case True:
                    matches.append(position)
                case False:
                    pass
        match tuple(matches):
            case (position,):
                selected.append(position)
            case malformed:
                raise KeyError(
                    f"representative identity {requested} is not unique: "
                    f"{malformed!r}"
                )
    return tuple(selected)


def selected_metric_trajectory(
    relation: TaskMetricRelation,
    table_name: str,
    selected_source_identities: torch.Tensor,
    metric_names: tuple[str, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather one compact source-time task relation in representative order."""

    table = task_metric_table(relation, table_name)
    metric_positions = torch.tensor(
        tuple(table.metric_names.index(name) for name in metric_names),
        dtype=torch.int64,
        device=table.metric_columns.device,
    )
    retained = torch.isin(
        table.axis_coordinates[:, 0],
        selected_source_identities,
    )
    coordinates = table.axis_coordinates[retained]
    selected_positions = (
        coordinates[:, 0, None] == selected_source_identities[None, :]
    ).to(torch.int64).argmax(1)
    order = torch.argsort(coordinates[:, 1], stable=True)
    order = order.index_select(
        0,
        torch.argsort(selected_positions.index_select(0, order), stable=True),
    )
    return (
        torch.bincount(
            selected_positions,
            minlength=selected_source_identities.shape[0],
        ),
        coordinates.index_select(0, order)[:, 1].to(torch.float32),
        table.metric_columns[retained]
        .index_select(0, order)
        .index_select(1, metric_positions),
    )


def coefficient_difference_atlases(
    target_rows: PackedBasisRows,
    reconstruction: PackedBasisRows,
    selected_documents: Sequence[int],
    *,
    size: int,
    magnification: float,
) -> torch.Tensor:
    """Render causal-row by runtime-lane task error without basis inference."""

    scalar_capacity = target_rows.values.shape[1]
    union = basis_coefficient_union(
        target_rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    atlases = []
    for document in selected_documents:
        union_positions = torch.nonzero(
            union.document_ids.eq(document)
        ).flatten()
        selected = union_positions
        difference = (
            union.target_values.index_select(0, selected)
            - union.reconstruction_values.index_select(0, selected)
        ).to(torch.float32)
        target_scale = (
            union.target_values.index_select(0, selected)
            .abs()
            .amax()
            .clamp_min(torch.finfo(torch.float32).tiny)
        )
        normalized = (difference * magnification / target_scale).clamp(
            -1.0,
            1.0,
        )
        plane = torch.stack(
            (
                normalized.clamp_min(0.0),
                0.35 * normalized.abs(),
                (-normalized).clamp_min(0.0),
            ),
            dim=-1,
        ).permute(2, 0, 1)[None]
        atlases.append(
            F.interpolate(
                plane,
                size=(size, size),
                mode="nearest",
            )[0]
        )
    return torch.stack(tuple(atlases))


__all__ = [
    "coefficient_difference_atlases",
    "representative_document_indices",
    "representative_document_ordinals",
    "selected_metric_trajectory",
    "task_metric_table",
]
