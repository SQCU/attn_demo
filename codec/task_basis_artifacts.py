"""Shared selection operations for bounded task-basis artifacts."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from src.data.basis_rows import PackedBasisLayout, PackedBasisRows
from src.data.task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
    basis_coefficient_union,
    basis_coefficient_union_population_sigmas,
    task_metric_table,
)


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
    matches = (
        document_relation.axis_coordinates[:, 0, None]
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


def selected_metric_rows(
    relation: TaskMetricRelation,
    table_name: str,
    selected_source_identities: torch.Tensor,
    metric_names: tuple[str, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather a compact ragged metric relation in representative order."""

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
    selected_matches = (
        coordinates[:, 0, None] == selected_source_identities[None, :]
    )
    match bool(selected_matches.sum(1).eq(1).all().to("cpu")):
        case True:
            selected_positions = selected_matches.to(torch.int64).argmax(1)
        case False:
            raise KeyError(
                "metric rows do not have one selected source identity"
            )
    selected_counts = torch.bincount(
        selected_positions,
        minlength=selected_source_identities.shape[0],
    )
    match bool(selected_counts.gt(0).all().to("cpu")):
        case True:
            pass
        case False:
            raise KeyError(
                "selected metric source identities have no trajectory rows: "
                f"{selected_counts.to('cpu').tolist()!r}"
            )
    order = torch.arange(
        coordinates.shape[0],
        dtype=torch.int64,
        device=coordinates.device,
    )
    for axis in range(coordinates.shape[1] - 1, 0, -1):
        order = order.index_select(
            0,
            torch.argsort(
                coordinates.index_select(0, order)[:, axis],
                stable=True,
            ),
        )
    order = order.index_select(
        0,
        torch.argsort(selected_positions.index_select(0, order), stable=True),
    )
    return (
        selected_counts,
        coordinates.index_select(0, order)[:, 1:].to(torch.float32),
        table.metric_columns[retained]
        .index_select(0, order)
        .index_select(1, metric_positions),
    )


def mean_metric_rows_over_trailing_coordinates(
    document_row_counts: torch.Tensor,
    temporal_coordinates: torch.Tensor,
    metric_columns: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce a temporal product to its first axis for a bounded line figure."""

    document_positions = torch.repeat_interleave(
        torch.arange(
            document_row_counts.shape[0],
            dtype=torch.int64,
            device=document_row_counts.device,
        ),
        document_row_counts,
    )
    first_axis_relation, groups = torch.unique(
        torch.stack(
            (
                document_positions,
                temporal_coordinates[:, 0].to(torch.int64),
            ),
            dim=1,
        ),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    group_count = first_axis_relation.shape[0]
    group_sizes = torch.bincount(groups, minlength=group_count).to(
        metric_columns.dtype
    )
    group_means = metric_columns.new_zeros(
        group_count,
        metric_columns.shape[1],
    ).index_add(0, groups, metric_columns) / group_sizes[:, None].clamp_min(1)
    return (
        torch.bincount(
            first_axis_relation[:, 0],
            minlength=document_row_counts.shape[0],
        ),
        first_axis_relation[:, 1].to(torch.float32),
        group_means,
    )


def coefficient_difference_atlases(
    target_rows: PackedBasisRows,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
    selected_documents: Sequence[int],
    *,
    size: int,
    magnification: float,
) -> torch.Tensor:
    """Render lexicographic task-coordinate union rows by runtime lane."""

    scalar_capacity = target_rows.values.shape[1]
    union = basis_coefficient_union(
        target_rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    population_sigmas = basis_coefficient_union_population_sigmas(
        union,
        complete_layout,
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
        selected_sigmas = population_sigmas.index_select(
            0,
            selected,
        )
        normalized = (difference * magnification / selected_sigmas[:, None]).clamp(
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
    "mean_metric_rows_over_trailing_coordinates",
    "representative_document_indices",
    "representative_document_ordinals",
    "selected_metric_rows",
    "task_metric_table",
]


def retain_arrived_values(values):
    return values

