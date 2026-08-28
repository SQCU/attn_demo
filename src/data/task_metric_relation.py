"""Tensor tables shared by task losses and terminal evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch

from .basis_rows import PackedBasisLayout, PackedBasisRows
from .coefficient_population_preconditioning import (
    coefficient_population_sigmas,
)


BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES = (
    "complete_coefficient_rows",
    "retained_coefficient_rows",
    "reconstruction_coefficient_rows",
    "matched_coefficient_rows",
    "missed_coefficient_rows",
    "invented_coefficient_rows",
    "support_recall",
    "support_precision",
    "matched_coefficient_mse",
    "policy_rejection_coefficient_mse",
    "conditioning_reconstruction_coefficient_mse_per_retained_scalar",
    "conditioning_reconstruction_coefficient_mse",
    "total_coefficient_mse",
    "population_normalized_total_coefficient_mse",
    "policy_conditioning_reconstruction_error_cross_term",
)


class BasisCoefficientUnion(NamedTuple):
    document_ids: torch.Tensor
    root_span_positions: torch.Tensor
    addresses: torch.Tensor
    complete_row_positions: torch.Tensor
    target_values: torch.Tensor
    reconstruction_values: torch.Tensor
    scalar_counts: torch.Tensor
    target_present: torch.Tensor
    reconstruction_present: torch.Tensor
    squared_error: torch.Tensor


def sum_by(
    values: torch.Tensor,
    groups: torch.Tensor,
    count: int,
) -> torch.Tensor:
    """Sum one flat device relation by compact integer group."""

    return values.new_zeros(count).index_add(0, groups, values)


def normalized_group_histogram_kl(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    groups: torch.Tensor,
    normalization: torch.Tensor,
    *,
    group_count: int,
    bin_count: int = 64,
    minimum: float = -8.0,
    maximum: float = 8.0,
) -> torch.Tensor:
    """Apply the one coefficient histogram law to arbitrary row groups."""

    normalized_target = target / normalization
    normalized_reconstruction = reconstruction / normalization
    bin_scale = bin_count / (maximum - minimum)
    target_bins = torch.floor(
        (
            normalized_target.clamp(minimum, maximum - 1.0e-6)
            - minimum
        )
        * bin_scale
    ).to(torch.int64)
    reconstruction_bins = torch.floor(
        (
            normalized_reconstruction.clamp(minimum, maximum - 1.0e-6)
            - minimum
        )
        * bin_scale
    ).to(torch.int64)
    target_histogram = torch.bincount(
        groups * bin_count + target_bins,
        minlength=group_count * bin_count,
    ).view(group_count, bin_count).to(torch.float32)
    reconstruction_histogram = torch.bincount(
        groups * bin_count + reconstruction_bins,
        minlength=group_count * bin_count,
    ).view(group_count, bin_count).to(torch.float32)
    target_probability = (target_histogram + 1.0e-6) / (
        target_histogram.sum(1, keepdim=True) + bin_count * 1.0e-6
    )
    reconstruction_probability = (reconstruction_histogram + 1.0e-6) / (
        reconstruction_histogram.sum(1, keepdim=True) + bin_count * 1.0e-6
    )
    return (
        target_probability
        * torch.log(target_probability / reconstruction_probability)
    ).sum(1)


def basis_coefficient_union(
    target: PackedBasisRows,
    reconstruction: PackedBasisRows,
    *,
    scalar_capacity: int,
) -> BasisCoefficientUnion:
    """Zero-extend two coefficient relations onto their task-coordinate union."""

    relation = torch.cat(
        (
            torch.cat(
                (
                    target.document_ids[:, None],
                    target.root_span_positions[:, None],
                    target.addresses,
                ),
                dim=1,
            ),
            torch.cat(
                (
                    reconstruction.document_ids[:, None],
                    reconstruction.root_span_positions[:, None],
                    reconstruction.addresses,
                ),
                dim=1,
            ),
        )
    )
    coordinates, inverse = torch.unique(
        relation,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    union_count = coordinates.shape[0]
    target_positions = inverse[: target.values.shape[0]]
    reconstruction_positions = inverse[target.values.shape[0] :]
    target_values = target.values.new_zeros(union_count, scalar_capacity)
    target_values.index_copy_(
        0,
        target_positions,
        target.values[:, :scalar_capacity],
    )
    reconstruction_values = reconstruction.values.new_zeros(
        union_count,
        scalar_capacity,
    )
    reconstruction_values.index_copy_(
        0,
        reconstruction_positions,
        reconstruction.values[:, :scalar_capacity],
    )
    target_present = torch.zeros(
        union_count,
        dtype=torch.bool,
        device=coordinates.device,
    )
    target_present[target_positions] = True
    reconstruction_present = torch.zeros_like(target_present)
    reconstruction_present[reconstruction_positions] = True
    target_counts = torch.zeros(
        union_count,
        dtype=torch.int64,
        device=coordinates.device,
    )
    target_counts.index_copy_(0, target_positions, target.valid_counts)
    reconstruction_counts = torch.zeros_like(target_counts)
    reconstruction_counts.index_copy_(
        0,
        reconstruction_positions,
        reconstruction.valid_counts,
    )
    scalar_counts = torch.maximum(target_counts, reconstruction_counts)
    live = (
        torch.arange(scalar_capacity, device=target_values.device)[None, :]
        < scalar_counts[:, None]
    )
    return BasisCoefficientUnion(
        document_ids=coordinates[:, 0],
        root_span_positions=coordinates[:, 1],
        addresses=coordinates[:, 2:],
        complete_row_positions=(
            target.complete_row_positions.new_full((union_count,), -1)
            .index_copy(0, target_positions, target.complete_row_positions)
            .index_copy(
                0,
                reconstruction_positions,
                reconstruction.complete_row_positions,
            )
        ),
        target_values=target_values,
        reconstruction_values=reconstruction_values,
        scalar_counts=scalar_counts,
        target_present=target_present,
        reconstruction_present=reconstruction_present,
        squared_error=(
            (target_values - reconstruction_values).square() * live
        ).sum(1),
    )


def basis_rows_population_sigmas(
    rows: PackedBasisRows,
    complete_layout: PackedBasisLayout,
) -> torch.Tensor:
    """Gather the source-authored population sigma for explicit rows."""

    sigma_positions = complete_layout.population_sigma_positions.index_select(
        0,
        rows.complete_row_positions,
    )
    return coefficient_population_sigmas(
        complete_layout.population_sigma,
        sigma_positions,
        rows.values,
    )


def basis_coefficient_union_population_sigmas(
    union: BasisCoefficientUnion,
    complete_layout: PackedBasisLayout,
) -> torch.Tensor:
    """Gather the source-authored population sigma for every union row."""

    sigma_positions = complete_layout.population_sigma_positions.index_select(
        0,
        union.complete_row_positions,
    )
    return coefficient_population_sigmas(
        complete_layout.population_sigma,
        sigma_positions,
        union.target_values,
    )


def basis_scalar_histogram_kl(
    union: BasisCoefficientUnion,
    complete_layout: PackedBasisLayout,
    active_scalar_counts: torch.Tensor,
    *,
    scalar_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Measure one normalized histogram divergence per document/scalar lane."""

    lanes = torch.arange(scalar_capacity, device=union.target_values.device)
    live = lanes[None, :] < union.scalar_counts[:, None]
    documents = union.document_ids[:, None].expand_as(live)[live]
    scalar_lanes = lanes[None, :].expand_as(live)[live]
    groups = documents * scalar_capacity + scalar_lanes
    row_sigmas = basis_coefficient_union_population_sigmas(
        union,
        complete_layout,
    )
    scale = row_sigmas[:, None].expand_as(live)[live]
    group_count = active_scalar_counts.shape[0] * scalar_capacity
    divergence = normalized_group_histogram_kl(
        union.target_values[:, :scalar_capacity][live],
        union.reconstruction_values[:, :scalar_capacity][live],
        groups,
        scale,
        group_count=group_count,
    )
    group_ids = torch.arange(group_count, device=union.target_values.device)
    document_ids = torch.div(group_ids, scalar_capacity, rounding_mode="floor")
    lane_ids = torch.remainder(group_ids, scalar_capacity)
    active = lane_ids < active_scalar_counts.index_select(0, document_ids)
    return document_ids[active], lane_ids[active], divergence[active]


def basis_coefficient_document_metrics(
    task_union: BasisCoefficientUnion,
    *,
    document_count: int,
    complete_coefficient_rows: torch.Tensor,
    complete_scalar_counts: torch.Tensor,
    retained_coefficient_rows: torch.Tensor,
    retained_scalar_counts: torch.Tensor,
    conditioning_reconstruction_squared_error: torch.Tensor,
    policy_rejection_squared_error: torch.Tensor,
    total_squared_error: torch.Tensor,
    population_normalized_total_squared_error: torch.Tensor,
) -> tuple[tuple[str, ...], torch.Tensor, torch.Tensor]:
    """Measure complete-task quality and its conditioning decomposition."""

    target_present = task_union.target_present.to(torch.float32)
    reconstruction_present = task_union.reconstruction_present.to(torch.float32)
    matched_present = (
        task_union.target_present & task_union.reconstruction_present
    ).to(torch.float32)
    target_rows = sum_by(
        target_present,
        task_union.document_ids,
        document_count,
    )
    reconstruction_rows = sum_by(
        reconstruction_present,
        task_union.document_ids,
        document_count,
    )
    matched_rows = sum_by(
        matched_present,
        task_union.document_ids,
        document_count,
    )
    matched_squared_error = sum_by(
        task_union.squared_error * matched_present,
        task_union.document_ids,
        document_count,
    )
    matched_scalar_counts = sum_by(
        task_union.scalar_counts.to(torch.float32) * matched_present,
        task_union.document_ids,
        document_count,
    )
    support_recall = torch.where(
        target_rows > 0,
        matched_rows / target_rows.clamp_min(1.0),
        reconstruction_rows.eq(0).to(torch.float32),
    )
    support_precision = torch.where(
        reconstruction_rows > 0,
        matched_rows / reconstruction_rows.clamp_min(1.0),
        target_rows.eq(0).to(torch.float32),
    )
    cross_term = (
        total_squared_error
        - policy_rejection_squared_error
        - conditioning_reconstruction_squared_error
    )
    names = BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES
    columns = torch.stack(
        (
            complete_coefficient_rows.to(torch.float32),
            retained_coefficient_rows.to(torch.float32),
            reconstruction_rows,
            matched_rows,
            sum_by(
                (
                    task_union.target_present
                    & ~task_union.reconstruction_present
                ).to(torch.float32),
                task_union.document_ids,
                document_count,
            ),
            sum_by(
                (
                    ~task_union.target_present
                    & task_union.reconstruction_present
                ).to(torch.float32),
                task_union.document_ids,
                document_count,
            ),
            support_recall,
            support_precision,
            matched_squared_error / matched_scalar_counts.clamp_min(1.0),
            policy_rejection_squared_error / complete_scalar_counts,
            conditioning_reconstruction_squared_error
            / retained_scalar_counts.clamp_min(1.0),
            conditioning_reconstruction_squared_error / complete_scalar_counts,
            total_squared_error / complete_scalar_counts,
            population_normalized_total_squared_error / complete_scalar_counts,
            cross_term / complete_scalar_counts,
        ),
        dim=1,
    )
    return names, columns, conditioning_reconstruction_squared_error


def basis_coordinate_error_covariance(
    union: BasisCoefficientUnion,
    normalized_coordinates: torch.Tensor,
    coordinate_names: tuple[str, ...],
    *,
    document_count: int,
) -> tuple[tuple[str, ...], torch.Tensor]:
    """Measure the same error covariance over a basis-declared coordinate."""

    weight = union.squared_error
    weight_sum = sum_by(weight, union.document_ids, document_count).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    means = torch.stack(
        tuple(
            sum_by(
                weight * normalized_coordinates[:, axis],
                union.document_ids,
                document_count,
            )
            / weight_sum
            for axis in range(normalized_coordinates.shape[1])
        ),
        dim=1,
    )
    centered = normalized_coordinates - means.index_select(
        0,
        union.document_ids,
    )
    pairs = tuple(
        (left, right)
        for left in range(normalized_coordinates.shape[1])
        for right in range(left, normalized_coordinates.shape[1])
    )
    return (
        tuple(
            f"coefficient_error_covariance_{coordinate_names[left]}_"
            f"{coordinate_names[right]}"
            for left, right in pairs
        ),
        torch.stack(
            tuple(
                sum_by(
                    weight * centered[:, left] * centered[:, right],
                    union.document_ids,
                    document_count,
                )
                / weight_sum
                for left, right in pairs
            ),
            dim=1,
        ),
    )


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


def task_metric_table(
    relation: TaskMetricRelation,
    name: str,
) -> TaskMetricTable:
    """Select one uniquely named table from the shared relation grammar."""

    selected = []
    for table in relation.tables:
        match table.name == name:
            case True:
                selected.append(table)
            case False:
                pass
    match tuple(selected):
        case (table,):
            return table
        case malformed:
            raise KeyError(f"metric table {name!r} is not unique: {malformed!r}")


def concatenate_task_metric_relations(
    relations: Sequence[TaskMetricRelation],
) -> TaskMetricRelation:
    """Concatenate independently measured rows in the one table grammar."""

    first = relations[0]
    return TaskMetricRelation(
        basis_name=first.basis_name,
        retained_population_tables=first.retained_population_tables,
        tables=tuple(
            TaskMetricTable(
                name=first_table.name,
                axis_names=first_table.axis_names,
                axis_coordinates=torch.cat(
                    tuple(
                        relation.tables[table_index].axis_coordinates
                        for relation in relations
                    )
                ),
                metric_names=first_table.metric_names,
                metric_columns=torch.cat(
                    tuple(
                        relation.tables[table_index].metric_columns
                        for relation in relations
                    )
                ),
            )
            for table_index, first_table in enumerate(first.tables)
        ),
    )


__all__ = [
    "BasisCoefficientUnion",
    "BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES",
    "TaskMetricRelation",
    "TaskMetricTable",
    "basis_coefficient_union",
    "basis_coefficient_document_metrics",
    "basis_coordinate_error_covariance",
    "basis_coefficient_union_population_sigmas",
    "basis_rows_population_sigmas",
    "basis_scalar_histogram_kl",
    "concatenate_task_metric_relations",
    "normalized_group_histogram_kl",
    "sum_by",
    "task_metric_table",
]
