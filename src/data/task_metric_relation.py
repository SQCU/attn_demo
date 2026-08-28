"""Tensor tables shared by task losses and terminal evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, NamedTuple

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


class NormalizedGroupHistogramCounts(NamedTuple):
    target: torch.Tensor
    reconstruction: torch.Tensor


def sum_by(
    values: torch.Tensor,
    groups: torch.Tensor,
    count: int,
) -> torch.Tensor:
    """Sum one flat device relation by compact integer group."""

    return values.new_zeros(count).index_add(0, groups, values)


_TASK_METRIC_REDUCTION_CHUNK_ROWS = 65536
_COEFFICIENT_HISTOGRAM_BIN_COUNT = 64
_COEFFICIENT_HISTOGRAM_MINIMUM = -8.0
_COEFFICIENT_HISTOGRAM_MAXIMUM = 8.0


def allocate_normalized_group_histogram_counts(
    reference: torch.Tensor,
    group_count: int,
    *,
    bin_count: int = _COEFFICIENT_HISTOGRAM_BIN_COUNT,
) -> NormalizedGroupHistogramCounts:
    """Allocate exact integer counts for the one coefficient histogram law."""

    target = torch.zeros(
        group_count,
        bin_count,
        dtype=torch.int64,
        device=reference.device,
    )
    return NormalizedGroupHistogramCounts(
        target=target,
        reconstruction=torch.zeros_like(target),
    )


def accumulate_normalized_group_histogram_counts_(
    counts: NormalizedGroupHistogramCounts,
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    groups: torch.Tensor,
    normalization: torch.Tensor,
    *,
    minimum: float = _COEFFICIENT_HISTOGRAM_MINIMUM,
    maximum: float = _COEFFICIENT_HISTOGRAM_MAXIMUM,
) -> None:
    """Fold one bounded scalar relation into exact shared histogram counts."""

    bin_count = counts.target.shape[1]
    bin_scale = bin_count / (maximum - minimum)
    target_bins = torch.floor(
        (
            (target / normalization).clamp(
                minimum,
                maximum - 1.0e-6,
            )
            - minimum
        )
        * bin_scale
    ).to(torch.int64)
    reconstruction_bins = torch.floor(
        (
            (reconstruction / normalization).clamp(
                minimum,
                maximum - 1.0e-6,
            )
            - minimum
        )
        * bin_scale
    ).to(torch.int64)
    histogram_length = counts.target.numel()
    counts.target.view(-1).add_(
        torch.bincount(
            groups * bin_count + target_bins,
            minlength=histogram_length,
        )
    )
    counts.reconstruction.view(-1).add_(
        torch.bincount(
            groups * bin_count + reconstruction_bins,
            minlength=histogram_length,
        )
    )


def finalize_normalized_group_histogram_kl(
    counts: NormalizedGroupHistogramCounts,
) -> torch.Tensor:
    """Compute KL only after exact integer histogram accumulation."""

    bin_count = counts.target.shape[1]
    target_counts = counts.target.to(torch.float64)
    reconstruction_counts = counts.reconstruction.to(torch.float64)
    target_probability = (target_counts + 1.0e-6) / (
        target_counts.sum(1, keepdim=True) + bin_count * 1.0e-6
    )
    reconstruction_probability = (reconstruction_counts + 1.0e-6) / (
        reconstruction_counts.sum(1, keepdim=True) + bin_count * 1.0e-6
    )
    return (
        target_probability
        * torch.log(target_probability / reconstruction_probability)
    ).sum(1)


def normalized_group_histogram_kl(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    groups: torch.Tensor,
    normalization: torch.Tensor,
    *,
    group_count: int,
    bin_count: int = _COEFFICIENT_HISTOGRAM_BIN_COUNT,
    minimum: float = _COEFFICIENT_HISTOGRAM_MINIMUM,
    maximum: float = _COEFFICIENT_HISTOGRAM_MAXIMUM,
) -> torch.Tensor:
    """Apply the coefficient histogram law to an already bounded relation."""

    counts = allocate_normalized_group_histogram_counts(
        target,
        group_count,
        bin_count=bin_count,
    )
    accumulate_normalized_group_histogram_counts_(
        counts,
        target,
        reconstruction,
        groups,
        normalization,
        minimum=minimum,
        maximum=maximum,
    )
    return finalize_normalized_group_histogram_kl(counts)


def _basis_histogram_kl(
    union: BasisCoefficientUnion,
    normalization: torch.Tensor,
    row_groups: torch.Tensor,
    *,
    group_count: int,
    grouping: Literal["row", "scalar_lane"],
    bin_count: int = _COEFFICIENT_HISTOGRAM_BIN_COUNT,
    minimum: float = _COEFFICIENT_HISTOGRAM_MINIMUM,
    maximum: float = _COEFFICIENT_HISTOGRAM_MAXIMUM,
) -> torch.Tensor:
    """Accumulate the coefficient histogram law in bounded row covers."""

    scalar_capacity = union.target_values.shape[1]
    counts = allocate_normalized_group_histogram_counts(
        union.target_values,
        group_count,
        bin_count=bin_count,
    )
    lanes = torch.arange(
        scalar_capacity,
        dtype=torch.int64,
        device=union.target_values.device,
    )
    for begin in range(
        0,
        union.target_values.shape[0],
        _TASK_METRIC_REDUCTION_CHUNK_ROWS,
    ):
        length = min(
            _TASK_METRIC_REDUCTION_CHUNK_ROWS,
            union.target_values.shape[0] - begin,
        )
        row_slice = slice(begin, begin + length)
        live = lanes[None, :] < union.scalar_counts[row_slice, None]
        match grouping:
            case "row":
                scalar_groups = row_groups[row_slice, None].expand_as(live)[
                    live
                ]
            case "scalar_lane":
                scalar_groups = (
                    row_groups[row_slice, None] * scalar_capacity
                    + lanes[None, :]
                )[live]
            case unsupported:
                raise TypeError(
                    f"unsupported coefficient histogram grouping {unsupported!r}"
                )
        scale = normalization[row_slice, None]
        accumulate_normalized_group_histogram_counts_(
            counts,
            union.target_values[row_slice][live],
            union.reconstruction_values[row_slice][live],
            scalar_groups,
            scale.expand_as(live)[live],
            minimum=minimum,
            maximum=maximum,
        )
    return finalize_normalized_group_histogram_kl(counts)


def _nested_complete_row_positions(
    source: PackedBasisRows,
    carrier: PackedBasisRows,
) -> torch.Tensor:
    """Locate one source-authored row subset inside its ordered carrier."""

    match source.complete_row_positions.shape[0]:
        case 0:
            return source.complete_row_positions
        case _:
            pass
    match carrier.complete_row_positions.shape[0]:
        case 0:
            raise ValueError("a nonempty basis relation has an empty carrier")
        case _:
            pass
    positions = torch.searchsorted(
        carrier.complete_row_positions,
        source.complete_row_positions,
    )
    in_range = positions.lt(carrier.complete_row_positions.shape[0])
    safe_positions = positions.clamp_max(
        carrier.complete_row_positions.shape[0] - 1
    )
    matched = in_range & carrier.complete_row_positions.index_select(
        0,
        safe_positions,
    ).eq(source.complete_row_positions)
    match bool(matched.all().to("cpu")):
        case True:
            return positions
        case False:
            raise ValueError(
                "basis relations are not nested in one source-authored "
                "complete-row identity"
            )


def _basis_union_squared_error(
    target_values: torch.Tensor,
    reconstruction_values: torch.Tensor,
    scalar_counts: torch.Tensor,
) -> torch.Tensor:
    """Measure explicit row error without a relation-sized live mask."""

    match target_values.shape[0]:
        case 0:
            return target_values.new_empty((0,))
        case _:
            pass
    lanes = torch.arange(
        target_values.shape[1],
        device=target_values.device,
    )
    chunks = []
    for begin in range(
        0,
        target_values.shape[0],
        _TASK_METRIC_REDUCTION_CHUNK_ROWS,
    ):
        length = min(
            _TASK_METRIC_REDUCTION_CHUNK_ROWS,
            target_values.shape[0] - begin,
        )
        row_slice = slice(begin, begin + length)
        live = lanes[None, :] < scalar_counts[row_slice, None]
        chunks.append(
            (
                (
                    target_values[row_slice]
                    - reconstruction_values[row_slice]
                ).square()
                * live
            ).sum(1)
        )
    return torch.cat(tuple(chunks))


def basis_coefficient_union(
    target: PackedBasisRows,
    reconstruction: PackedBasisRows,
    *,
    scalar_capacity: int,
) -> BasisCoefficientUnion:
    """Align nested rows by their source-authored complete-row identity.

    Model outputs are selected from one complete layout.  Consequently target
    and reconstruction identities are nested subsets of that layout; rebuilding
    their identity by concatenating every coordinate and sorting a second copy
    of the document is both semantically redundant and unbounded in memory.
    """

    same_count = (
        target.complete_row_positions.shape[0]
        == reconstruction.complete_row_positions.shape[0]
    )
    match (
        same_count,
        same_count
        and torch.equal(
            target.complete_row_positions,
            reconstruction.complete_row_positions,
        ),
    ):
        case True, True:
            carrier = target
            target_values = target.values[:, :scalar_capacity]
            reconstruction_values = reconstruction.values[:, :scalar_capacity]
            target_present = torch.ones(
                target.values.shape[0],
                dtype=torch.bool,
                device=target.values.device,
            )
            reconstruction_present = torch.ones_like(target_present)
            scalar_counts = target.valid_counts
        case _:
            match target.values.shape[0] >= reconstruction.values.shape[0]:
                case True:
                    carrier = target
                    reconstruction_positions = _nested_complete_row_positions(
                        reconstruction,
                        target,
                    )
                    target_values = target.values[:, :scalar_capacity]
                    reconstruction_values = target_values.new_zeros(
                        target_values.shape
                    ).index_copy(
                        0,
                        reconstruction_positions,
                        reconstruction.values[:, :scalar_capacity],
                    )
                    target_present = torch.ones(
                        target.values.shape[0],
                        dtype=torch.bool,
                        device=target.values.device,
                    )
                    reconstruction_present = torch.zeros_like(target_present)
                    reconstruction_present[reconstruction_positions] = True
                    scalar_counts = target.valid_counts
                case False:
                    carrier = reconstruction
                    target_positions = _nested_complete_row_positions(
                        target,
                        reconstruction,
                    )
                    reconstruction_values = reconstruction.values[
                        :, :scalar_capacity
                    ]
                    target_values = reconstruction_values.new_zeros(
                        reconstruction_values.shape
                    ).index_copy(
                        0,
                        target_positions,
                        target.values[:, :scalar_capacity],
                    )
                    reconstruction_present = torch.ones(
                        reconstruction.values.shape[0],
                        dtype=torch.bool,
                        device=reconstruction.values.device,
                    )
                    target_present = torch.zeros_like(reconstruction_present)
                    target_present[target_positions] = True
                    scalar_counts = reconstruction.valid_counts
    return BasisCoefficientUnion(
        document_ids=carrier.document_ids,
        root_span_positions=carrier.root_span_positions,
        addresses=carrier.addresses,
        complete_row_positions=carrier.complete_row_positions,
        target_values=target_values,
        reconstruction_values=reconstruction_values,
        scalar_counts=scalar_counts,
        target_present=target_present,
        reconstruction_present=reconstruction_present,
        squared_error=_basis_union_squared_error(
            target_values,
            reconstruction_values,
            scalar_counts,
        ),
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

    row_sigmas = basis_coefficient_union_population_sigmas(
        union,
        complete_layout,
    )
    group_count = active_scalar_counts.shape[0] * scalar_capacity
    divergence = _basis_histogram_kl(
        union,
        row_sigmas,
        union.document_ids,
        group_count=group_count,
        grouping="scalar_lane",
    )
    group_ids = torch.arange(group_count, device=union.target_values.device)
    document_ids = torch.div(group_ids, scalar_capacity, rounding_mode="floor")
    lane_ids = torch.remainder(group_ids, scalar_capacity)
    active = lane_ids < active_scalar_counts.index_select(0, document_ids)
    return document_ids[active], lane_ids[active], divergence[active]


def basis_row_group_histogram_kl(
    union: BasisCoefficientUnion,
    complete_layout: PackedBasisLayout,
    row_groups: torch.Tensor,
    *,
    group_count: int,
) -> torch.Tensor:
    """Measure normalized histogram divergence for a row grouping."""

    return _basis_histogram_kl(
        union,
        basis_coefficient_union_population_sigmas(union, complete_layout),
        row_groups,
        group_count=group_count,
        grouping="row",
    )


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

    target_present = task_union.target_present.to(torch.int64)
    reconstruction_present = task_union.reconstruction_present.to(torch.int64)
    matched_present = (
        task_union.target_present & task_union.reconstruction_present
    ).to(torch.int64)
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
        task_union.scalar_counts * matched_present,
        task_union.document_ids,
        document_count,
    )
    target_rows_float = target_rows.to(torch.float64)
    reconstruction_rows_float = reconstruction_rows.to(torch.float64)
    matched_rows_float = matched_rows.to(torch.float64)
    support_recall = torch.where(
        target_rows > 0,
        matched_rows_float / target_rows_float.clamp_min(1.0),
        reconstruction_rows.eq(0).to(torch.float64),
    )
    support_precision = torch.where(
        reconstruction_rows > 0,
        matched_rows_float / reconstruction_rows_float.clamp_min(1.0),
        target_rows.eq(0).to(torch.float64),
    )
    complete_scalars = complete_scalar_counts.to(torch.float64)
    retained_scalars = retained_scalar_counts.to(torch.float64)
    matched_scalars = matched_scalar_counts.to(torch.float64)
    cross_term = (
        total_squared_error
        - policy_rejection_squared_error
        - conditioning_reconstruction_squared_error
    )
    names = BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES
    columns = torch.stack(
        (
            complete_coefficient_rows.to(torch.float64),
            retained_coefficient_rows.to(torch.float64),
            reconstruction_rows_float,
            matched_rows_float,
            sum_by(
                (
                    task_union.target_present
                    & ~task_union.reconstruction_present
                ).to(torch.int64),
                task_union.document_ids,
                document_count,
            ).to(torch.float64),
            sum_by(
                (
                    ~task_union.target_present
                    & task_union.reconstruction_present
                ).to(torch.int64),
                task_union.document_ids,
                document_count,
            ).to(torch.float64),
            support_recall,
            support_precision,
            matched_squared_error / matched_scalars.clamp_min(1.0),
            policy_rejection_squared_error / complete_scalars,
            conditioning_reconstruction_squared_error
            / retained_scalars.clamp_min(1.0),
            conditioning_reconstruction_squared_error / complete_scalars,
            total_squared_error / complete_scalars,
            population_normalized_total_squared_error / complete_scalars,
            cross_term / complete_scalars,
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
    "NormalizedGroupHistogramCounts",
    "TaskMetricRelation",
    "TaskMetricTable",
    "accumulate_normalized_group_histogram_counts_",
    "allocate_normalized_group_histogram_counts",
    "basis_coefficient_union",
    "basis_coefficient_document_metrics",
    "basis_coordinate_error_covariance",
    "basis_coefficient_union_population_sigmas",
    "basis_row_group_histogram_kl",
    "basis_rows_population_sigmas",
    "basis_scalar_histogram_kl",
    "concatenate_task_metric_relations",
    "finalize_normalized_group_histogram_kl",
    "normalized_group_histogram_kl",
    "sum_by",
    "task_metric_table",
]
