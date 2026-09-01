"""Tensor tables shared by task losses and terminal evaluation."""

from __future__ import annotations

from typing import Literal, NamedTuple

import torch

from .basis_rows import (
    PackedBasisLayout,
    PackedBasisRows,
    basis_complete_row_storage_positions,
    basis_row_layout_document_scalar_counts,
)
from .coefficient_population_preconditioning import (
    coefficient_population_sigmas,
)
from .basis_rows import RealizedTaskBasisSelectionRateReceipt
from .document_lowering import (
    SelectedTaskBasisDocuments,
    complete_task_basis_rows,
)
from .grouped_reductions import grouped_sum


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
    "selection_rejection_coefficient_mse",
    "conditioning_reconstruction_coefficient_mse_per_retained_scalar",
    "conditioning_reconstruction_coefficient_mse",
    "total_coefficient_mse",
    "population_normalized_total_coefficient_mse",
    "selection_conditioning_reconstruction_error_cross_term",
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


class PrimaryTaskBasisDocumentMetrics(NamedTuple):
    """Invariant task-space reduction shared by every coefficient source."""

    task_union: BasisCoefficientUnion
    metric_names: tuple[str, ...]
    metric_columns: torch.Tensor
    autoencoding_squared_error: torch.Tensor
    retained_coefficient_rows: torch.Tensor
    retained_scalar_counts: torch.Tensor


class NormalizedGroupHistogramCounts(NamedTuple):
    target: torch.Tensor
    reconstruction: torch.Tensor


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
    """Accumulate the coefficient histogram law in bounded row spans."""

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


def _basis_union_carrier_column(
    target_values: torch.Tensor,
    reconstruction_values: torch.Tensor,
    target_destinations: torch.Tensor,
    reconstruction_only_sources: torch.Tensor,
    reconstruction_only_destinations: torch.Tensor,
    union_row_count: int,
) -> torch.Tensor:
    """Materialize one compact column from the two support members."""

    union_values = target_values.new_empty(
        (union_row_count,) + target_values.shape[1:]
    )
    union_values.index_copy_(0, target_destinations, target_values)
    union_values.index_copy_(
        0,
        reconstruction_only_destinations,
        reconstruction_values.index_select(
            0,
            reconstruction_only_sources,
        ),
    )
    return union_values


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
    """Construct the true support union from compact complete-row identities.

    ``(document_ids, complete_row_positions)`` names the source-authored
    coordinate universe. Unioning that compact pair admits equal, nested,
    disjoint, and partially overlapping supports without rebuilding or sorting
    wide ``(document, root, address...)`` coordinate tensors.
    """

    target_row_count = target.layout.complete_row_positions.shape[0]
    union_identities, member_destinations = torch.unique(
        torch.cat(
            (
                torch.stack(
                    (
                        target.layout.document_ids,
                        target.layout.complete_row_positions,
                    ),
                    dim=1,
                ),
                torch.stack(
                    (
                        reconstruction.layout.document_ids,
                        reconstruction.layout.complete_row_positions,
                    ),
                    dim=1,
                ),
            )
        ),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    target_destinations = member_destinations[:target_row_count]
    reconstruction_destinations = member_destinations[target_row_count:]
    target_present = torch.zeros(
        union_identities.shape[0],
        dtype=torch.bool,
        device=target.values.device,
    )
    target_present.index_fill_(0, target_destinations, True)
    reconstruction_present = torch.zeros_like(target_present)
    reconstruction_present.index_fill_(
        0,
        reconstruction_destinations,
        True,
    )
    reconstruction_only_sources = torch.nonzero(
        ~target_present.index_select(0, reconstruction_destinations)
    ).flatten()
    reconstruction_only_destinations = (
        reconstruction_destinations.index_select(
            0,
            reconstruction_only_sources,
        )
    )
    union_row_count = union_identities.shape[0]
    target_values = target.values.new_zeros(
        union_row_count,
        scalar_capacity,
    )
    target_values.index_copy_(
        0,
        target_destinations,
        target.values[:, :scalar_capacity],
    )
    reconstruction_values = reconstruction.values.new_zeros(
        union_row_count,
        scalar_capacity,
    )
    reconstruction_values.index_copy_(
        0,
        reconstruction_destinations,
        reconstruction.values[:, :scalar_capacity],
    )
    scalar_counts = _basis_union_carrier_column(
        target.layout.valid_counts,
        reconstruction.layout.valid_counts,
        target_destinations,
        reconstruction_only_sources,
        reconstruction_only_destinations,
        union_row_count,
    )
    return BasisCoefficientUnion(
        document_ids=union_identities[:, 0],
        root_span_positions=_basis_union_carrier_column(
            target.layout.root_span_positions,
            reconstruction.layout.root_span_positions,
            target_destinations,
            reconstruction_only_sources,
            reconstruction_only_destinations,
            union_row_count,
        ),
        addresses=_basis_union_carrier_column(
            target.layout.addresses,
            reconstruction.layout.addresses,
            target_destinations,
            reconstruction_only_sources,
            reconstruction_only_destinations,
            union_row_count,
        ),
        complete_row_positions=union_identities[:, 1],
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


def basis_coefficient_union_population_sigmas(
    union: BasisCoefficientUnion,
    complete_layout: PackedBasisLayout,
) -> torch.Tensor:
    """Gather the source-authored population sigma for every union row."""

    storage_positions = basis_complete_row_storage_positions(
        complete_layout,
        union.document_ids,
        union.complete_row_positions,
    )
    sigma_positions = complete_layout.population_sigma_positions.index_select(
        0,
        storage_positions,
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
    selection_rejection_squared_error: torch.Tensor,
    total_squared_error: torch.Tensor,
    population_normalized_total_squared_error: torch.Tensor,
) -> tuple[tuple[str, ...], torch.Tensor, torch.Tensor]:
    """Measure complete-task quality and its conditioning decomposition."""

    target_present = task_union.target_present.to(torch.int64)
    reconstruction_present = task_union.reconstruction_present.to(torch.int64)
    matched_present = (
        task_union.target_present & task_union.reconstruction_present
    ).to(torch.int64)
    target_rows = grouped_sum(
        target_present,
        task_union.document_ids,
        document_count,
    )
    reconstruction_rows = grouped_sum(
        reconstruction_present,
        task_union.document_ids,
        document_count,
    )
    matched_rows = grouped_sum(
        matched_present,
        task_union.document_ids,
        document_count,
    )
    matched_squared_error = grouped_sum(
        task_union.squared_error * matched_present,
        task_union.document_ids,
        document_count,
    )
    matched_scalar_counts = grouped_sum(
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
        - selection_rejection_squared_error
        - conditioning_reconstruction_squared_error
    )
    names = BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES
    columns = torch.stack(
        (
            complete_coefficient_rows.to(torch.float64),
            retained_coefficient_rows.to(torch.float64),
            reconstruction_rows_float,
            matched_rows_float,
            grouped_sum(
                (
                    task_union.target_present
                    & ~task_union.reconstruction_present
                ).to(torch.int64),
                task_union.document_ids,
                document_count,
            ).to(torch.float64),
            grouped_sum(
                (
                    ~task_union.target_present
                    & task_union.reconstruction_present
                ).to(torch.int64),
                task_union.document_ids,
                document_count,
            ).to(torch.float64),
            support_recall,
            support_precision,
            torch.where(
                matched_scalar_counts > 0,
                matched_squared_error / matched_scalars.clamp_min(1.0),
                torch.full_like(matched_squared_error, torch.nan),
            ),
            selection_rejection_squared_error / complete_scalars,
            torch.where(
                retained_scalar_counts > 0,
                conditioning_reconstruction_squared_error
                / retained_scalars.clamp_min(1.0),
                torch.full_like(
                    conditioning_reconstruction_squared_error,
                    torch.nan,
                ),
            ),
            conditioning_reconstruction_squared_error / complete_scalars,
            total_squared_error / complete_scalars,
            population_normalized_total_squared_error / complete_scalars,
            cross_term / complete_scalars,
        ),
        dim=1,
    )
    return names, columns, conditioning_reconstruction_squared_error


def primary_task_basis_document_metrics(
    target: SelectedTaskBasisDocuments,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
) -> PrimaryTaskBasisDocumentMetrics:
    """Reduce the source-independent primary coefficient-document metric.

    Complete-row identity and cardinality, support unions, coefficient error
    decomposition, population normalization, and retained rate all belong to
    this shared task-basis functional.
    """

    complete_rows = complete_task_basis_rows(target.complete)
    complete_scalar_counts = basis_row_layout_document_scalar_counts(
        complete_rows.layout
    )
    document_count = complete_rows.layout.document_offsets.shape[0] - 1
    scalar_capacity = target.complete.values.shape[1]
    conditioning_union = basis_coefficient_union(
        conditioning_rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    conditioning_reconstruction_squared_error = grouped_sum(
        conditioning_union.squared_error,
        conditioning_union.document_ids,
        document_count,
    )
    task_union = basis_coefficient_union(
        complete_rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    total_squared_error = grouped_sum(
        task_union.squared_error,
        task_union.document_ids,
        document_count,
    )
    task_population_sigmas = basis_coefficient_union_population_sigmas(
        task_union,
        complete_layout,
    )
    population_normalized_total_squared_error = grouped_sum(
        task_union.squared_error / task_population_sigmas.square(),
        task_union.document_ids,
        document_count,
    )
    retained_coefficient_rows = (
        conditioning_rows.layout.document_offsets.diff()
    )
    retained_scalar_counts = basis_row_layout_document_scalar_counts(
        conditioning_rows.layout
    )
    selection_rejection_squared_error = (
        target.complete.coefficient_energy - conditioning_energy
    )
    metric_names, metric_columns, autoencoding_squared_error = (
        basis_coefficient_document_metrics(
            task_union,
            document_count=document_count,
            complete_coefficient_rows=(
                complete_rows.layout.document_offsets.diff()
            ),
            complete_scalar_counts=complete_scalar_counts,
            retained_coefficient_rows=retained_coefficient_rows,
            retained_scalar_counts=retained_scalar_counts,
            conditioning_reconstruction_squared_error=(
                conditioning_reconstruction_squared_error
            ),
            selection_rejection_squared_error=(
                selection_rejection_squared_error
            ),
            total_squared_error=total_squared_error,
            population_normalized_total_squared_error=(
                population_normalized_total_squared_error
            ),
        )
    )
    return PrimaryTaskBasisDocumentMetrics(
        task_union=task_union,
        metric_names=metric_names,
        metric_columns=metric_columns,
        autoencoding_squared_error=autoencoding_squared_error,
        retained_coefficient_rows=retained_coefficient_rows,
        retained_scalar_counts=retained_scalar_counts,
    )


def weighted_grouped_coordinate_covariance(
    row_weights: torch.Tensor,
    group_ids: torch.Tensor,
    normalized_coordinates: torch.Tensor,
    coordinate_names: tuple[str, ...],
    *,
    group_count: int,
    metric_name_prefix: str,
    chunk_rows: int = _TASK_METRIC_REDUCTION_CHUNK_ROWS,
) -> tuple[tuple[str, ...], torch.Tensor]:
    """Reduce grouped weighted covariance in bounded float64 row covers."""

    coordinate_pairs = tuple(
        (left, right)
        for left in range(normalized_coordinates.shape[1])
        for right in range(left, normalized_coordinates.shape[1])
    )
    metric_names = tuple(
        f"{metric_name_prefix}{coordinate_names[left]}_"
        f"{coordinate_names[right]}"
        for left, right in coordinate_pairs
    )
    match coordinate_pairs:
        case ():
            return (
                metric_names,
                torch.zeros(
                    group_count,
                    0,
                    dtype=torch.float64,
                    device=row_weights.device,
                ),
            )
        case _:
            pass
    total_weight = torch.zeros(
        group_count,
        dtype=torch.float64,
        device=row_weights.device,
    )
    mean = torch.zeros(
        group_count,
        normalized_coordinates.shape[1],
        dtype=torch.float64,
        device=row_weights.device,
    )
    centered_products = torch.zeros(
        group_count,
        len(coordinate_pairs),
        dtype=torch.float64,
        device=row_weights.device,
    )
    float64_tiny = torch.finfo(torch.float64).tiny
    for begin in range(0, row_weights.shape[0], chunk_rows):
        length = min(chunk_rows, row_weights.shape[0] - begin)
        row_slice = slice(begin, begin + length)
        chunk_group_ids = group_ids[row_slice]
        chunk_weights = row_weights[row_slice].to(torch.float64)
        coordinates = normalized_coordinates[row_slice].to(torch.float64)
        chunk_weight = torch.zeros_like(total_weight).index_add(
            0,
            chunk_group_ids,
            chunk_weights,
        )
        chunk_mean = torch.zeros_like(mean).index_add(
            0,
            chunk_group_ids,
            chunk_weights[:, None] * coordinates,
        ) / chunk_weight.clamp_min(float64_tiny)[:, None]
        centered = coordinates - chunk_mean.index_select(
            0,
            chunk_group_ids,
        )
        chunk_centered_products = torch.stack(
            tuple(
                torch.zeros_like(chunk_weight).index_add(
                    0,
                    chunk_group_ids,
                    chunk_weights
                    * centered[:, left]
                    * centered[:, right],
                )
                for left, right in coordinate_pairs
            ),
            dim=1,
        )
        merged_weight = total_weight + chunk_weight
        delta = chunk_mean - mean
        chunk_share = chunk_weight / merged_weight.clamp_min(float64_tiny)
        merge_weight = (
            total_weight
            * chunk_weight
            / merged_weight.clamp_min(float64_tiny)
        )
        delta_products = torch.stack(
            tuple(
                delta[:, left] * delta[:, right]
                for left, right in coordinate_pairs
            ),
            dim=1,
        )
        total_weight = merged_weight
        mean = mean + delta * chunk_share[:, None]
        centered_products = (
            centered_products
            + chunk_centered_products
            + merge_weight[:, None] * delta_products
        )
    return (
        metric_names,
        centered_products / total_weight.clamp_min(float64_tiny)[:, None],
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


def task_basis_coordinate_metric_relation(
    primary: PrimaryTaskBasisDocumentMetrics,
    complete_layout: PackedBasisLayout,
    source_identities: torch.Tensor,
    active_scalar_counts: torch.Tensor,
    normalized_coordinates: torch.Tensor,
    coordinate_names: tuple[str, ...],
    *,
    basis_name: str,
    scalar_axis_name: str,
    retained_population_tables: tuple[str, ...],
    additional_tables: tuple[TaskMetricTable, ...] = (),
) -> TaskMetricRelation:
    """Assemble shared document, coordinate, and scalar-lane measurements.

    The source has already named and normalized its explicit task coordinates.
    This operation owns their covariance reduction, the population-normalized
    scalar histogram, and the retained metric-table grammar common to every
    coefficient basis.
    """

    task_union = primary.task_union
    covariance_names, covariance = weighted_grouped_coordinate_covariance(
        task_union.squared_error,
        task_union.document_ids,
        normalized_coordinates,
        coordinate_names,
        group_count=source_identities.shape[0],
        metric_name_prefix="coefficient_error_covariance_",
    )
    histogram_documents, histogram_lanes, histogram_kl = (
        basis_scalar_histogram_kl(
            task_union,
            complete_layout,
            active_scalar_counts,
            scalar_capacity=task_union.target_values.shape[1],
        )
    )
    return TaskMetricRelation(
        basis_name=basis_name,
        retained_population_tables=retained_population_tables,
        tables=(
            TaskMetricTable(
                name="document",
                axis_names=("source_identity",),
                axis_coordinates=source_identities[:, None],
                metric_names=primary.metric_names,
                metric_columns=primary.metric_columns,
            ),
            TaskMetricTable(
                name="coefficient_error_covariance",
                axis_names=("source_identity",),
                axis_coordinates=source_identities[:, None],
                metric_names=covariance_names,
                metric_columns=covariance,
            ),
            TaskMetricTable(
                name="coefficient_component_histogram",
                axis_names=("source_identity", scalar_axis_name),
                axis_coordinates=torch.stack(
                    (
                        source_identities.index_select(
                            0,
                            histogram_documents,
                        ),
                        histogram_lanes,
                    ),
                    dim=1,
                ),
                metric_names=("coefficient_histogram_kl",),
                metric_columns=histogram_kl[:, None],
            ),
        )
        + additional_tables,
    )


def realized_coefficient_selection_metric_table(
    source_identities: torch.Tensor,
    selection_rate: RealizedTaskBasisSelectionRateReceipt,
) -> TaskMetricTable:
    """Retain the realized row-budget outcome for each source identity."""

    return TaskMetricTable(
        name="coefficient_selection",
        axis_names=("source_identity",),
        axis_coordinates=source_identities[:, None],
        metric_names=(
            "coefficient_row_budget",
            "achieved_conditioning_coefficient_rows",
            "mandatory_coefficient_row_floor",
        ),
        metric_columns=torch.stack(
            (
                selection_rate.coefficient_row_budgets,
                selection_rate.achieved_conditioning_rows,
                selection_rate.mandatory_row_floor,
            ),
            dim=1,
        ).to(torch.float64),
    )


def epsilon_rate_observation_metric_table(
    source_identities: torch.Tensor,
    selection_rate: RealizedTaskBasisSelectionRateReceipt,
) -> TaskMetricTable:
    """Retain the defined intrinsic epsilon-rate coordinates by identity."""

    observations = selection_rate.rate_observations
    observed_documents = torch.nonzero(observations.observed).flatten()
    return TaskMetricTable(
        name="epsilon_rate_observation",
        axis_names=("source_identity",),
        axis_coordinates=source_identities.index_select(
            0,
            observed_documents,
        )[:, None],
        metric_names=(
            "observed_log_critical_epsilon",
            "achieved_intrinsic_coefficient_rows",
        ),
        metric_columns=torch.stack(
            (
                observations.sampled_log_epsilon.index_select(
                    0,
                    observed_documents,
                ).to(torch.float64),
                selection_rate.achieved_intrinsic_rows.index_select(
                    0,
                    observed_documents,
                ).to(torch.float64),
            ),
            dim=1,
        ),
    )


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


__all__ = [
    "BasisCoefficientUnion",
    "BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES",
    "NormalizedGroupHistogramCounts",
    "PrimaryTaskBasisDocumentMetrics",
    "TaskMetricRelation",
    "TaskMetricTable",
    "accumulate_normalized_group_histogram_counts_",
    "allocate_normalized_group_histogram_counts",
    "basis_coefficient_union",
    "basis_coefficient_document_metrics",
    "basis_coefficient_union_population_sigmas",
    "basis_row_group_histogram_kl",
    "basis_scalar_histogram_kl",
    "epsilon_rate_observation_metric_table",
    "finalize_normalized_group_histogram_kl",
    "normalized_group_histogram_kl",
    "primary_task_basis_document_metrics",
    "realized_coefficient_selection_metric_table",
    "task_basis_coordinate_metric_relation",
    "task_metric_table",
    "weighted_grouped_coordinate_covariance",
]
