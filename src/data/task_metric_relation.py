"""Tensor tables shared by task losses and terminal evaluation."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_rows import (
    BasisCompleteRowMembershipIndex,
    PackedBasisLayout,
    PackedBasisRows,
    RealizedTaskBasisSelectionRateReceipt,
    basis_complete_row_membership,
    basis_row_layout_document_runtime_scalar_counts,
    basis_row_layout_document_scalar_counts,
    index_basis_complete_row_members,
)
from .coefficient_population_preconditioning import (
    coefficient_population_sigmas,
)
from .document_lowering import (
    CompleteTaskBasisCoefficientStatistics,
    SelectedTaskBasisDocuments,
)
from .product_refinement import concatenate_offsets
from .source_sampling import (
    exclusive_prefix_offsets,
    packed_owner_ids,
    packed_owner_local_positions,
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
    "selection_rejection_coefficient_mse",
    "conditioning_reconstruction_coefficient_mse_per_retained_scalar",
    "conditioning_reconstruction_coefficient_mse",
    "total_coefficient_mse",
    "population_normalized_total_coefficient_mse",
    "selection_conditioning_reconstruction_error_cross_term",
)


class BasisCoefficientMetricCover(NamedTuple):
    """One bounded complete target cover aligned to its decoder-row selection.

    Decoder rows are constructed only by selecting positions from the same
    ``PackedBasisLayout``.  Their complete-row identities, valid scalar counts,
    addresses, and population coordinates therefore cannot be invented here.
    """

    layout: PackedBasisLayout
    target_values: torch.Tensor
    reconstruction_values: torch.Tensor
    squared_error: torch.Tensor
    population_sigmas: torch.Tensor


class PrimaryTaskBasisDocumentMetrics(NamedTuple):
    """Invariant task-space reduction shared by every coefficient source."""

    metric_names: tuple[str, ...]
    metric_columns: torch.Tensor
    autoencoding_squared_error: torch.Tensor
    retained_coefficient_rows: torch.Tensor
    retained_scalar_counts: torch.Tensor


class NormalizedGroupHistogramCounts(NamedTuple):
    target: torch.Tensor
    reconstruction: torch.Tensor


class GroupedCoefficientCoverMetricAccumulator(NamedTuple):
    """Shared mergeable value state over decoder-present row groups."""

    scalar_counts: torch.Tensor
    squared_error: torch.Tensor
    histogram_counts: NormalizedGroupHistogramCounts


class GroupedCoefficientCoverMetricSummary(NamedTuple):
    """Value metrics over occupied groups of decoder-present rows only."""

    group_positions: torch.Tensor
    decoder_present_coefficient_mse: torch.Tensor
    decoder_present_coefficient_histogram_kl: torch.Tensor
    decoder_present_coefficient_error_energy: torch.Tensor


class GroupedCoordinateCovarianceAccumulator(NamedTuple):
    """Compact mergeable state for weighted grouped coordinate covariance."""

    total_weight: torch.Tensor
    weighted_coordinate_sums: torch.Tensor
    weighted_coordinate_products: torch.Tensor


class TaskBasisCoefficientMetricBaseline(NamedTuple):
    """Zero-reconstruction authority retained apart from mergeable deltas."""

    conditioning_squared_error: torch.Tensor
    total_squared_error: torch.Tensor
    population_normalized_total_squared_error: torch.Tensor
    coordinate_covariance: GroupedCoordinateCovarianceAccumulator
    scalar_histogram: NormalizedGroupHistogramCounts


class TaskBasisCoefficientMetricAccumulator(NamedTuple):
    """Mergeable compact state for one complete coefficient-row sweep."""

    conditioning_rows: PackedBasisRows
    conditioning_membership_index: BasisCompleteRowMembershipIndex
    scalar_capacity: int
    runtime_scalar_counts: torch.Tensor
    baseline: TaskBasisCoefficientMetricBaseline
    complete_coefficient_rows: torch.Tensor
    complete_scalar_counts: torch.Tensor
    retained_coefficient_rows: torch.Tensor
    retained_scalar_counts: torch.Tensor
    selection_rejection_squared_error: torch.Tensor
    conditioning_squared_error_delta: torch.Tensor
    total_squared_error_delta: torch.Tensor
    population_normalized_total_squared_error_delta: torch.Tensor
    reconstruction_coefficient_rows: torch.Tensor
    matched_squared_error: torch.Tensor
    matched_scalar_counts: torch.Tensor
    coordinate_covariance_delta: GroupedCoordinateCovarianceAccumulator
    scalar_histogram_delta: NormalizedGroupHistogramCounts


class TaskBasisCoefficientMetricSummary(NamedTuple):
    """Finalized primary, coordinate, and scalar-lane measurements."""

    primary: PrimaryTaskBasisDocumentMetrics
    covariance_metric_names: tuple[str, ...]
    covariance: torch.Tensor
    histogram_document_ids: torch.Tensor
    histogram_scalar_lanes: torch.Tensor
    histogram_kl: torch.Tensor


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

    _accumulate_normalized_group_histogram_column_(
        counts.target,
        target,
        groups,
        normalization,
        minimum=minimum,
        maximum=maximum,
    )
    _accumulate_normalized_group_histogram_column_(
        counts.reconstruction,
        reconstruction,
        groups,
        normalization,
        minimum=minimum,
        maximum=maximum,
    )


def _accumulate_normalized_group_histogram_column_(
    counts: torch.Tensor,
    values: torch.Tensor,
    groups: torch.Tensor,
    normalization: torch.Tensor,
    *,
    minimum: float,
    maximum: float,
    multiplier: int = 1,
) -> None:
    """Add one signed scalar population to one histogram column."""

    bin_count = counts.shape[1]
    bins = torch.floor(
        (
            (values / normalization).clamp(
                minimum,
                maximum - 1.0e-6,
            )
            - minimum
        )
        * (bin_count / (maximum - minimum))
    ).to(torch.int64)
    delta = torch.bincount(
        groups * bin_count + bins,
        minlength=counts.numel(),
    )
    counts.view(-1).add_(delta, alpha=multiplier)


def _replace_zero_reconstruction_histogram_counts_(
    counts: NormalizedGroupHistogramCounts,
    reconstruction: torch.Tensor,
    groups: torch.Tensor,
    normalization: torch.Tensor,
) -> None:
    """Replace baseline zero bins for one present reconstruction span."""

    _accumulate_normalized_group_histogram_column_(
        counts.reconstruction,
        torch.zeros_like(reconstruction),
        groups,
        normalization,
        minimum=_COEFFICIENT_HISTOGRAM_MINIMUM,
        maximum=_COEFFICIENT_HISTOGRAM_MAXIMUM,
        multiplier=-1,
    )
    _accumulate_normalized_group_histogram_column_(
        counts.reconstruction,
        reconstruction,
        groups,
        normalization,
        minimum=_COEFFICIENT_HISTOGRAM_MINIMUM,
        maximum=_COEFFICIENT_HISTOGRAM_MAXIMUM,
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


def allocate_grouped_coefficient_cover_metric_accumulator(
    reference: torch.Tensor,
    group_count: int,
) -> GroupedCoefficientCoverMetricAccumulator:
    """Allocate the one grouped reduction used by coefficient-cover metrics."""

    return GroupedCoefficientCoverMetricAccumulator(
        scalar_counts=torch.zeros(
            group_count,
            dtype=torch.int64,
            device=reference.device,
        ),
        squared_error=torch.zeros(
            group_count,
            dtype=torch.float64,
            device=reference.device,
        ),
        histogram_counts=allocate_normalized_group_histogram_counts(
            reference,
            group_count,
        ),
    )


def accumulate_grouped_coefficient_cover_metric_(
    accumulator: GroupedCoefficientCoverMetricAccumulator,
    cover: BasisCoefficientMetricCover,
    groups: torch.Tensor,
) -> None:
    """Fold one bounded decoder-present coefficient cover by group."""

    rows = cover.layout.rows
    scalar_counts = rows.valid_counts
    accumulator.scalar_counts.index_add_(0, groups, scalar_counts)
    accumulator.squared_error.index_add_(0, groups, cover.squared_error)
    scalar_lanes = torch.arange(
        cover.target_values.shape[1],
        dtype=torch.int64,
        device=cover.target_values.device,
    )
    live = scalar_lanes[None, :] < scalar_counts[:, None]
    accumulate_normalized_group_histogram_counts_(
        accumulator.histogram_counts,
        cover.target_values[live],
        cover.reconstruction_values[live],
        groups[:, None].expand_as(live)[live],
        cover.population_sigmas[:, None].expand_as(live)[live],
    )


def finalize_grouped_coefficient_cover_metric_accumulator(
    accumulator: GroupedCoefficientCoverMetricAccumulator,
) -> GroupedCoefficientCoverMetricSummary:
    """Finalize occupied decoder-present groups without implying completeness."""

    occupied = accumulator.scalar_counts > 0
    group_positions = torch.nonzero(occupied).flatten()
    scalar_counts = accumulator.scalar_counts[occupied]
    squared_error = accumulator.squared_error[occupied]
    return GroupedCoefficientCoverMetricSummary(
        group_positions=group_positions,
        decoder_present_coefficient_mse=(
            squared_error / scalar_counts.to(torch.float64).clamp_min(1.0)
        ),
        decoder_present_coefficient_histogram_kl=(
            finalize_normalized_group_histogram_kl(
                accumulator.histogram_counts
            )[occupied]
        ),
        decoder_present_coefficient_error_energy=squared_error,
    )


def _basis_cover_squared_error(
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
                ).to(torch.float64).square()
                * live
            ).sum(1)
        )
    return torch.cat(tuple(chunks))


def basis_coefficient_metric_cover(
    target_values: torch.Tensor,
    reconstruction_values: torch.Tensor,
    reconstruction_layout: PackedBasisLayout,
    population_sigmas: torch.Tensor,
) -> BasisCoefficientMetricCover:
    """Measure one row-aligned decoder span in restored task coordinates."""

    target_values = target_values[:, : reconstruction_values.shape[1]]
    scalar_counts = reconstruction_layout.rows.valid_counts
    return BasisCoefficientMetricCover(
        layout=reconstruction_layout,
        target_values=target_values,
        reconstruction_values=reconstruction_values,
        squared_error=_basis_cover_squared_error(
            target_values,
            reconstruction_values,
            scalar_counts,
        ),
        population_sigmas=population_sigmas,
    )


def _basis_coefficient_document_metrics(
    accumulator: TaskBasisCoefficientMetricAccumulator,
) -> tuple[tuple[str, ...], torch.Tensor, torch.Tensor]:
    """Measure complete-task quality and its conditioning decomposition.

    ``reconstruction_coefficient_rows`` counts the decoder's explicit
    selection from the source complete layout.  Every such row is therefore a
    matched complete identity and the invented-row count is definitionally
    zero, rather than inferred from coefficient coordinates or values.
    """

    target_rows = accumulator.complete_coefficient_rows
    reconstruction_rows = accumulator.reconstruction_coefficient_rows
    matched_rows = accumulator.reconstruction_coefficient_rows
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
    complete_scalars = accumulator.complete_scalar_counts.to(torch.float64)
    retained_scalars = accumulator.retained_scalar_counts.to(torch.float64)
    matched_scalars = accumulator.matched_scalar_counts.to(torch.float64)
    conditioning_squared_error = (
        accumulator.baseline.conditioning_squared_error
        + accumulator.conditioning_squared_error_delta
    )
    total_squared_error = (
        accumulator.baseline.total_squared_error
        + accumulator.total_squared_error_delta
    )
    population_normalized_total_squared_error = (
        accumulator.baseline.population_normalized_total_squared_error
        + accumulator.population_normalized_total_squared_error_delta
    )
    cross_term = (
        total_squared_error
        - accumulator.selection_rejection_squared_error
        - conditioning_squared_error
    )
    names = BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES
    columns = torch.stack(
        (
            accumulator.complete_coefficient_rows.to(torch.float64),
            accumulator.retained_coefficient_rows.to(torch.float64),
            reconstruction_rows_float,
            matched_rows_float,
            (target_rows - matched_rows).to(torch.float64),
            torch.zeros_like(target_rows, dtype=torch.float64),
            support_recall,
            support_precision,
            torch.where(
                accumulator.matched_scalar_counts > 0,
                accumulator.matched_squared_error
                / matched_scalars.clamp_min(1.0),
                torch.full_like(accumulator.matched_squared_error, torch.nan),
            ),
            accumulator.selection_rejection_squared_error / complete_scalars,
            torch.where(
                accumulator.retained_scalar_counts > 0,
                conditioning_squared_error
                / retained_scalars.clamp_min(1.0),
                torch.full_like(
                    conditioning_squared_error,
                    torch.nan,
                ),
            ),
            conditioning_squared_error / complete_scalars,
            total_squared_error / complete_scalars,
            population_normalized_total_squared_error / complete_scalars,
            cross_term / complete_scalars,
        ),
        dim=1,
    )
    return (
        names,
        columns,
        conditioning_squared_error,
    )


def allocate_grouped_coordinate_covariance_accumulator(
    reference: torch.Tensor,
    group_count: int,
    coordinate_count: int,
) -> GroupedCoordinateCovarianceAccumulator:
    """Allocate compact float64 covariance state for every retained group."""

    pair_count = coordinate_count * (coordinate_count + 1) // 2
    return GroupedCoordinateCovarianceAccumulator(
        total_weight=torch.zeros(
            group_count,
            dtype=torch.float64,
            device=reference.device,
        ),
        weighted_coordinate_sums=torch.zeros(
            group_count,
            coordinate_count,
            dtype=torch.float64,
            device=reference.device,
        ),
        weighted_coordinate_products=torch.zeros(
            group_count,
            pair_count,
            dtype=torch.float64,
            device=reference.device,
        ),
    )


def accumulate_grouped_coordinate_covariance_(
    accumulator: GroupedCoordinateCovarianceAccumulator,
    row_weights: torch.Tensor,
    group_ids: torch.Tensor,
    normalized_coordinates: torch.Tensor,
) -> None:
    """Merge one bounded weighted coordinate cover into compact state."""

    coordinate_pairs = tuple(
        (left, right)
        for left in range(normalized_coordinates.shape[1])
        for right in range(left, normalized_coordinates.shape[1])
    )
    match coordinate_pairs:
        case ():
            return
        case _:
            pass
    total_weight, coordinate_sums, coordinate_products = accumulator
    chunk_weights = row_weights.to(torch.float64)
    coordinates = normalized_coordinates.to(torch.float64)
    total_weight.index_add_(
        0,
        group_ids,
        chunk_weights,
    )
    coordinate_sums.index_add_(
        0,
        group_ids,
        chunk_weights[:, None] * coordinates,
    )
    coordinate_products.index_add_(
        0,
        group_ids,
        torch.stack(
            tuple(
                chunk_weights * coordinates[:, left] * coordinates[:, right]
                for left, right in coordinate_pairs
            ),
            dim=1,
        ),
    )


def finalize_grouped_coordinate_covariance(
    accumulator: GroupedCoordinateCovarianceAccumulator,
    coordinate_names: tuple[str, ...],
    *,
    metric_name_prefix: str,
) -> tuple[tuple[str, ...], torch.Tensor]:
    """Finalize compact covariance state with its exact metric names."""

    coordinate_pairs = tuple(
        (left, right)
        for left in range(len(coordinate_names))
        for right in range(left, len(coordinate_names))
    )
    metric_names = tuple(
        f"{metric_name_prefix}{coordinate_names[left]}_"
        f"{coordinate_names[right]}"
        for left, right in coordinate_pairs
    )
    total_weight, coordinate_sums, coordinate_products = accumulator
    match coordinate_pairs:
        case ():
            return metric_names, coordinate_products
        case _:
            pass
    float64_tiny = torch.finfo(torch.float64).tiny
    normalization = total_weight.clamp_min(float64_tiny)
    mean = coordinate_sums / normalization[:, None]
    mean_products = torch.stack(
        tuple(
            mean[:, left] * mean[:, right]
            for left, right in coordinate_pairs
        ),
        dim=1,
    )
    return (
        metric_names,
        coordinate_products / normalization[:, None] - mean_products,
    )


def allocate_task_basis_coefficient_metric_accumulator(
    target: SelectedTaskBasisDocuments,
    complete_statistics: CompleteTaskBasisCoefficientStatistics,
    complete_layout: PackedBasisLayout,
    conditioning_layout: PackedBasisLayout,
    *,
    coordinate_count: int,
) -> TaskBasisCoefficientMetricAccumulator:
    """Allocate compact state shared by every coefficient metric column."""

    conditioning_rows = target.rows
    complete_row_layout = complete_layout.rows
    document_count = complete_row_layout.document_offsets.shape[0] - 1
    scalar_capacity = conditioning_rows.values.shape[1]
    float64_zeros = torch.zeros(
        document_count,
        dtype=torch.float64,
        device=complete_statistics.row_energy.device,
    )
    int64_zeros = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=complete_statistics.row_energy.device,
    )
    return TaskBasisCoefficientMetricAccumulator(
        conditioning_rows=conditioning_rows,
        conditioning_membership_index=index_basis_complete_row_members(
            conditioning_layout.complete_row_storage_positions,
        ),
        scalar_capacity=scalar_capacity,
        runtime_scalar_counts=(
            basis_row_layout_document_runtime_scalar_counts(
                complete_row_layout
            )
        ),
        baseline=TaskBasisCoefficientMetricBaseline(
            conditioning_squared_error=target.retained_coefficient_energy.to(
                torch.float64
            ).clone(),
            total_squared_error=complete_statistics.document_energy.to(
                torch.float64
            ).clone(),
            population_normalized_total_squared_error=float64_zeros.clone(),
            coordinate_covariance=(
                allocate_grouped_coordinate_covariance_accumulator(
                    complete_statistics.row_energy,
                    document_count,
                    coordinate_count,
                )
            ),
            scalar_histogram=allocate_normalized_group_histogram_counts(
                complete_statistics.row_energy,
                document_count * scalar_capacity,
            ),
        ),
        complete_coefficient_rows=complete_row_layout.document_offsets.diff(),
        complete_scalar_counts=basis_row_layout_document_scalar_counts(
            complete_row_layout
        ),
        retained_coefficient_rows=(
            conditioning_rows.layout.document_offsets.diff()
        ),
        retained_scalar_counts=basis_row_layout_document_scalar_counts(
            conditioning_rows.layout
        ),
        selection_rejection_squared_error=(
            complete_statistics.document_energy
            - target.retained_coefficient_energy
        ).to(torch.float64),
        conditioning_squared_error_delta=float64_zeros.clone(),
        total_squared_error_delta=float64_zeros.clone(),
        population_normalized_total_squared_error_delta=float64_zeros.clone(),
        reconstruction_coefficient_rows=int64_zeros.clone(),
        matched_squared_error=float64_zeros.clone(),
        matched_scalar_counts=int64_zeros.clone(),
        coordinate_covariance_delta=(
            allocate_grouped_coordinate_covariance_accumulator(
                complete_statistics.row_energy,
                document_count,
                coordinate_count,
            )
        ),
        scalar_histogram_delta=allocate_normalized_group_histogram_counts(
            complete_statistics.row_energy,
            document_count * scalar_capacity,
        ),
    )


def accumulate_task_basis_coefficient_metric_baseline_cover_(
    accumulator: TaskBasisCoefficientMetricAccumulator,
    target_values: torch.Tensor,
    target_layout: PackedBasisLayout,
    normalized_coordinates: torch.Tensor,
) -> None:
    """Fold one bounded complete-row zero-reconstruction baseline cover."""

    rows = target_layout.rows
    scalar_counts = rows.valid_counts
    squared_magnitude = _basis_cover_squared_error(
        target_values,
        torch.zeros_like(target_values),
        scalar_counts,
    )
    population_sigmas = coefficient_population_sigmas(
        target_layout.population_sigma,
        target_layout.population_sigma_positions,
        target_values,
    )
    accumulator.baseline.population_normalized_total_squared_error.index_add_(
        0,
        rows.document_ids,
        squared_magnitude / population_sigmas.to(torch.float64).square(),
    )
    accumulate_grouped_coordinate_covariance_(
        accumulator.baseline.coordinate_covariance,
        squared_magnitude,
        rows.document_ids,
        normalized_coordinates,
    )
    scalar_capacity = accumulator.scalar_capacity
    lanes = torch.arange(
        scalar_capacity,
        dtype=torch.int64,
        device=target_values.device,
    )
    live = lanes[None, :] < scalar_counts[:, None]
    scalar_groups = (
        rows.document_ids[:, None] * scalar_capacity + lanes[None]
    ).expand_as(live)[live]
    accumulate_normalized_group_histogram_counts_(
        accumulator.baseline.scalar_histogram,
        target_values[live],
        torch.zeros_like(target_values[live]),
        scalar_groups,
        population_sigmas[:, None].expand_as(live)[live],
    )


def accumulate_task_basis_coefficient_metric_cover_(
    accumulator: TaskBasisCoefficientMetricAccumulator,
    cover: BasisCoefficientMetricCover,
    normalized_coordinates: torch.Tensor,
) -> None:
    """Replace baseline zeros with one bounded decoder-owned row span."""

    rows = cover.layout.rows
    scalar_counts = rows.valid_counts
    scalar_capacity = accumulator.scalar_capacity
    conditioning_membership = basis_complete_row_membership(
        accumulator.conditioning_membership_index,
        cover.layout.complete_row_storage_positions,
    )
    conditioning_values = accumulator.conditioning_rows.values.new_zeros(
        scalar_counts.shape[0],
        scalar_capacity,
    )
    conditioning_values.index_copy_(
        0,
        conditioning_membership.request_positions,
        accumulator.conditioning_rows.values.index_select(
            0,
            conditioning_membership.member_positions,
        )[:, :scalar_capacity],
    )
    conditioning_present = torch.zeros(
        scalar_counts.shape[0],
        dtype=torch.bool,
        device=scalar_counts.device,
    )
    conditioning_present.index_fill_(
        0,
        conditioning_membership.request_positions,
        True,
    )
    conditioning_scalar_counts = torch.zeros_like(
        scalar_counts,
        dtype=torch.int64,
    )
    conditioning_scalar_counts.index_copy_(
        0,
        conditioning_membership.request_positions,
        accumulator.conditioning_rows.layout.valid_counts.index_select(
            0,
            conditioning_membership.member_positions,
        ),
    )
    conditioning_union_scalar_counts = torch.where(
        conditioning_present,
        conditioning_scalar_counts,
        scalar_counts,
    )
    conditioning_reconstruction_error = _basis_cover_squared_error(
        conditioning_values,
        cover.reconstruction_values,
        conditioning_union_scalar_counts,
    )
    conditioning_zero_error = _basis_cover_squared_error(
        conditioning_values,
        torch.zeros_like(conditioning_values),
        conditioning_scalar_counts,
    )
    target_zero_error = _basis_cover_squared_error(
        cover.target_values,
        torch.zeros_like(cover.target_values),
        scalar_counts,
    )
    accumulator.conditioning_squared_error_delta.index_add_(
        0,
        rows.document_ids,
        conditioning_reconstruction_error - conditioning_zero_error,
    )
    total_error_delta = cover.squared_error - target_zero_error
    accumulator.total_squared_error_delta.index_add_(
        0,
        rows.document_ids,
        total_error_delta,
    )
    accumulator.population_normalized_total_squared_error_delta.index_add_(
        0,
        rows.document_ids,
        total_error_delta
        / cover.population_sigmas.to(torch.float64).square(),
    )
    accumulator.matched_squared_error.index_add_(
        0,
        rows.document_ids,
        cover.squared_error,
    )
    accumulator.reconstruction_coefficient_rows.index_add_(
        0,
        rows.document_ids,
        torch.ones_like(rows.document_ids),
    )
    accumulator.matched_scalar_counts.index_add_(
        0,
        rows.document_ids,
        scalar_counts,
    )
    accumulate_grouped_coordinate_covariance_(
        accumulator.coordinate_covariance_delta,
        total_error_delta,
        rows.document_ids,
        normalized_coordinates,
    )
    lanes = torch.arange(
        scalar_capacity,
        dtype=torch.int64,
        device=cover.target_values.device,
    )
    live = lanes[None, :] < scalar_counts[:, None]
    scalar_groups = (
        rows.document_ids[:, None] * scalar_capacity + lanes[None]
    ).expand_as(live)[live]
    _replace_zero_reconstruction_histogram_counts_(
        accumulator.scalar_histogram_delta,
        cover.reconstruction_values[live],
        scalar_groups,
        cover.population_sigmas[:, None].expand_as(live)[live],
    )


def finalize_task_basis_coefficient_metric_accumulator(
    accumulator: TaskBasisCoefficientMetricAccumulator,
    coordinate_names: tuple[str, ...],
) -> TaskBasisCoefficientMetricSummary:
    """Finalize one mergeable state after its complete cover relation."""

    metric_names, metric_columns, autoencoding_squared_error = (
        _basis_coefficient_document_metrics(accumulator)
    )
    primary = PrimaryTaskBasisDocumentMetrics(
        metric_names=metric_names,
        metric_columns=metric_columns,
        autoencoding_squared_error=autoencoding_squared_error,
        retained_coefficient_rows=accumulator.retained_coefficient_rows,
        retained_scalar_counts=accumulator.retained_scalar_counts,
    )
    covariance_names, covariance = finalize_grouped_coordinate_covariance(
        GroupedCoordinateCovarianceAccumulator(
            *(
                baseline + delta
                for baseline, delta in zip(
                    accumulator.baseline.coordinate_covariance,
                    accumulator.coordinate_covariance_delta,
                    strict=True,
                )
            )
        ),
        coordinate_names,
        metric_name_prefix="coefficient_error_covariance_",
    )
    scalar_capacity = accumulator.scalar_capacity
    scalar_histogram = NormalizedGroupHistogramCounts(
        target=(
            accumulator.baseline.scalar_histogram.target
            + accumulator.scalar_histogram_delta.target
        ),
        reconstruction=(
            accumulator.baseline.scalar_histogram.reconstruction
            + accumulator.scalar_histogram_delta.reconstruction
        ),
    )
    group_count = scalar_histogram.target.shape[0]
    group_ids = torch.arange(
        group_count,
        device=scalar_histogram.target.device,
    )
    document_ids = torch.div(
        group_ids,
        scalar_capacity,
        rounding_mode="floor",
    )
    scalar_lanes = torch.remainder(group_ids, scalar_capacity)
    active = scalar_lanes < accumulator.runtime_scalar_counts.index_select(
        0,
        document_ids,
    )
    return TaskBasisCoefficientMetricSummary(
        primary=primary,
        covariance_metric_names=covariance_names,
        covariance=covariance,
        histogram_document_ids=document_ids[active],
        histogram_scalar_lanes=scalar_lanes[active],
        histogram_kl=finalize_normalized_group_histogram_kl(
            scalar_histogram
        )[active],
    )


class PackedTaskMetricCoordinateRows(NamedTuple):
    """Ragged named coordinates aligned with metric population rows."""

    values: torch.Tensor
    row_offsets: torch.Tensor
    axis_positions: torch.Tensor


def task_metric_coordinate_rows_from_mixed_radix_ordinals(
    ordinals: torch.Tensor,
    document_ids: torch.Tensor,
    extent_values: torch.Tensor,
    axis_document_offsets: torch.Tensor,
    decomposition_axis_counts: torch.Tensor,
    output_axis_counts: torch.Tensor,
    axis_catalog_count: int,
) -> PackedTaskMetricCoordinateRows:
    """Decompose document-local ordinals into ragged mixed-radix rows."""

    row_output_counts = output_axis_counts.index_select(0, document_ids)
    row_offsets = exclusive_prefix_offsets(row_output_counts)
    coordinate_rows = packed_owner_ids(row_offsets)
    coordinate_values = packed_owner_local_positions(
        row_offsets,
        coordinate_rows,
    )
    axis_positions = coordinate_values.clone()
    remaining = ordinals.clone()
    row_decomposition_counts = decomposition_axis_counts.index_select(
        0,
        document_ids,
    )
    for axis_position in reversed(range(axis_catalog_count)):
        active_rows = torch.nonzero(
            row_decomposition_counts > axis_position
        ).flatten()
        active_documents = document_ids.index_select(0, active_rows)
        extents = extent_values.index_select(
            0,
            axis_document_offsets.index_select(0, active_documents)
            + axis_position,
        )
        active_remaining = remaining.index_select(0, active_rows)
        axis_coordinates = torch.remainder(active_remaining, extents)
        remaining.index_copy_(
            0,
            active_rows,
            torch.div(active_remaining, extents, rounding_mode="floor"),
        )
        emitted = output_axis_counts.index_select(0, active_documents) > (
            axis_position
        )
        emitted_rows = active_rows[emitted]
        coordinate_values.index_copy_(
            0,
            row_offsets.index_select(0, emitted_rows) + axis_position,
            axis_coordinates[emitted],
        )
    return PackedTaskMetricCoordinateRows(
        coordinate_values,
        row_offsets,
        axis_positions,
    )


def mixed_radix_ordinals_from_task_metric_coordinate_rows(
    coordinates: PackedTaskMetricCoordinateRows,
    document_ids: torch.Tensor,
    extent_values: torch.Tensor,
    axis_document_offsets: torch.Tensor,
    axis_catalog_count: int,
) -> torch.Tensor:
    """Compose ragged mixed-radix coordinate rows into document-local ordinals."""

    match coordinates:
        case PackedTaskMetricCoordinateRows(
            values=coordinate_values,
            row_offsets=row_offsets,
            axis_positions=axis_positions,
        ):
            pass
    coordinate_rows = packed_owner_ids(row_offsets)
    ordinals = document_ids.new_zeros(document_ids.shape[0])
    for axis_position in range(axis_catalog_count):
        entries = torch.nonzero(axis_positions.eq(axis_position)).flatten()
        rows = coordinate_rows.index_select(0, entries)
        documents = document_ids.index_select(0, rows)
        extents = extent_values.index_select(
            0,
            axis_document_offsets.index_select(0, documents)
            + axis_position,
        )
        ordinals.index_copy_(
            0,
            rows,
            ordinals.index_select(0, rows) * extents
            + coordinate_values.index_select(0, entries),
        )
    return ordinals


def packed_task_metric_coordinate_rows(
    coordinates: torch.Tensor,
) -> PackedTaskMetricCoordinateRows:
    """Lower one dense coordinate matrix to the sole ragged row grammar."""

    row_count, axis_count = coordinates.shape
    return PackedTaskMetricCoordinateRows(
        values=coordinates.to(torch.int64).reshape(-1),
        row_offsets=torch.arange(
            row_count + 1,
            dtype=torch.int64,
            device=coordinates.device,
        )
        * axis_count,
        axis_positions=torch.arange(
            axis_count,
            dtype=torch.int64,
            device=coordinates.device,
        ).repeat(row_count),
    )


def concatenate_packed_task_metric_coordinate_rows(
    relations: tuple[PackedTaskMetricCoordinateRows, ...],
) -> PackedTaskMetricCoordinateRows:
    """Concatenate ragged coordinate rows without rebuilding their axes."""

    return PackedTaskMetricCoordinateRows(
        values=torch.cat(
            tuple(relation.values.to(torch.int64) for relation in relations)
        ),
        row_offsets=concatenate_offsets(
            tuple(relation.row_offsets for relation in relations)
        ),
        axis_positions=torch.cat(
            tuple(relation.axis_positions for relation in relations)
        ),
    )


def task_metric_coordinate_column(
    coordinates: PackedTaskMetricCoordinateRows,
    axis_position: int,
) -> torch.Tensor:
    """Select one uniquely present named coordinate from every row."""

    row_ids = torch.repeat_interleave(
        torch.arange(
            coordinates.row_offsets.shape[0] - 1,
            dtype=torch.int64,
            device=coordinates.values.device,
        ),
        coordinates.row_offsets.diff(),
    )
    present = coordinates.axis_positions.eq(axis_position)
    return coordinates.values[present].index_select(
        0,
        torch.argsort(row_ids[present], stable=True),
    )


def select_packed_task_metric_coordinate_rows(
    coordinates: PackedTaskMetricCoordinateRows,
    row_positions: torch.Tensor,
) -> PackedTaskMetricCoordinateRows:
    """Select ragged coordinate rows in caller order without padding."""

    counts = coordinates.row_offsets.diff().index_select(0, row_positions)
    row_offsets = exclusive_prefix_offsets(counts)
    output_rows = packed_owner_ids(row_offsets)
    source_positions = (
        coordinates.row_offsets.index_select(
            0,
            row_positions.index_select(0, output_rows),
        )
        + packed_owner_local_positions(row_offsets, output_rows)
    )
    return PackedTaskMetricCoordinateRows(
        values=coordinates.values.to(torch.int64).index_select(
            0,
            source_positions,
        ),
        row_offsets=row_offsets,
        axis_positions=coordinates.axis_positions.index_select(
            0,
            source_positions,
        ),
    )


def prepend_packed_task_metric_coordinate_column(
    values: torch.Tensor,
    coordinates: PackedTaskMetricCoordinateRows,
) -> PackedTaskMetricCoordinateRows:
    """Prepend one present coordinate to every ragged population row."""

    counts = coordinates.row_offsets.diff() + 1
    row_offsets = exclusive_prefix_offsets(counts)
    rows = packed_owner_ids(row_offsets)
    local_positions = packed_owner_local_positions(row_offsets, rows)
    prepended = local_positions.eq(0)
    output_values = local_positions.clone()
    axis_positions = local_positions.clone()
    output_values[prepended] = values.index_select(0, rows[prepended])
    retained_entries = torch.nonzero(~prepended).flatten()
    source_positions = (
        coordinates.row_offsets.index_select(
            0,
            rows.index_select(0, retained_entries),
        )
        + local_positions.index_select(0, retained_entries)
        - 1
    )
    output_values.index_copy_(
        0,
        retained_entries,
        coordinates.values.index_select(0, source_positions),
    )
    axis_positions.index_copy_(
        0,
        retained_entries,
        coordinates.axis_positions.index_select(0, source_positions) + 1,
    )
    return PackedTaskMetricCoordinateRows(
        output_values,
        row_offsets,
        axis_positions,
    )


class TaskMetricTable(NamedTuple):
    """A retained device relation with explicit ragged row coordinates."""

    name: str
    axis_names: tuple[str, ...]
    axis_coordinates: PackedTaskMetricCoordinateRows
    metric_names: tuple[str, ...]
    metric_columns: torch.Tensor


class TaskMetricRelation(NamedTuple):
    """Measured tables plus the populations allowed to cross the host seam."""

    basis_name: str
    retained_population_tables: tuple[str, ...]
    tables: tuple[TaskMetricTable, ...]


def task_basis_coordinate_metric_relation(
    summary: TaskBasisCoefficientMetricSummary,
    source_identities: torch.Tensor,
    *,
    basis_name: str,
    scalar_axis_name: str,
    retained_population_tables: tuple[str, ...],
    additional_tables: tuple[TaskMetricTable, ...] = (),
) -> TaskMetricRelation:
    """Assemble the retained relation from one already-complete row sweep."""
    primary = summary.primary
    return TaskMetricRelation(
        basis_name=basis_name,
        retained_population_tables=retained_population_tables,
        tables=(
            TaskMetricTable(
                name="document",
                axis_names=("source_identity",),
                axis_coordinates=packed_task_metric_coordinate_rows(
                    source_identities[:, None]
                ),
                metric_names=primary.metric_names,
                metric_columns=primary.metric_columns,
            ),
            TaskMetricTable(
                name="coefficient_error_covariance",
                axis_names=("source_identity",),
                axis_coordinates=packed_task_metric_coordinate_rows(
                    source_identities[:, None]
                ),
                metric_names=summary.covariance_metric_names,
                metric_columns=summary.covariance,
            ),
            TaskMetricTable(
                name="coefficient_component_histogram",
                axis_names=("source_identity", scalar_axis_name),
                axis_coordinates=packed_task_metric_coordinate_rows(
                    torch.stack(
                        (
                            source_identities.index_select(
                                0,
                                summary.histogram_document_ids,
                            ),
                            summary.histogram_scalar_lanes,
                        ),
                        dim=1,
                    )
                ),
                metric_names=("coefficient_histogram_kl",),
                metric_columns=summary.histogram_kl[:, None],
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
        axis_coordinates=packed_task_metric_coordinate_rows(
            source_identities[:, None]
        ),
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
        axis_coordinates=packed_task_metric_coordinate_rows(
            source_identities.index_select(
                0,
                observed_documents,
            )[:, None]
        ),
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
    "BasisCoefficientMetricCover",
    "BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES",
    "GroupedCoefficientCoverMetricAccumulator",
    "GroupedCoefficientCoverMetricSummary",
    "GroupedCoordinateCovarianceAccumulator",
    "NormalizedGroupHistogramCounts",
    "PrimaryTaskBasisDocumentMetrics",
    "PackedTaskMetricCoordinateRows",
    "TaskBasisCoefficientMetricAccumulator",
    "TaskBasisCoefficientMetricBaseline",
    "TaskBasisCoefficientMetricSummary",
    "TaskMetricRelation",
    "TaskMetricTable",
    "accumulate_task_basis_coefficient_metric_cover_",
    "accumulate_task_basis_coefficient_metric_baseline_cover_",
    "accumulate_grouped_coefficient_cover_metric_",
    "accumulate_normalized_group_histogram_counts_",
    "accumulate_grouped_coordinate_covariance_",
    "allocate_task_basis_coefficient_metric_accumulator",
    "allocate_grouped_coefficient_cover_metric_accumulator",
    "allocate_grouped_coordinate_covariance_accumulator",
    "allocate_normalized_group_histogram_counts",
    "basis_coefficient_metric_cover",
    "epsilon_rate_observation_metric_table",
    "finalize_task_basis_coefficient_metric_accumulator",
    "finalize_grouped_coefficient_cover_metric_accumulator",
    "finalize_normalized_group_histogram_kl",
    "finalize_grouped_coordinate_covariance",
    "mixed_radix_ordinals_from_task_metric_coordinate_rows",
    "normalized_group_histogram_kl",
    "packed_task_metric_coordinate_rows",
    "prepend_packed_task_metric_coordinate_column",
    "concatenate_packed_task_metric_coordinate_rows",
    "realized_coefficient_selection_metric_table",
    "select_packed_task_metric_coordinate_rows",
    "task_basis_coordinate_metric_relation",
    "task_metric_coordinate_column",
    "task_metric_coordinate_rows_from_mixed_radix_ordinals",
    "task_metric_table",
]
