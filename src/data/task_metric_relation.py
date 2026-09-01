"""Tensor tables shared by task losses and terminal evaluation."""

from __future__ import annotations

from typing import Iterator, NamedTuple

import torch

from .basis_rows import (
    PackedBasisLayout,
    PackedBasisRows,
    RealizedTaskBasisSelectionRateReceipt,
    basis_complete_row_storage_positions,
    basis_row_layout_document_scalar_counts,
)
from .coefficient_population_preconditioning import (
    coefficient_population_sigmas,
)
from .document_lowering import (
    SelectedTaskBasisDocuments,
    complete_task_basis_rows,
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

    document_ids: torch.Tensor
    addresses: torch.Tensor
    complete_row_positions: torch.Tensor
    complete_row_storage_positions: torch.Tensor
    target_values: torch.Tensor
    reconstruction_values: torch.Tensor
    scalar_counts: torch.Tensor
    reconstruction_present: torch.Tensor
    reconstruction_scalar_counts: torch.Tensor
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


class GroupedCoordinateCovarianceAccumulator(NamedTuple):
    """Compact mergeable state for weighted grouped coordinate covariance."""

    total_weight: torch.Tensor
    mean: torch.Tensor
    centered_products: torch.Tensor


class TaskBasisCoefficientMetricAccumulator(NamedTuple):
    """Mergeable compact state for one complete coefficient-row sweep."""

    conditioning_rows: PackedBasisRows
    conditioning_storage_positions: torch.Tensor
    conditioning_order: torch.Tensor
    scalar_capacity: int
    active_scalar_counts: torch.Tensor
    complete_coefficient_rows: torch.Tensor
    complete_scalar_counts: torch.Tensor
    retained_coefficient_rows: torch.Tensor
    retained_scalar_counts: torch.Tensor
    selection_rejection_squared_error: torch.Tensor
    conditioning_reconstruction_squared_error: torch.Tensor
    total_squared_error: torch.Tensor
    population_normalized_total_squared_error: torch.Tensor
    reconstruction_coefficient_rows: torch.Tensor
    matched_squared_error: torch.Tensor
    matched_scalar_counts: torch.Tensor
    coordinate_covariance: GroupedCoordinateCovarianceAccumulator
    scalar_histogram: NormalizedGroupHistogramCounts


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


def _sorted_complete_storage_members(
    rows: PackedBasisRows,
    complete_layout: PackedBasisLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    storage_positions = basis_complete_row_storage_positions(
        complete_layout,
        rows.layout.document_ids,
        rows.layout.complete_row_positions,
    )
    order = torch.argsort(storage_positions, stable=True)
    return storage_positions.index_select(0, order), order


def _member_values_in_complete_cover(
    member: PackedBasisRows,
    sorted_storage_positions: torch.Tensor,
    sorted_member_positions: torch.Tensor,
    cover_storage_positions: torch.Tensor,
    scalar_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    values = member.values.new_zeros(
        cover_storage_positions.shape[0],
        scalar_capacity,
    )
    present = torch.zeros(
        cover_storage_positions.shape[0],
        dtype=torch.bool,
        device=cover_storage_positions.device,
    )
    scalar_counts = torch.zeros(
        cover_storage_positions.shape[0],
        dtype=torch.int64,
        device=cover_storage_positions.device,
    )
    match sorted_storage_positions.shape[0]:
        case 0:
            return values, present, scalar_counts
        case _:
            pass
    sources = torch.searchsorted(
        sorted_storage_positions,
        cover_storage_positions,
    )
    bounded_sources = sources.clamp_max(sorted_storage_positions.shape[0] - 1)
    present = sources.lt(sorted_storage_positions.shape[0]) & (
        sorted_storage_positions.index_select(0, bounded_sources)
        == cover_storage_positions
    )
    destinations = torch.nonzero(present).flatten()
    values.index_copy_(
        0,
        destinations,
        member.values.index_select(
            0,
            sorted_member_positions.index_select(
                0,
                bounded_sources.index_select(0, destinations),
            ),
        )[:, :scalar_capacity],
    )
    scalar_counts.index_copy_(
        0,
        destinations,
        member.layout.valid_counts.index_select(
            0,
            sorted_member_positions.index_select(
                0,
                bounded_sources.index_select(0, destinations),
            ),
        ),
    )
    return values, present, scalar_counts


def basis_coefficient_metric_covers(
    target: PackedBasisRows,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
    *,
    scalar_capacity: int,
) -> Iterator[BasisCoefficientMetricCover]:
    """Stream complete rows aligned to decoder-selected rows.

    The target is the complete source-authored relation.  Production decoder
    rows come from ``select_basis_layout_positions(complete_layout, ...)``;
    this reduction therefore streams the complete identity domain once and
    never materializes target/reconstruction population tensors.
    """

    reconstruction_storage, reconstruction_order = (
        _sorted_complete_storage_members(reconstruction, complete_layout)
    )
    row_count = target.values.shape[0]
    for begin in range(0, row_count, _TASK_METRIC_REDUCTION_CHUNK_ROWS):
        length = min(_TASK_METRIC_REDUCTION_CHUNK_ROWS, row_count - begin)
        row_slice = slice(begin, begin + length)
        storage_positions = basis_complete_row_storage_positions(
            complete_layout,
            target.layout.document_ids[row_slice],
            target.layout.complete_row_positions[row_slice],
        )
        (
            reconstruction_values,
            reconstruction_present,
            reconstruction_scalar_counts,
        ) = (
            _member_values_in_complete_cover(
                reconstruction,
                reconstruction_storage,
                reconstruction_order,
                storage_positions,
                scalar_capacity,
            )
        )
        target_values = target.values[row_slice, :scalar_capacity]
        scalar_counts = target.layout.valid_counts[row_slice]
        sigma_positions = complete_layout.population_sigma_positions.index_select(
            0,
            storage_positions,
        )
        yield BasisCoefficientMetricCover(
            document_ids=target.layout.document_ids[row_slice],
            addresses=target.layout.addresses[row_slice],
            complete_row_positions=target.layout.complete_row_positions[row_slice],
            complete_row_storage_positions=storage_positions,
            target_values=target_values,
            reconstruction_values=reconstruction_values,
            scalar_counts=scalar_counts,
            reconstruction_present=reconstruction_present,
            reconstruction_scalar_counts=reconstruction_scalar_counts,
            squared_error=_basis_cover_squared_error(
                target_values,
                reconstruction_values,
                scalar_counts,
            ),
            population_sigmas=coefficient_population_sigmas(
                complete_layout.population_sigma,
                sigma_positions,
                target_values,
            ),
        )


def basis_coefficient_metric_cover_from_layout(
    target: PackedBasisRows,
    reconstruction_values: torch.Tensor,
    reconstruction_layout: PackedBasisLayout,
) -> BasisCoefficientMetricCover:
    """Align one decoder-owned layout directly to complete target storage."""

    storage_positions = reconstruction_layout.complete_row_storage_positions
    rows = reconstruction_layout.rows
    target_values = target.values.index_select(0, storage_positions)[
        :, : reconstruction_values.shape[1]
    ]
    scalar_counts = target.layout.valid_counts.index_select(
        0,
        storage_positions,
    )
    return BasisCoefficientMetricCover(
        document_ids=rows.document_ids,
        addresses=rows.addresses,
        complete_row_positions=rows.complete_row_positions,
        complete_row_storage_positions=storage_positions,
        target_values=target_values,
        reconstruction_values=reconstruction_values,
        scalar_counts=scalar_counts,
        reconstruction_present=torch.ones(
            storage_positions.shape[0],
            dtype=torch.bool,
            device=storage_positions.device,
        ),
        reconstruction_scalar_counts=rows.valid_counts,
        squared_error=_basis_cover_squared_error(
            target_values,
            reconstruction_values,
            scalar_counts,
        ),
        population_sigmas=coefficient_population_sigmas(
            reconstruction_layout.population_sigma,
            reconstruction_layout.population_sigma_positions,
            target_values,
        ),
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
    cross_term = (
        accumulator.total_squared_error
        - accumulator.selection_rejection_squared_error
        - accumulator.conditioning_reconstruction_squared_error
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
                accumulator.conditioning_reconstruction_squared_error
                / retained_scalars.clamp_min(1.0),
                torch.full_like(
                    accumulator.conditioning_reconstruction_squared_error,
                    torch.nan,
                ),
            ),
            accumulator.conditioning_reconstruction_squared_error
            / complete_scalars,
            accumulator.total_squared_error / complete_scalars,
            accumulator.population_normalized_total_squared_error
            / complete_scalars,
            cross_term / complete_scalars,
        ),
        dim=1,
    )
    return (
        names,
        columns,
        accumulator.conditioning_reconstruction_squared_error,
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
        mean=torch.zeros(
            group_count,
            coordinate_count,
            dtype=torch.float64,
            device=reference.device,
        ),
        centered_products=torch.zeros(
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
    total_weight, mean, centered_products = accumulator
    float64_tiny = torch.finfo(torch.float64).tiny
    chunk_weights = row_weights.to(torch.float64)
    coordinates = normalized_coordinates.to(torch.float64)
    chunk_weight = torch.zeros_like(total_weight).index_add(
        0,
        group_ids,
        chunk_weights,
    )
    chunk_mean = torch.zeros_like(mean).index_add(
        0,
        group_ids,
        chunk_weights[:, None] * coordinates,
    ) / chunk_weight.clamp_min(float64_tiny)[:, None]
    centered = coordinates - chunk_mean.index_select(0, group_ids)
    chunk_centered_products = torch.stack(
        tuple(
            torch.zeros_like(chunk_weight).index_add(
                0,
                group_ids,
                chunk_weights * centered[:, left] * centered[:, right],
            )
            for left, right in coordinate_pairs
        ),
        dim=1,
    )
    merged_weight = total_weight + chunk_weight
    delta = chunk_mean - mean
    chunk_share = chunk_weight / merged_weight.clamp_min(float64_tiny)
    merge_weight = (
        total_weight * chunk_weight / merged_weight.clamp_min(float64_tiny)
    )
    delta_products = torch.stack(
        tuple(
            delta[:, left] * delta[:, right]
            for left, right in coordinate_pairs
        ),
        dim=1,
    )
    centered_products.add_(
        chunk_centered_products + merge_weight[:, None] * delta_products
    )
    mean.add_(delta * chunk_share[:, None])
    total_weight.copy_(merged_weight)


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
    total_weight, _, centered_products = accumulator
    float64_tiny = torch.finfo(torch.float64).tiny
    return (
        metric_names,
        centered_products / total_weight.clamp_min(float64_tiny)[:, None],
    )


def merge_grouped_coordinate_covariance_accumulator_(
    destination: GroupedCoordinateCovarianceAccumulator,
    source: GroupedCoordinateCovarianceAccumulator,
) -> None:
    """Merge two compact covariance states without replaying their rows."""

    destination_weight, destination_mean, destination_products = destination
    source_weight, source_mean, source_products = source
    merged_weight = destination_weight + source_weight
    tiny = torch.finfo(torch.float64).tiny
    delta = source_mean - destination_mean
    coordinate_pairs = tuple(
        (left, right)
        for left in range(destination_mean.shape[1])
        for right in range(left, destination_mean.shape[1])
    )
    match coordinate_pairs:
        case ():
            destination_weight.copy_(merged_weight)
            return
        case _:
            pass
    merge_weight = (
        destination_weight * source_weight / merged_weight.clamp_min(tiny)
    )
    delta_products = torch.stack(
        tuple(
            delta[:, left] * delta[:, right]
            for left, right in coordinate_pairs
        ),
        dim=1,
    )
    destination_products.add_(
        source_products + merge_weight[:, None] * delta_products
    )
    destination_mean.add_(
        delta * (source_weight / merged_weight.clamp_min(tiny))[:, None]
    )
    destination_weight.copy_(merged_weight)


def allocate_task_basis_coefficient_metric_accumulator(
    target: SelectedTaskBasisDocuments,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    complete_layout: PackedBasisLayout,
    active_scalar_counts: torch.Tensor,
    *,
    coordinate_count: int,
) -> TaskBasisCoefficientMetricAccumulator:
    """Allocate compact state shared by every coefficient metric column."""

    complete_rows = complete_task_basis_rows(target.complete)
    document_count = complete_rows.layout.document_offsets.shape[0] - 1
    scalar_capacity = complete_rows.values.shape[1]
    conditioning_storage, conditioning_order = (
        _sorted_complete_storage_members(conditioning_rows, complete_layout)
    )
    float64_zeros = torch.zeros(
        document_count,
        dtype=torch.float64,
        device=complete_rows.values.device,
    )
    int64_zeros = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=complete_rows.values.device,
    )
    return TaskBasisCoefficientMetricAccumulator(
        conditioning_rows=conditioning_rows,
        conditioning_storage_positions=conditioning_storage,
        conditioning_order=conditioning_order,
        scalar_capacity=scalar_capacity,
        active_scalar_counts=active_scalar_counts,
        complete_coefficient_rows=(
            complete_rows.layout.document_offsets.diff()
        ),
        complete_scalar_counts=basis_row_layout_document_scalar_counts(
            complete_rows.layout
        ),
        retained_coefficient_rows=(
            conditioning_rows.layout.document_offsets.diff()
        ),
        retained_scalar_counts=basis_row_layout_document_scalar_counts(
            conditioning_rows.layout
        ),
        selection_rejection_squared_error=(
            target.complete.coefficient_energy - conditioning_energy
        ).to(torch.float64),
        conditioning_reconstruction_squared_error=float64_zeros.clone(),
        total_squared_error=float64_zeros.clone(),
        population_normalized_total_squared_error=float64_zeros.clone(),
        reconstruction_coefficient_rows=int64_zeros.clone(),
        matched_squared_error=float64_zeros.clone(),
        matched_scalar_counts=int64_zeros.clone(),
        coordinate_covariance=(
            allocate_grouped_coordinate_covariance_accumulator(
                complete_rows.values,
                document_count,
                coordinate_count,
            )
        ),
        scalar_histogram=allocate_normalized_group_histogram_counts(
            complete_rows.values,
            document_count * scalar_capacity,
        ),
    )


def accumulate_task_basis_coefficient_metric_cover_(
    accumulator: TaskBasisCoefficientMetricAccumulator,
    cover: BasisCoefficientMetricCover,
    normalized_coordinates: torch.Tensor,
) -> None:
    """Fold one bounded target/reconstruction cover into every shared metric."""

    scalar_capacity = accumulator.scalar_capacity
    (
        conditioning_values,
        conditioning_present,
        conditioning_scalar_counts,
    ) = _member_values_in_complete_cover(
        accumulator.conditioning_rows,
        accumulator.conditioning_storage_positions,
        accumulator.conditioning_order,
        cover.complete_row_storage_positions,
        scalar_capacity,
    )
    conditioning_union_scalar_counts = torch.where(
        conditioning_present,
        conditioning_scalar_counts,
        torch.where(
            cover.reconstruction_present,
            cover.reconstruction_scalar_counts,
            torch.zeros_like(cover.scalar_counts),
        ),
    )
    accumulator.conditioning_reconstruction_squared_error.index_add_(
        0,
        cover.document_ids,
        _basis_cover_squared_error(
            conditioning_values,
            cover.reconstruction_values,
            conditioning_union_scalar_counts,
        ),
    )
    accumulator.total_squared_error.index_add_(
        0,
        cover.document_ids,
        cover.squared_error,
    )
    accumulator.population_normalized_total_squared_error.index_add_(
        0,
        cover.document_ids,
        cover.squared_error
        / cover.population_sigmas.to(torch.float64).square(),
    )
    accumulator.matched_squared_error.index_add_(
        0,
        cover.document_ids,
        cover.squared_error * cover.reconstruction_present.to(torch.float64),
    )
    accumulator.reconstruction_coefficient_rows.index_add_(
        0,
        cover.document_ids,
        cover.reconstruction_present.to(torch.int64),
    )
    accumulator.matched_scalar_counts.index_add_(
        0,
        cover.document_ids,
        cover.reconstruction_scalar_counts,
    )
    accumulate_grouped_coordinate_covariance_(
        accumulator.coordinate_covariance,
        cover.squared_error,
        cover.document_ids,
        normalized_coordinates,
    )
    lanes = torch.arange(
        scalar_capacity,
        dtype=torch.int64,
        device=cover.target_values.device,
    )
    live = lanes[None, :] < cover.scalar_counts[:, None]
    scalar_groups = (
        cover.document_ids[:, None] * scalar_capacity + lanes[None]
    ).expand_as(live)[live]
    accumulate_normalized_group_histogram_counts_(
        accumulator.scalar_histogram,
        cover.target_values[live],
        cover.reconstruction_values[live],
        scalar_groups,
        cover.population_sigmas[:, None].expand_as(live)[live],
    )


def merge_task_basis_coefficient_metric_accumulator_(
    destination: TaskBasisCoefficientMetricAccumulator,
    source: TaskBasisCoefficientMetricAccumulator,
) -> None:
    """Merge disjoint cover states without materializing their row population."""

    destination.conditioning_reconstruction_squared_error.add_(
        source.conditioning_reconstruction_squared_error
    )
    destination.total_squared_error.add_(source.total_squared_error)
    destination.population_normalized_total_squared_error.add_(
        source.population_normalized_total_squared_error
    )
    destination.reconstruction_coefficient_rows.add_(
        source.reconstruction_coefficient_rows
    )
    destination.matched_squared_error.add_(source.matched_squared_error)
    destination.matched_scalar_counts.add_(source.matched_scalar_counts)
    merge_grouped_coordinate_covariance_accumulator_(
        destination.coordinate_covariance,
        source.coordinate_covariance,
    )
    destination.scalar_histogram.target.add_(source.scalar_histogram.target)
    destination.scalar_histogram.reconstruction.add_(
        source.scalar_histogram.reconstruction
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
        accumulator.coordinate_covariance,
        coordinate_names,
        metric_name_prefix="coefficient_error_covariance_",
    )
    scalar_capacity = accumulator.scalar_capacity
    group_count = accumulator.scalar_histogram.target.shape[0]
    group_ids = torch.arange(
        group_count,
        device=accumulator.scalar_histogram.target.device,
    )
    document_ids = torch.div(
        group_ids,
        scalar_capacity,
        rounding_mode="floor",
    )
    scalar_lanes = torch.remainder(group_ids, scalar_capacity)
    active = scalar_lanes < accumulator.active_scalar_counts.index_select(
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
            accumulator.scalar_histogram
        )[active],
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
                axis_coordinates=source_identities[:, None],
                metric_names=primary.metric_names,
                metric_columns=primary.metric_columns,
            ),
            TaskMetricTable(
                name="coefficient_error_covariance",
                axis_names=("source_identity",),
                axis_coordinates=source_identities[:, None],
                metric_names=summary.covariance_metric_names,
                metric_columns=summary.covariance,
            ),
            TaskMetricTable(
                name="coefficient_component_histogram",
                axis_names=("source_identity", scalar_axis_name),
                axis_coordinates=torch.stack(
                    (
                        source_identities.index_select(
                            0,
                            summary.histogram_document_ids,
                        ),
                        summary.histogram_scalar_lanes,
                    ),
                    dim=1,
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
    "BasisCoefficientMetricCover",
    "BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES",
    "GroupedCoordinateCovarianceAccumulator",
    "NormalizedGroupHistogramCounts",
    "PrimaryTaskBasisDocumentMetrics",
    "TaskBasisCoefficientMetricAccumulator",
    "TaskBasisCoefficientMetricSummary",
    "TaskMetricRelation",
    "TaskMetricTable",
    "accumulate_task_basis_coefficient_metric_cover_",
    "accumulate_normalized_group_histogram_counts_",
    "accumulate_grouped_coordinate_covariance_",
    "allocate_task_basis_coefficient_metric_accumulator",
    "allocate_grouped_coordinate_covariance_accumulator",
    "allocate_normalized_group_histogram_counts",
    "basis_coefficient_metric_covers",
    "basis_coefficient_metric_cover_from_layout",
    "epsilon_rate_observation_metric_table",
    "finalize_task_basis_coefficient_metric_accumulator",
    "finalize_normalized_group_histogram_kl",
    "finalize_grouped_coordinate_covariance",
    "merge_grouped_coordinate_covariance_accumulator_",
    "merge_task_basis_coefficient_metric_accumulator_",
    "normalized_group_histogram_kl",
    "realized_coefficient_selection_metric_table",
    "task_basis_coordinate_metric_relation",
    "task_metric_table",
]
