"""Tensor tables shared by task losses and terminal evaluation."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_rows import (
    PackedBasisLayout,
    PackedBasisRowLayout,
    basis_row_layout_document_runtime_scalar_counts,
    coefficient_row_document_scalar_counts,
    grouped_sum,
    live_row_energy,
)
from .coefficient_population_preconditioning import (
    PackedCoefficientPreconditioning,
    coefficient_population_sigmas,
)
from .product_refinement import concatenate_offsets


BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES = (
    "total_coefficient_mse",
)


class BasisCoefficientMetricCover(NamedTuple):
    """One bounded complete target cover aligned to its decoder-row selection.

    Decoder rows are constructed only by selecting positions from the same
    ``PackedBasisLayout``.  Their complete-row identities, valid scalar counts,
    addresses, and population coordinates therefore cannot be invented here.
    """

    layout: PackedBasisLayout
    reconstruction_values: torch.Tensor
    squared_error: torch.Tensor
    target_zero_squared_error: torch.Tensor
    scalar_groups: torch.Tensor
    reconstruction_scalars: torch.Tensor
    scalar_normalization: torch.Tensor


class _BasisCoefficientTargetMeasure(NamedTuple):
    """One bounded target relation shared by baseline and replacement."""

    squared_magnitude: torch.Tensor
    scalar_positions: torch.Tensor
    scalar_rows: torch.Tensor
    scalar_groups: torch.Tensor
    scalars: torch.Tensor
    normalization: torch.Tensor


class PrimaryTaskBasisDocumentMetrics(NamedTuple):
    """Invariant task-space reduction shared by every coefficient source."""

    metric_names: tuple[str, ...]
    metric_columns: torch.Tensor


class NormalizedGroupHistogramCounts(NamedTuple):
    target: torch.Tensor
    reconstruction: torch.Tensor


class TaskBasisCoefficientMetricBaseline(NamedTuple):
    """Zero-reconstruction authority retained apart from mergeable deltas."""

    total_squared_error: torch.Tensor
    scalar_histogram: NormalizedGroupHistogramCounts


class TaskBasisCoefficientMetricAccumulator(NamedTuple):
    """Mergeable compact state for one complete coefficient-row sweep."""

    scalar_capacity: int
    runtime_scalar_counts: torch.Tensor
    baseline: TaskBasisCoefficientMetricBaseline
    complete_scalar_counts: torch.Tensor
    total_squared_error_delta: torch.Tensor
    reconstruction_histogram_delta: torch.Tensor


class TaskBasisCoefficientMetricSummary(NamedTuple):
    """Finalized primary and scalar-lane measurements."""

    primary: PrimaryTaskBasisDocumentMetrics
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


def _accumulate_reconstruction_histogram_delta_(
    counts: torch.Tensor,
    reconstruction: torch.Tensor,
    groups: torch.Tensor,
    normalization: torch.Tensor,
) -> None:
    """Replace baseline zero bins for one present reconstruction span."""

    _accumulate_normalized_group_histogram_column_(
        counts,
        torch.zeros_like(reconstruction),
        groups,
        normalization,
        minimum=_COEFFICIENT_HISTOGRAM_MINIMUM,
        maximum=_COEFFICIENT_HISTOGRAM_MAXIMUM,
        multiplier=-1,
    )
    _accumulate_normalized_group_histogram_column_(
        counts,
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


def basis_coefficient_row_squared_error(
    target_values: torch.Tensor,
    reconstruction_values: torch.Tensor,
    scalar_counts: torch.Tensor,
) -> torch.Tensor:
    """Measure explicit row error without a relation-sized live mask."""

    match target_values.shape[0]:
        case 0:
            return target_values.new_empty((0,), dtype=torch.float64)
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
                    target_values[row_slice].to(torch.float64)
                    - reconstruction_values[row_slice].to(torch.float64)
                ).square()
                * live
            ).sum(1)
        )
    return torch.cat(tuple(chunks))


def _basis_coefficient_target_measure(
    target_values: torch.Tensor,
    valid_counts: torch.Tensor,
    document_ids: torch.Tensor,
    scalar_capacity: int,
    population_sigmas: torch.Tensor,
) -> _BasisCoefficientTargetMeasure:
    """Derive one bounded live target-scalar relation exactly once."""

    target_values = target_values[:, :scalar_capacity]
    lanes = torch.arange(
        scalar_capacity,
        dtype=torch.int64,
        device=target_values.device,
    )
    live = lanes[None, :] < valid_counts[:, None]
    scalar_positions = torch.arange(
        target_values.numel(),
        dtype=torch.int64,
        device=target_values.device,
    )[live.reshape(-1)]
    scalar_rows = torch.div(
        scalar_positions,
        scalar_capacity,
        rounding_mode="floor",
    )
    scalars = target_values.reshape(-1).index_select(0, scalar_positions)
    return _BasisCoefficientTargetMeasure(
        squared_magnitude=torch.zeros(
            target_values.shape[0],
            dtype=torch.float64,
            device=target_values.device,
        ).index_add(
            0,
            scalar_rows,
            scalars.to(torch.float64).square(),
        ),
        scalar_positions=scalar_positions,
        scalar_rows=scalar_rows,
        scalar_groups=(
            document_ids[:, None] * scalar_capacity + lanes[None]
        ).expand_as(live)[live],
        scalars=scalars,
        normalization=population_sigmas[:, None].expand_as(live)[live],
    )


def basis_coefficient_metric_cover(
    target_values: torch.Tensor,
    reconstruction_values: torch.Tensor,
    reconstruction_layout: PackedBasisLayout,
    population_sigmas: torch.Tensor,
) -> BasisCoefficientMetricCover:
    """Measure one row-aligned decoder span in restored task coordinates."""

    rows = reconstruction_layout.rows
    scalar_capacity = reconstruction_values.shape[1]
    target = _basis_coefficient_target_measure(
        target_values,
        rows.valid_counts,
        rows.document_ids,
        scalar_capacity,
        population_sigmas,
    )
    reconstruction_scalars = reconstruction_values.reshape(-1).index_select(
        0,
        target.scalar_positions,
    )
    return BasisCoefficientMetricCover(
        layout=reconstruction_layout,
        reconstruction_values=reconstruction_values,
        squared_error=torch.zeros_like(target.squared_magnitude).index_add(
            0,
            target.scalar_rows,
            (
                target.scalars.to(torch.float64)
                - reconstruction_scalars.to(torch.float64)
            ).square(),
        ),
        target_zero_squared_error=target.squared_magnitude,
        scalar_groups=target.scalar_groups,
        reconstruction_scalars=reconstruction_scalars,
        scalar_normalization=target.normalization,
    )


def _basis_coefficient_document_metrics(
    accumulator: TaskBasisCoefficientMetricAccumulator,
) -> tuple[tuple[str, ...], torch.Tensor]:
    """Measure the exhaustive shared task-coefficient MSE report."""

    complete_scalars = accumulator.complete_scalar_counts.to(torch.float64)
    total_squared_error = (
        accumulator.baseline.total_squared_error
        + accumulator.total_squared_error_delta
    )
    return BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES, (
        total_squared_error / complete_scalars.clamp_min(1.0)
    )[:, None]


def allocate_task_basis_coefficient_metric_baseline(
    scalar_capacity: int,
    complete_rows: PackedBasisRowLayout,
) -> TaskBasisCoefficientMetricBaseline:
    """Allocate the compact complete-target zero-reconstruction authority."""

    document_count = complete_rows.document_offsets.shape[0] - 1
    return TaskBasisCoefficientMetricBaseline(
        total_squared_error=torch.zeros(
            document_count,
            dtype=torch.float64,
            device=complete_rows.addresses.device,
        ),
        scalar_histogram=allocate_normalized_group_histogram_counts(
            complete_rows.addresses,
            document_count * scalar_capacity,
        ),
    )


def accumulate_task_basis_coefficient_metric_baseline_(
    baseline: TaskBasisCoefficientMetricBaseline,
    target_values: torch.Tensor,
    complete_rows: PackedBasisRowLayout,
    complete_row_positions: torch.Tensor,
    preconditioning: PackedCoefficientPreconditioning,
) -> None:
    """Fold one existing complete-value cover into compact FP64 authority."""

    document_ids = complete_rows.document_ids.index_select(
        0,
        complete_row_positions,
    )
    population_sigmas = coefficient_population_sigmas(
        preconditioning.population,
        preconditioning.complete_row_sigma_positions.index_select(
            0,
            complete_row_positions,
        ),
        target_values,
    )
    target = _basis_coefficient_target_measure(
        target_values,
        complete_rows.valid_counts.index_select(0, complete_row_positions),
        document_ids,
        target_values.shape[1],
        population_sigmas,
    )
    baseline.total_squared_error.index_add_(
        0,
        document_ids,
        target.squared_magnitude,
    )
    accumulate_normalized_group_histogram_counts_(
        baseline.scalar_histogram,
        target.scalars,
        torch.zeros_like(target.scalars),
        target.scalar_groups,
        target.normalization,
    )


def allocate_task_basis_coefficient_metric_accumulator(
    scalar_capacity: int,
    baseline: TaskBasisCoefficientMetricBaseline,
    complete_layout: PackedBasisLayout,
) -> TaskBasisCoefficientMetricAccumulator:
    """Allocate compact state shared by every coefficient metric column."""

    complete_row_layout = complete_layout.rows
    document_count = complete_row_layout.document_offsets.shape[0] - 1
    float64_zeros = torch.zeros(
        document_count,
        dtype=torch.float64,
        device=complete_row_layout.addresses.device,
    )
    return TaskBasisCoefficientMetricAccumulator(
        scalar_capacity=scalar_capacity,
        runtime_scalar_counts=(
            basis_row_layout_document_runtime_scalar_counts(
                complete_row_layout
            )
        ),
        baseline=baseline,
        complete_scalar_counts=coefficient_row_document_scalar_counts(
            complete_row_layout.valid_counts,
            complete_row_layout.document_ids,
            document_count,
        ),
        total_squared_error_delta=float64_zeros.clone(),
        reconstruction_histogram_delta=torch.zeros_like(
            baseline.scalar_histogram.reconstruction
        ),
    )


def accumulate_task_basis_coefficient_metric_cover_(
    accumulator: TaskBasisCoefficientMetricAccumulator,
    cover: BasisCoefficientMetricCover,
) -> None:
    """Replace selected baseline zeros with one decoder-owned row span."""

    rows = cover.layout.rows
    total_error_delta = cover.squared_error - cover.target_zero_squared_error
    accumulator.total_squared_error_delta.index_add_(
        0,
        rows.document_ids,
        total_error_delta,
    )
    _accumulate_reconstruction_histogram_delta_(
        accumulator.reconstruction_histogram_delta,
        cover.reconstruction_scalars,
        cover.scalar_groups,
        cover.scalar_normalization,
    )


def finalize_task_basis_coefficient_metric_accumulator(
    accumulator: TaskBasisCoefficientMetricAccumulator,
) -> TaskBasisCoefficientMetricSummary:
    """Finalize one mergeable state after its complete cover relation."""

    metric_names, metric_columns = _basis_coefficient_document_metrics(
        accumulator
    )
    primary = PrimaryTaskBasisDocumentMetrics(
        metric_names=metric_names,
        metric_columns=metric_columns,
    )
    scalar_capacity = accumulator.scalar_capacity
    scalar_histogram = NormalizedGroupHistogramCounts(
        target=accumulator.baseline.scalar_histogram.target,
        reconstruction=(
            accumulator.baseline.scalar_histogram.reconstruction
            + accumulator.reconstruction_histogram_delta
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


class RateDistortionFold(NamedTuple):
    """Bounded row-cover fold over one rate-ordered codec telescope."""

    envelope: torch.Tensor
    weights: torch.Tensor
    rate_steps: torch.Tensor


def open_rate_distortion_fold(
    row_count: int,
    rates: torch.Tensor,
) -> RateDistortionFold:
    """Allocate scalar state; no coefficient or codec payload is retained."""

    _, document_count = rates.shape
    return RateDistortionFold(
        envelope=torch.empty(row_count, dtype=torch.float32, device=rates.device),
        weights=torch.zeros(row_count, dtype=torch.float32, device=rates.device),
        rate_steps=torch.diff(
            torch.cat((rates.new_zeros((1, document_count)), rates), dim=0).to(
                torch.float32
            ),
            dim=0,
        ),
    )


def set_reference_(
    fold: RateDistortionFold,
    rows: torch.Tensor,
    reference: torch.Tensor,
    widths: torch.Tensor,
) -> None:
    """Bind one reference cover as the zero-reconstruction floor."""

    fold.envelope.index_copy_(0, rows, live_row_energy(reference, widths))


def accumulate_rate_(
    fold: RateDistortionFold,
    rate: int,
    rows: torch.Tensor,
    documents: torch.Tensor,
    reference: torch.Tensor,
    reconstruction: torch.Tensor,
    widths: torch.Tensor,
) -> None:
    """Fold one rate/row cover through the cumulative-minimum telescope."""

    row_distortion = basis_coefficient_row_squared_error(
        reference, reconstruction, widths
    ).to(torch.float32)
    prior_envelope = fold.envelope.index_select(0, rows)
    next_envelope = torch.minimum(prior_envelope, row_distortion)
    fold.envelope.index_copy_(0, rows, next_envelope)
    fold.weights.index_add_(
        0,
        rows,
        (prior_envelope - next_envelope)
        / fold.rate_steps[rate].index_select(0, documents),
    )


def rate_distortion_pdf(
    fold: RateDistortionFold,
    documents: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    """Return total nonnegative weights for the shared PDF selector."""

    mass = grouped_sum(fold.weights, documents, document_count)
    return torch.where(
        mass.index_select(0, documents) > 0,
        fold.weights,
        torch.ones_like(fold.weights),
    )


__all__ = [
    "BasisCoefficientMetricCover",
    "BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES",
    "NormalizedGroupHistogramCounts",
    "PrimaryTaskBasisDocumentMetrics",
    "PackedTaskMetricCoordinateRows",
    "RateDistortionFold",
    "TaskBasisCoefficientMetricAccumulator",
    "TaskBasisCoefficientMetricBaseline",
    "TaskBasisCoefficientMetricSummary",
    "TaskMetricRelation",
    "TaskMetricTable",
    "accumulate_rate_",
    "accumulate_task_basis_coefficient_metric_baseline_",
    "accumulate_task_basis_coefficient_metric_cover_",
    "accumulate_normalized_group_histogram_counts_",
    "allocate_task_basis_coefficient_metric_baseline",
    "allocate_task_basis_coefficient_metric_accumulator",
    "allocate_normalized_group_histogram_counts",
    "basis_coefficient_metric_cover",
    "basis_coefficient_row_squared_error",
    "finalize_task_basis_coefficient_metric_accumulator",
    "finalize_normalized_group_histogram_kl",
    "open_rate_distortion_fold",
    "packed_task_metric_coordinate_rows",
    "concatenate_packed_task_metric_coordinate_rows",
    "rate_distortion_pdf",
    "set_reference_",
    "task_basis_coordinate_metric_relation",
    "task_metric_coordinate_column",
    "task_metric_table",
]
