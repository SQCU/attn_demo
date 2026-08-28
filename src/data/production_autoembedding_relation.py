"""Coefficient-native evidence for the production embedding affine pair."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_rows import PackedBasisLayout, PackedBasisRows
from .coefficient_population_preconditioning import (
    coefficient_population_sigmas,
    precondition_coefficient_values,
    restore_coefficient_values,
)
from .production_autoembedding_schema import (
    PRODUCTION_AUTOEMBEDDING_BASIS_NAME,
    PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
    PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM,
    PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM,
    PRODUCTION_AUTOEMBEDDING_DENSITY_NAME,
    PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
    PRODUCTION_AUTOEMBEDDING_POPULATION_METRICS,
    PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES,
    PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
)
from .task_metric_relation import TaskMetricRelation, TaskMetricTable


class ProductionAutoembeddingEvidence(NamedTuple):
    """One shared output, relation, and bounded normalized transport density."""

    rows: PackedBasisRows
    relation: TaskMetricRelation
    density_name: str
    density_counts: torch.Tensor
    density_bin_count: int
    density_minimum: float
    density_maximum: float


def _group_sum(
    values: torch.Tensor,
    groups: torch.Tensor,
    group_count: int,
) -> torch.Tensor:
    return values.new_zeros(group_count).index_add(0, groups, values)


def _undefined_like(values: torch.Tensor) -> torch.Tensor:
    return values.new_full(values.shape, torch.nan, dtype=torch.float64)


def _root_mean_square(
    squared_sum: torch.Tensor,
    count: torch.Tensor,
    defined: torch.Tensor,
) -> torch.Tensor:
    return torch.where(
        defined,
        torch.sqrt(squared_sum / count.to(torch.float64).clamp_min(1.0)),
        _undefined_like(squared_sum),
    )


def _error_to_target_energy(
    squared_error: torch.Tensor,
    target_squared_sum: torch.Tensor,
    defined: torch.Tensor,
) -> torch.Tensor:
    return torch.where(
        defined & target_squared_sum.gt(0),
        squared_error
        / target_squared_sum.clamp_min(torch.finfo(torch.float64).tiny),
        _undefined_like(squared_error),
    )


def aligned_coefficient_autoembedding_evidence(
    source_identities: torch.Tensor,
    target: PackedBasisRows,
    layout: PackedBasisLayout,
    normalized_output_values: torch.Tensor,
) -> ProductionAutoembeddingEvidence:
    """Measure the production affine pair on one coefficient layout.

    ``normalized_output_values`` is the decoder-unprojection result before
    ``c_out``.  This reduction applies the exact population ``c_out`` for raw
    task-space metrics. Row identity remains source-authored; projection family
    is the shared packet boundary's graph-stage scatter; statistical class,
    resolution band, and population sigma remain the source-bound population
    relation. Nothing here re-infers any operand from coefficient values,
    source name, or tensor width.
    """

    document_count = source_identities.shape[0]
    projection_family_count = len(
        PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES
    )
    projection_group_count = document_count * projection_family_count
    density_bin_count = PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT
    density_minimum = PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM
    density_maximum = PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM
    scalar_capacity = target.values.shape[1]
    row_families = layout.projection_family_ids
    row_groups = (
        target.document_ids * projection_family_count + row_families
    )
    row_counts = torch.bincount(
        row_groups,
        minlength=projection_group_count,
    )

    lane_positions = torch.arange(
        scalar_capacity,
        device=target.values.device,
    )
    live = lane_positions[None, :] < target.valid_counts[:, None]
    scalar_groups = row_groups[:, None].expand_as(live)[live]
    scalar_documents = target.document_ids[:, None].expand_as(live)[live]
    selected_scalar_counts = torch.bincount(
        scalar_groups,
        minlength=projection_group_count,
    )

    row_sigmas = coefficient_population_sigmas(
        layout.population_sigma,
        layout.population_sigma_positions,
        target.values,
    )
    normalized_target_values = precondition_coefficient_values(
        target.values,
        row_sigmas,
    ).to(torch.float64)
    restored_output_values = restore_coefficient_values(
        normalized_output_values,
        row_sigmas,
    )
    normalized_output_values_f64 = normalized_output_values.to(torch.float64)
    raw_output_values = restored_output_values.to(torch.float64)
    normalized_target = normalized_target_values[live]
    normalized_output = normalized_output_values_f64[live]
    target_finite = torch.isfinite(normalized_target)
    output_finite = torch.isfinite(normalized_output)
    finite = target_finite & output_finite
    finite_groups = scalar_groups[finite]
    finite_target = normalized_target[finite]
    finite_output = normalized_output[finite]
    target_finite_groups = scalar_groups[target_finite]
    output_finite_groups = scalar_groups[output_finite]
    target_finite_counts = torch.bincount(
        target_finite_groups,
        minlength=projection_group_count,
    )
    output_finite_counts = torch.bincount(
        output_finite_groups,
        minlength=projection_group_count,
    )
    finite_counts = torch.bincount(
        finite_groups,
        minlength=projection_group_count,
    )
    normalized_target_squared_sum = _group_sum(
        normalized_target[target_finite].square(),
        target_finite_groups,
        projection_group_count,
    )
    normalized_output_squared_sum = _group_sum(
        normalized_output[output_finite].square(),
        output_finite_groups,
        projection_group_count,
    )
    normalized_square_error = _group_sum(
        (finite_target - finite_output).square(),
        finite_groups,
        projection_group_count,
    )

    in_bound = (
        finite
        & normalized_target.ge(density_minimum)
        & normalized_target.lt(density_maximum)
        & normalized_output.ge(density_minimum)
        & normalized_output.lt(density_maximum)
    )
    in_bound_groups = scalar_groups[in_bound]
    target_bins = torch.floor(
        (normalized_target[in_bound] - density_minimum)
        * density_bin_count
        / (density_maximum - density_minimum)
    ).to(torch.int64)
    output_bins = torch.floor(
        (normalized_output[in_bound] - density_minimum)
        * density_bin_count
        / (density_maximum - density_minimum)
    ).to(torch.int64)
    density_counts = torch.bincount(
        (
            in_bound_groups * density_bin_count * density_bin_count
            + target_bins * density_bin_count
            + output_bins
        ),
        minlength=(
            projection_group_count * density_bin_count * density_bin_count
        ),
    ).view(
        document_count,
        projection_family_count,
        density_bin_count,
        density_bin_count,
    )
    in_bound_counts = torch.bincount(
        in_bound_groups,
        minlength=projection_group_count,
    )
    out_of_bound_counts = finite_counts - in_bound_counts
    nonfinite_counts = selected_scalar_counts - finite_counts

    raw_target = target.values.to(torch.float64)[live]
    raw_output = raw_output_values[live]
    raw_square_error = _group_sum(
        (raw_target[finite] - raw_output[finite]).square(),
        finite_groups,
        projection_group_count,
    )

    projection_denominator = selected_scalar_counts.to(torch.float64)
    projection_target_defined = (
        selected_scalar_counts.gt(0)
        & target_finite_counts.eq(selected_scalar_counts)
    )
    projection_output_defined = (
        selected_scalar_counts.gt(0)
        & output_finite_counts.eq(selected_scalar_counts)
    )
    projection_defined = (
        selected_scalar_counts.gt(0)
        & finite_counts.eq(selected_scalar_counts)
    )
    projection_normalized_mse = torch.where(
        projection_defined,
        normalized_square_error / projection_denominator.clamp_min(1.0),
        _undefined_like(normalized_square_error),
    )
    projection_raw_mse = torch.where(
        projection_defined,
        raw_square_error / projection_denominator.clamp_min(1.0),
        _undefined_like(raw_square_error),
    )
    projection_coordinates = torch.stack(
        (
            source_identities.repeat_interleave(projection_family_count),
            torch.arange(
                projection_family_count,
                dtype=source_identities.dtype,
                device=source_identities.device,
            ).repeat(document_count),
        ),
        dim=1,
    )
    projection_columns = torch.stack(
        (
            row_counts.to(torch.float64),
            selected_scalar_counts.to(torch.float64),
            out_of_bound_counts.to(torch.float64),
            nonfinite_counts.to(torch.float64),
            projection_raw_mse,
            torch.where(
                projection_target_defined,
                normalized_target_squared_sum,
                _undefined_like(normalized_target_squared_sum),
            ),
            torch.where(
                projection_output_defined,
                normalized_output_squared_sum,
                _undefined_like(normalized_output_squared_sum),
            ),
            torch.where(
                projection_defined,
                normalized_square_error,
                _undefined_like(normalized_square_error),
            ),
            _root_mean_square(
                normalized_target_squared_sum,
                selected_scalar_counts,
                projection_target_defined,
            ),
            _root_mean_square(
                normalized_output_squared_sum,
                selected_scalar_counts,
                projection_output_defined,
            ),
            projection_normalized_mse,
            _error_to_target_energy(
                normalized_square_error,
                normalized_target_squared_sum,
                projection_defined,
            ),
        ),
        dim=1,
    )

    row_population_coordinates = torch.stack(
        (
            source_identities.index_select(0, target.document_ids),
            layout.population_sigma.statistical_class_ids.index_select(
                0,
                layout.population_sigma_positions,
            ),
            layout.population_sigma.resolution_band_ids.index_select(
                0,
                layout.population_sigma_positions,
            ),
        ),
        dim=1,
    )
    population_coordinates, row_population_groups = torch.unique(
        row_population_coordinates,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    population_group_count = population_coordinates.shape[0]
    population_row_counts = torch.bincount(
        row_population_groups,
        minlength=population_group_count,
    )
    population_scalar_groups = row_population_groups[:, None].expand_as(live)[
        live
    ]
    population_scalar_counts = torch.bincount(
        population_scalar_groups,
        minlength=population_group_count,
    )
    population_finite_groups = population_scalar_groups[finite]
    population_target_finite_groups = population_scalar_groups[target_finite]
    population_output_finite_groups = population_scalar_groups[output_finite]
    population_target_finite_counts = torch.bincount(
        population_target_finite_groups,
        minlength=population_group_count,
    )
    population_output_finite_counts = torch.bincount(
        population_output_finite_groups,
        minlength=population_group_count,
    )
    population_finite_counts = torch.bincount(
        population_finite_groups,
        minlength=population_group_count,
    )
    population_in_bound_groups = population_scalar_groups[in_bound]
    population_in_bound_counts = torch.bincount(
        population_in_bound_groups,
        minlength=population_group_count,
    )
    population_normalized_square_error = _group_sum(
        (normalized_target[finite] - normalized_output[finite]).square(),
        population_finite_groups,
        population_group_count,
    )
    population_normalized_target_squared_sum = _group_sum(
        normalized_target[target_finite].square(),
        population_target_finite_groups,
        population_group_count,
    )
    population_normalized_output_squared_sum = _group_sum(
        normalized_output[output_finite].square(),
        population_output_finite_groups,
        population_group_count,
    )
    population_raw_square_error = _group_sum(
        (raw_target[finite] - raw_output[finite]).square(),
        population_finite_groups,
        population_group_count,
    )
    population_denominator = population_scalar_counts.to(torch.float64)
    population_target_defined = (
        population_scalar_counts.gt(0)
        & population_target_finite_counts.eq(population_scalar_counts)
    )
    population_output_defined = (
        population_scalar_counts.gt(0)
        & population_output_finite_counts.eq(population_scalar_counts)
    )
    population_defined = (
        population_scalar_counts.gt(0)
        & population_finite_counts.eq(population_scalar_counts)
    )
    population_sigma = _group_sum(
        row_sigmas.to(torch.float64),
        row_population_groups,
        population_group_count,
    ) / population_row_counts.clamp_min(1).to(torch.float64)
    population_columns = torch.stack(
        (
            population_row_counts.to(torch.float64),
            population_scalar_counts.to(torch.float64),
            population_sigma,
            (
                population_finite_counts - population_in_bound_counts
            ).to(torch.float64),
            (
                population_scalar_counts - population_finite_counts
            ).to(torch.float64),
            torch.where(
                population_defined,
                population_raw_square_error
                / population_denominator.clamp_min(1.0),
                _undefined_like(population_raw_square_error),
            ),
            torch.where(
                population_target_defined,
                population_normalized_target_squared_sum,
                _undefined_like(population_normalized_target_squared_sum),
            ),
            torch.where(
                population_output_defined,
                population_normalized_output_squared_sum,
                _undefined_like(population_normalized_output_squared_sum),
            ),
            torch.where(
                population_defined,
                population_normalized_square_error,
                _undefined_like(population_normalized_square_error),
            ),
            _root_mean_square(
                population_normalized_target_squared_sum,
                population_scalar_counts,
                population_target_defined,
            ),
            _root_mean_square(
                population_normalized_output_squared_sum,
                population_scalar_counts,
                population_output_defined,
            ),
            torch.where(
                population_defined,
                population_normalized_square_error
                / population_denominator.clamp_min(1.0),
                _undefined_like(population_normalized_square_error),
            ),
            _error_to_target_energy(
                population_normalized_square_error,
                population_normalized_target_squared_sum,
                population_defined,
            ),
        ),
        dim=1,
    )

    document_rows = torch.bincount(
        target.document_ids,
        minlength=document_count,
    )
    document_scalars = torch.bincount(
        scalar_documents,
        minlength=document_count,
    )
    document_target_finite = torch.bincount(
        scalar_documents[target_finite],
        minlength=document_count,
    )
    document_output_finite = torch.bincount(
        scalar_documents[output_finite],
        minlength=document_count,
    )
    document_pair_finite = torch.bincount(
        scalar_documents[finite],
        minlength=document_count,
    )
    finite_documents = scalar_documents[finite]
    raw_target_square_sum = _group_sum(
        raw_target[target_finite].square(),
        scalar_documents[target_finite],
        document_count,
    )
    raw_output_square_sum = _group_sum(
        raw_output[output_finite].square(),
        scalar_documents[output_finite],
        document_count,
    )
    normalized_target_square_sum = _group_sum(
        normalized_target[target_finite].square(),
        scalar_documents[target_finite],
        document_count,
    )
    normalized_output_square_sum = _group_sum(
        normalized_output[output_finite].square(),
        scalar_documents[output_finite],
        document_count,
    )
    document_raw_square_error = _group_sum(
        (raw_target[finite] - raw_output[finite]).square(),
        finite_documents,
        document_count,
    )
    grouped_normalized_square_error = normalized_square_error.view(
        document_count,
        projection_family_count,
    ).sum(1)
    document_denominator = document_scalars.to(torch.float64)
    document_nonempty = document_scalars.gt(0)
    target_defined = document_nonempty & document_target_finite.eq(
        document_scalars
    )
    output_defined = document_nonempty & document_output_finite.eq(
        document_scalars
    )
    pair_defined = document_nonempty & document_pair_finite.eq(document_scalars)
    document_undefined = _undefined_like(document_denominator)
    document_columns = torch.stack(
        (
            document_rows.to(torch.float64),
            document_denominator,
            torch.where(
                target_defined,
                torch.sqrt(
                    raw_target_square_sum
                    / document_denominator.clamp_min(1.0)
                ),
                document_undefined,
            ),
            torch.where(
                output_defined,
                torch.sqrt(
                    raw_output_square_sum
                    / document_denominator.clamp_min(1.0)
                ),
                document_undefined,
            ),
            torch.where(
                pair_defined,
                document_raw_square_error
                / document_denominator.clamp_min(1.0),
                document_undefined,
            ),
            torch.where(
                target_defined,
                normalized_target_square_sum,
                document_undefined,
            ),
            torch.where(
                output_defined,
                normalized_output_square_sum,
                document_undefined,
            ),
            torch.where(
                pair_defined,
                grouped_normalized_square_error,
                document_undefined,
            ),
            _root_mean_square(
                normalized_target_square_sum,
                document_scalars,
                target_defined,
            ),
            _root_mean_square(
                normalized_output_square_sum,
                document_scalars,
                output_defined,
            ),
            torch.where(
                pair_defined,
                grouped_normalized_square_error
                / document_denominator.clamp_min(1.0),
                document_undefined,
            ),
            _error_to_target_energy(
                grouped_normalized_square_error,
                normalized_target_square_sum,
                pair_defined,
            ),
        ),
        dim=1,
    )
    relation = TaskMetricRelation(
        basis_name=PRODUCTION_AUTOEMBEDDING_BASIS_NAME,
        retained_population_tables=(
            "document",
            "projection_family",
            "population_coordinate",
        ),
        tables=(
            TaskMetricTable(
                name="document",
                axis_names=("source_identity",),
                axis_coordinates=source_identities[:, None],
                metric_names=PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
                metric_columns=document_columns,
            ),
            TaskMetricTable(
                name="projection_family",
                axis_names=(
                    "source_identity",
                    "projection_family",
                ),
                axis_coordinates=projection_coordinates,
                metric_names=PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
                metric_columns=projection_columns,
            ),
            TaskMetricTable(
                name="population_coordinate",
                axis_names=(
                    "source_identity",
                    "statistical_class_id",
                    "resolution_band_id",
                ),
                axis_coordinates=population_coordinates,
                metric_names=PRODUCTION_AUTOEMBEDDING_POPULATION_METRICS,
                metric_columns=population_columns,
            ),
        ),
    )
    return ProductionAutoembeddingEvidence(
        rows=target._replace(values=restored_output_values),
        relation=relation,
        density_name=PRODUCTION_AUTOEMBEDDING_DENSITY_NAME,
        density_counts=density_counts,
        density_bin_count=density_bin_count,
        density_minimum=density_minimum,
        density_maximum=density_maximum,
    )


__all__ = [
    "PRODUCTION_AUTOEMBEDDING_BASIS_NAME",
    "PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_NAME",
    "PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES",
    "PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS",
    "PRODUCTION_AUTOEMBEDDING_POPULATION_METRICS",
    "ProductionAutoembeddingEvidence",
    "aligned_coefficient_autoembedding_evidence",
]
