"""Coefficient-native evidence for the production embedding affine pair."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_rows import PackedBasisRows
from .production_autoembedding_schema import (
    PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
    PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM,
    PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM,
    PRODUCTION_AUTOEMBEDDING_DENSITY_NAME,
    PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
    PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES,
    PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
)
from .task_metric_relation import TaskMetricRelation, TaskMetricTable


class ProductionAutoembeddingEvidence(NamedTuple):
    """One shared relation plus its bounded normalized transport density."""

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


def aligned_coefficient_autoembedding_evidence(
    source_identities: torch.Tensor,
    target: PackedBasisRows,
    output_values: torch.Tensor,
    normalization_scales: torch.Tensor,
) -> ProductionAutoembeddingEvidence:
    """Measure value transport on one source-owned coefficient layout.

    Output contributes values only. Row identity, order, document ownership,
    live-lane width, and refinement stage remain exclusively those of
    ``target``; this reduction cannot accept, join, or infer a second geometry.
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
    row_families = target.refinement_stages.ne(0).to(torch.int64)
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

    row_scales = normalization_scales.index_select(
        0,
        target.document_ids,
    )
    normalized_target = (
        target.values.to(torch.float64) / row_scales[:, None].to(torch.float64)
    )[live]
    normalized_output = (
        output_values.to(torch.float64)
        / row_scales[:, None].to(torch.float64)
    )[live]
    target_finite = torch.isfinite(normalized_target)
    output_finite = torch.isfinite(normalized_output)
    finite = target_finite & output_finite
    finite_groups = scalar_groups[finite]
    finite_target = normalized_target[finite]
    finite_output = normalized_output[finite]
    finite_counts = torch.bincount(
        finite_groups,
        minlength=projection_group_count,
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

    projection_denominator = selected_scalar_counts.to(torch.float64)
    projection_defined = (
        selected_scalar_counts.gt(0)
        & finite_counts.eq(selected_scalar_counts)
    )
    projection_normalized_mse = torch.where(
        projection_defined,
        normalized_square_error / projection_denominator.clamp_min(1.0),
        _undefined_like(normalized_square_error),
    )
    source_member_ordinals = torch.arange(
        document_count,
        dtype=source_identities.dtype,
        device=source_identities.device,
    )
    projection_coordinates = torch.stack(
        (
            source_member_ordinals.repeat_interleave(
                projection_family_count
            ),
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
            projection_normalized_mse,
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
    raw_target = target.values.to(torch.float64)[live]
    raw_output = output_values.to(torch.float64)[live]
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
    raw_square_error = _group_sum(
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
                raw_square_error / document_denominator.clamp_min(1.0),
                document_undefined,
            ),
            torch.where(
                pair_defined,
                grouped_normalized_square_error
                / document_denominator.clamp_min(1.0),
                document_undefined,
            ),
        ),
        dim=1,
    )
    relation = TaskMetricRelation(
        basis_name="production_coefficient_autoembedding_v1",
        retained_population_tables=("document", "projection_family"),
        tables=(
            TaskMetricTable(
                name="document",
                axis_names=("source_member_ordinal", "source_identity"),
                axis_coordinates=torch.stack(
                    (source_member_ordinals, source_identities),
                    dim=1,
                ),
                metric_names=PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
                metric_columns=document_columns,
            ),
            TaskMetricTable(
                name="projection_family",
                axis_names=(
                    "source_member_ordinal",
                    "source_identity",
                    "projection_family",
                ),
                axis_coordinates=projection_coordinates,
                metric_names=PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
                metric_columns=projection_columns,
            ),
        ),
    )
    return ProductionAutoembeddingEvidence(
        relation=relation,
        density_name=PRODUCTION_AUTOEMBEDDING_DENSITY_NAME,
        density_counts=density_counts,
        density_bin_count=density_bin_count,
        density_minimum=density_minimum,
        density_maximum=density_maximum,
    )


__all__ = [
    "PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_NAME",
    "PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES",
    "PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS",
    "ProductionAutoembeddingEvidence",
    "aligned_coefficient_autoembedding_evidence",
]
