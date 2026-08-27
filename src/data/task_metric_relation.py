"""Tensor tables shared by task losses and terminal evaluation."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_rows import PackedBasisRows


BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES = (
    "complete_coefficient_rows",
    "retained_coefficient_rows",
    "reconstruction_coefficient_rows",
    "matched_coefficient_rows",
    "missed_coefficient_rows",
    "invented_coefficient_rows",
    "support_recall",
    "support_precision",
    "policy_rejection_coefficient_mse",
    "selected_autoencoding_coefficient_mse",
    "autoencoding_coefficient_mse",
    "total_coefficient_mse",
    "policy_autoencoding_error_cross_term",
)


class BasisCoefficientUnion(NamedTuple):
    document_ids: torch.Tensor
    root_span_positions: torch.Tensor
    addresses: torch.Tensor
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
    """Align decoder values on source-authored complete-row identity.

    The model never emits a new task address: its output layout is a declared
    subset of the source coefficient relation.  ``complete_row_positions`` is
    the stable join key carried for exactly this operation.  Reconstructing
    identity by sorting the full ``(document, root, address...)`` product is
    both a second serialization authority and an avoidable whole-document
    allocation.
    """

    target_identities = target.complete_row_positions
    reconstruction_identities = reconstruction.complete_row_positions
    insertions = torch.searchsorted(
        target_identities,
        reconstruction_identities,
    )
    searchable = torch.cat(
        (target_identities, target_identities.new_full((1,), -1))
    )
    matched = searchable.index_select(
        0,
        insertions.clamp_max(target_identities.shape[0]),
    ).eq(reconstruction_identities)
    reconstruction_source_positions = torch.nonzero(matched).flatten()
    reconstruction_target_positions = insertions.index_select(
        0,
        reconstruction_source_positions,
    )
    target_values = target.values[:, :scalar_capacity]
    reconstruction_values = reconstruction.values.new_zeros(
        target.values.shape[0],
        scalar_capacity,
    )
    reconstruction_values.index_copy_(
        0,
        reconstruction_target_positions,
        reconstruction.values.index_select(
            0,
            reconstruction_source_positions,
        )[:, :scalar_capacity],
    )
    target_present = torch.ones(
        target.values.shape[0],
        dtype=torch.bool,
        device=target.values.device,
    )
    reconstruction_present = torch.zeros_like(target_present)
    reconstruction_present.index_fill_(
        0,
        reconstruction_target_positions,
        True,
    )
    target_counts = target.valid_counts
    reconstruction_counts = target.valid_counts.new_zeros(
        target.values.shape[0]
    )
    reconstruction_counts.index_copy_(
        0,
        reconstruction_target_positions,
        reconstruction.valid_counts.index_select(
            0,
            reconstruction_source_positions,
        ),
    )
    scalar_counts = torch.maximum(target_counts, reconstruction_counts)
    live = (
        torch.arange(scalar_capacity, device=target_values.device)[None, :]
        < scalar_counts[:, None]
    )
    return BasisCoefficientUnion(
        document_ids=target.document_ids,
        root_span_positions=target.root_span_positions,
        addresses=target.addresses,
        target_values=target_values,
        reconstruction_values=reconstruction_values,
        scalar_counts=scalar_counts,
        target_present=target_present,
        reconstruction_present=reconstruction_present,
        squared_error=(
            (target_values - reconstruction_values).square() * live
        ).sum(1),
    )


def basis_scalar_histogram_kl(
    union: BasisCoefficientUnion,
    normalization_scales: torch.Tensor,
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
    scale = normalization_scales.index_select(0, documents)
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
    union: BasisCoefficientUnion,
    *,
    document_count: int,
    complete_coefficient_rows: torch.Tensor,
    complete_scalar_counts: torch.Tensor,
    policy_rejection_squared_error: torch.Tensor,
    total_squared_error: torch.Tensor,
) -> tuple[tuple[str, ...], torch.Tensor, torch.Tensor]:
    """Apply the one exact support/value decomposition to any task basis."""

    target_present = union.target_present.to(torch.float32)
    reconstruction_present = union.reconstruction_present.to(torch.float32)
    matched_present = (
        union.target_present & union.reconstruction_present
    ).to(torch.float32)
    target_rows = sum_by(target_present, union.document_ids, document_count)
    reconstruction_rows = sum_by(
        reconstruction_present,
        union.document_ids,
        document_count,
    )
    matched_rows = sum_by(matched_present, union.document_ids, document_count)
    selected_squared_error = sum_by(
        union.squared_error,
        union.document_ids,
        document_count,
    )
    selected_scalar_counts = sum_by(
        union.scalar_counts.to(torch.float32),
        union.document_ids,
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
        - selected_squared_error
    )
    names = BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES
    columns = torch.stack(
        (
            complete_coefficient_rows.to(torch.float32),
            target_rows,
            reconstruction_rows,
            matched_rows,
            sum_by(
                (
                    union.target_present
                    & ~union.reconstruction_present
                ).to(torch.float32),
                union.document_ids,
                document_count,
            ),
            sum_by(
                (
                    ~union.target_present
                    & union.reconstruction_present
                ).to(torch.float32),
                union.document_ids,
                document_count,
            ),
            support_recall,
            support_precision,
            policy_rejection_squared_error / complete_scalar_counts,
            selected_squared_error / selected_scalar_counts.clamp_min(1.0),
            selected_squared_error / complete_scalar_counts,
            total_squared_error / complete_scalar_counts,
            cross_term / complete_scalar_counts,
        ),
        dim=1,
    )
    return names, columns, selected_squared_error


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


__all__ = [
    "BasisCoefficientUnion",
    "BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES",
    "TaskMetricRelation",
    "TaskMetricTable",
    "basis_coefficient_union",
    "basis_coefficient_document_metrics",
    "basis_coordinate_error_covariance",
    "basis_scalar_histogram_kl",
    "normalized_group_histogram_kl",
    "sum_by",
]
