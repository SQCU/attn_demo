"""Bounded execution relations for packed literal task-basis documents.

Each document's logical sequence remains ``[header][coefficient body]``.
Physical spans own disjoint body rows across the ragged pack and recompute only
same-document present rows that can reach them through the configured
local-causal transformer stack.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .local_causal_cones import (
    local_causal_cone_starts,
    maximal_capacity_partition,
)
from .basis_rows import (
    PackedBasisLayout,
    basis_row_layout_document_scalar_counts,
    live_scalar_mask,
)
from .coefficient_population_preconditioning import (
    coefficient_population_sigmas,
    precondition_coefficient_values,
    restore_coefficient_values,
)
from .grouped_reductions import grouped_sum
from .task_metric_relation import basis_coefficient_metric_cover


class TaskBasisNormalizedRowError(NamedTuple):
    """The exact normalized-coordinate backward operand."""

    differentiable_normalized_squared_error: torch.Tensor
    target_scalar_counts: torch.Tensor


def task_basis_document_continuation_schedule(
    available_document_ids: torch.Tensor,
    available_logical_positions: torch.Tensor,
    body_physical_positions: torch.Tensor,
    *,
    physical_row_capacity: int,
    layer_count: int,
    local_window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition packed ragged bodies while charging exact causal overlap.

    One cone computation and one prefix-union cut per span — the greedy
    maximal partition of ``local_causal_cones``; no repeated reachability
    searches exist.
    """

    cone_starts = local_causal_cone_starts(
        available_document_ids,
        available_logical_positions,
        layer_count=layer_count,
        local_window=local_window,
    )
    owned_body_starts, owned_body_stops = maximal_capacity_partition(
        cone_starts,
        body_physical_positions,
        physical_row_capacity=physical_row_capacity,
    )
    return owned_body_starts, owned_body_stops


def task_basis_population_normalized_span_error(
    target_values: torch.Tensor,
    normalized_reconstruction_values: torch.Tensor,
    span_layout: PackedBasisLayout,
    target_layout: PackedBasisLayout,
) -> TaskBasisNormalizedRowError:
    """Measure one aligned bounded span in normalized coordinates.

    Backbone decoding supplies a complete target layout; standalone
    autoembedding supplies its selected target layout. Both present only live
    physical rows; per-row scalar validity remains explicit in the layout.
    Task-coordinate and float64 reporting metrics are deliberately separate:
    constructing them before backward would retain redundant full-row storage
    on the differentiable path.
    """

    population_sigmas = coefficient_population_sigmas(
        span_layout.population_sigma,
        span_layout.population_sigma_positions,
        target_values,
    )
    normalized_target = precondition_coefficient_values(
        target_values,
        population_sigmas,
    )
    scalar_capacity = target_values.shape[1]
    valid_counts = span_layout.rows.valid_counts
    live = live_scalar_mask(target_values, valid_counts)
    normalized_output = normalized_reconstruction_values[:, :scalar_capacity]
    squared_error = torch.where(
        live,
        (normalized_target - normalized_output).square(),
        0.0,
    ).sum(1)
    matched_documents = span_layout.rows.document_ids
    document_count = target_layout.rows.document_offsets.shape[0] - 1
    return TaskBasisNormalizedRowError(
        differentiable_normalized_squared_error=grouped_sum(
            squared_error,
            matched_documents,
            document_count,
        ),
        target_scalar_counts=basis_row_layout_document_scalar_counts(
            target_layout.rows
        ),
    )


def task_basis_task_coordinate_span_squared_error(
    target_values: torch.Tensor,
    normalized_reconstruction_values: torch.Tensor,
    span_layout: PackedBasisLayout,
    target_layout: PackedBasisLayout,
) -> torch.Tensor:
    """Measure detached task-coordinate document error for telemetry.

    Callers schedule this reporting pass only after the differentiable span has
    completed backward. The shared metric-cover definition retains its bounded
    float64 accumulation without placing those tensors on the live graph.
    """

    population_sigmas = coefficient_population_sigmas(
        span_layout.population_sigma,
        span_layout.population_sigma_positions,
        target_values,
    )
    task_output = restore_coefficient_values(
        normalized_reconstruction_values[:, : target_values.shape[1]],
        population_sigmas,
    )
    task_cover = basis_coefficient_metric_cover(
        target_values,
        task_output,
        span_layout,
        population_sigmas,
    )
    return grouped_sum(
        task_cover.squared_error,
        span_layout.rows.document_ids,
        target_layout.rows.document_offsets.shape[0] - 1,
    )
__all__ = [
    "TaskBasisNormalizedRowError",
    "task_basis_task_coordinate_span_squared_error",
    "task_basis_population_normalized_span_error",
    "task_basis_document_continuation_schedule",
]
