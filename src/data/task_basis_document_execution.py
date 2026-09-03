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
    live_scalar_mask,
)
from .coefficient_population_preconditioning import (
    coefficient_population_sigmas,
    restore_coefficient_values,
)
from .grouped_reductions import grouped_sum
from .model_tensor_packets import TaskBasisNormalizedSpanExecution
from .task_metric_relation import basis_coefficient_row_squared_error


class TaskBasisNormalizedRowError(NamedTuple):
    """The exact normalized-coordinate backward operand."""

    differentiable_normalized_squared_error: torch.Tensor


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
    execution: TaskBasisNormalizedSpanExecution,
) -> TaskBasisNormalizedRowError:
    """Measure one aligned bounded span in normalized coordinates.

    Backbone decoding and standalone autoembedding both project their live
    target span into the same minimal content packet. Per-row scalar validity
    and document ownership remain explicit in that product.
    Task-coordinate and float64 reporting metrics are deliberately separate:
    constructing them before backward would retain redundant full-row storage
    on the differentiable path.
    """

    packet = execution.packet
    scalar_capacity = packet.values.shape[1]
    live = live_scalar_mask(packet.values, packet.valid_counts)
    normalized_output = execution.normalized_output_values[
        :, :scalar_capacity
    ]
    squared_error = torch.where(
        live,
        (
            execution.normalized_target_values[:, :scalar_capacity]
            - normalized_output
        ).square(),
        0.0,
    ).sum(1)
    document_count = packet.document_offsets.shape[0] - 1
    return TaskBasisNormalizedRowError(
        differentiable_normalized_squared_error=grouped_sum(
            squared_error,
            packet.document_ids,
            document_count,
        ),
    )


def task_basis_task_coordinate_span_values(
    execution: TaskBasisNormalizedSpanExecution,
) -> torch.Tensor:
    """Apply the exact matching ``c_out`` to one normalized execution."""

    packet = execution.packet
    population_sigmas = coefficient_population_sigmas(
        packet.population_sigma,
        packet.population_sigma_positions,
        packet.values,
    )
    return restore_coefficient_values(
        execution.normalized_output_values[:, : packet.values.shape[1]],
        population_sigmas,
    )


def task_basis_task_coordinate_span_squared_error(
    execution: TaskBasisNormalizedSpanExecution,
) -> torch.Tensor:
    """Measure detached task-coordinate document error for telemetry.

    Callers schedule this reporting pass only after the differentiable span has
    completed backward. The shared row-error definition retains its bounded
    float64 accumulation without placing those tensors on the live graph.
    """

    packet = execution.packet
    row_squared_error = basis_coefficient_row_squared_error(
        packet.values,
        task_basis_task_coordinate_span_values(execution),
        packet.valid_counts,
    )
    return grouped_sum(
        row_squared_error,
        packet.document_ids,
        packet.document_offsets.shape[0] - 1,
    )
__all__ = [
    "TaskBasisNormalizedRowError",
    "task_basis_task_coordinate_span_values",
    "task_basis_task_coordinate_span_squared_error",
    "task_basis_population_normalized_span_error",
    "task_basis_document_continuation_schedule",
]
