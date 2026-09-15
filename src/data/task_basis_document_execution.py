"""Bounded execution relations for packed literal task-basis documents.

Each document's logical sequence remains ``[header][coefficient body]``.
Physical spans own disjoint body rows across the ragged pack and recompute only
same-document present rows that can reach them through the configured
local-causal transformer stack.
"""

from __future__ import annotations

from typing import NamedTuple
from collections.abc import Mapping

import torch

from .coefficient_population_preconditioning import (
    coefficient_population_sigmas,
    restore_coefficient_values,
)
from .basis_rows import coefficient_row_document_scalar_counts, live_scalar_mask
from .grouped_reductions import grouped_sum
from .model_tensor_packets import TaskBasisNormalizedSpanExecution
from .task_metric_relation import basis_coefficient_row_squared_error


class TaskBasisNormalizedRowError(NamedTuple):
    """The exact normalized-coordinate backward operand."""

    differentiable_normalized_mean_squared_error: torch.Tensor


def task_basis_population_normalized_document_error(
    execution: TaskBasisNormalizedSpanExecution,
) -> TaskBasisNormalizedRowError:
    """Measure and normalize the constructed document in its own coordinates.

    Backbone decoding and standalone autoembedding both project their constructed
    document into the same minimal content packet. The denominator is reduced
    from that packet, never from an independently expanded target universe.
    Per-row scalar validity and document ownership remain explicit in that product.
    Task-coordinate and float64 reporting metrics are deliberately separate:
    constructing them before backward would retain redundant full-row storage
    on the differentiable path.
    """

    packet = execution.packet
    scalar_capacity = packet.values.shape[1]
    normalized_output = execution.normalized_output_values[
        :, :scalar_capacity
    ]
    squared_error = (
        execution.normalized_target_values[:, :scalar_capacity]
        - normalized_output
    ).square().masked_fill(~live_scalar_mask(normalized_output, packet.valid_counts), 0).sum(1)
    document_count = packet.document_offsets.shape[0] - 1
    scalar_counts = coefficient_row_document_scalar_counts(
        packet.valid_counts, packet.document_ids, document_count,
    )
    return TaskBasisNormalizedRowError(
        differentiable_normalized_mean_squared_error=grouped_sum(
            squared_error,
            packet.document_ids,
            document_count,
        ) / scalar_counts.clamp_min(1).to(squared_error.dtype),
    )


def task_basis_support_energy_span_objective(
    execution: TaskBasisNormalizedSpanExecution,
    patch_owners: torch.Tensor,
    patch_document_ids: torch.Tensor,
    configuration: Mapping[str, object],
) -> torch.Tensor:
    """Epsilon-relative patch error with the historical prediction-bounded STE.

    Constructed neural patches are indivisible decoder outputs. Only their compact
    target/error energy reductions survive each epsilon, never a dense epsilon
    by coefficient carrier. Population conditioning remains unchanged.
    """

    packet = execution.packet
    target = execution.normalized_target_values.detach()
    prediction = execution.normalized_output_values[:, :target.shape[1]]
    valid = torch.arange(target.shape[1], device=target.device)[None, :] < (
        packet.valid_counts[:, None]
    )
    patch_count = patch_document_ids.shape[0]
    delta = float(configuration["denominator_epsilon"])
    patch_scalar_counts = grouped_sum(packet.valid_counts, patch_owners, patch_count)
    raw_target = packet.values.detach().float()
    patch_rms = (
        grouped_sum((raw_target.square() * valid).sum(1), patch_owners, patch_count)
        / patch_scalar_counts.clamp_min(1).to(torch.float32) + delta
    ).sqrt()
    row_rms = patch_rms.index_select(0, patch_owners)[:, None]
    squared_error = (prediction - target).square()
    patch_objective = target.new_zeros(patch_count)
    relative_epsilons = configuration["relative_epsilons"]
    for relative_epsilon in relative_epsilons:
        epsilon = row_rms * float(relative_epsilon) + delta
        temperature = epsilon * float(configuration["gate_temperature"]) + delta
        live = torch.sigmoid((raw_target.abs() - epsilon) / temperature) * valid
        target_energy = grouped_sum(
            (live * target.square()).sum(1), patch_owners, patch_count,
        ).detach() + delta
        error_energy = grouped_sum(
            (live * squared_error).sum(1), patch_owners, patch_count,
        )
        relative = error_energy / target_energy
        surrogate = (2.0 ** 0.5) * error_energy / (
            target_energy + error_energy.detach()
        ).sqrt()
        patch_objective = patch_objective + (
            relative.detach() + (surrogate - surrogate.detach())
        )
    document_objective = grouped_sum(
        patch_objective / len(relative_epsilons),
        patch_document_ids, packet.document_offsets.shape[0] - 1,
    )
    document_patch_counts = torch.bincount(
        patch_document_ids, minlength=packet.document_offsets.shape[0] - 1,
    )
    return document_objective / document_patch_counts.clamp_min(1).to(torch.float32)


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
    "task_basis_population_normalized_document_error",
    "task_basis_support_energy_span_objective",
]
