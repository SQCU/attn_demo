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


class PackedTaskBasisDocumentContinuationSchedule(NamedTuple):
    """Disjoint packed-body ownership inside ragged document sequences."""

    owned_body_starts: torch.Tensor
    owned_body_stops: torch.Tensor


class TaskBasisDocumentContinuationSpan(NamedTuple):
    """One packed ownership tranche beside its source sequence relation."""

    available_document_ids: torch.Tensor
    available_document_offsets: torch.Tensor
    available_logical_positions: torch.Tensor
    owned_physical_positions: torch.Tensor


class TaskBasisNormalizedRowError(NamedTuple):
    """Population-coordinate moments plus the model-dtype backward operand."""

    normalized_target_squared_sum: torch.Tensor
    normalized_reconstruction_squared_sum: torch.Tensor
    normalized_squared_error: torch.Tensor
    task_squared_error: torch.Tensor
    differentiable_normalized_squared_error: torch.Tensor
    matched_row_counts: torch.Tensor
    matched_scalar_counts: torch.Tensor
    target_row_counts: torch.Tensor
    target_scalar_counts: torch.Tensor
    reconstruction_row_counts: torch.Tensor
    reconstruction_scalar_counts: torch.Tensor


def task_basis_document_continuation_schedule(
    available_document_ids: torch.Tensor,
    available_logical_positions: torch.Tensor,
    body_physical_positions: torch.Tensor,
    *,
    physical_row_capacity: int,
    layer_count: int,
    local_window: int,
) -> PackedTaskBasisDocumentContinuationSchedule:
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
    return PackedTaskBasisDocumentContinuationSchedule(
        owned_body_starts=owned_body_starts,
        owned_body_stops=owned_body_stops,
    )


def task_basis_document_continuation_span(
    available_document_ids: torch.Tensor,
    available_document_offsets: torch.Tensor,
    available_logical_positions: torch.Tensor,
    body_physical_positions: torch.Tensor,
    schedule: PackedTaskBasisDocumentContinuationSchedule,
    span_ordinal: int,
) -> TaskBasisDocumentContinuationSpan:
    """Materialize one packed ownership relation from the schedule."""

    owned_body_start = int(
        schedule.owned_body_starts[span_ordinal].detach().to("cpu")
    )
    owned_body_stop = int(
        schedule.owned_body_stops[span_ordinal].detach().to("cpu")
    )
    return TaskBasisDocumentContinuationSpan(
        available_document_ids=available_document_ids,
        available_document_offsets=available_document_offsets,
        available_logical_positions=available_logical_positions,
        owned_physical_positions=body_physical_positions[
            owned_body_start:owned_body_stop
        ],
    )


def task_basis_population_normalized_span_error(
    target_values: torch.Tensor,
    normalized_reconstruction_values: torch.Tensor,
    span_layout: PackedBasisLayout,
    target_layout: PackedBasisLayout,
    row_validity: torch.Tensor,
) -> TaskBasisNormalizedRowError:
    """Measure one aligned bounded span in normalized and task coordinates.

    Backbone decoding supplies a complete target layout; standalone
    autoembedding supplies its selected target layout. ``row_validity`` is the
    explicit physical-tail operand and does not change either target relation.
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
    live = live_scalar_mask(target_values, valid_counts) & row_validity[:, None]
    normalized_output = normalized_reconstruction_values[:, :scalar_capacity]
    task_output = restore_coefficient_values(
        normalized_output,
        population_sigmas,
    )
    task_cover = basis_coefficient_metric_cover(
        target_values,
        task_output,
        span_layout,
        population_sigmas,
    )
    zero = torch.zeros_like(normalized_target)
    normalized_target_energy = normalized_target.detach().to(torch.float64)
    normalized_output_energy = normalized_output.detach().to(torch.float64)
    zero_energy = torch.zeros_like(normalized_target_energy)
    target_squared = torch.where(
        live,
        normalized_target_energy.square(),
        zero_energy,
    ).sum(1)
    reconstruction_squared = torch.where(
        live,
        normalized_output_energy.square(),
        zero_energy,
    ).sum(1)
    squared_error_energy = torch.where(
        live,
        (normalized_target_energy - normalized_output_energy).square(),
        zero_energy,
    ).sum(1)
    squared_error = torch.where(
        live,
        (normalized_target - normalized_output).square(),
        zero,
    ).sum(1)
    matched_documents = span_layout.rows.document_ids
    document_count = target_layout.rows.document_offsets.shape[0] - 1
    matched_row_counts = grouped_sum(
        row_validity.to(torch.int64),
        matched_documents,
        document_count,
    )
    return TaskBasisNormalizedRowError(
        normalized_target_squared_sum=grouped_sum(
            target_squared,
            matched_documents,
            document_count,
        ),
        normalized_reconstruction_squared_sum=grouped_sum(
            reconstruction_squared,
            matched_documents,
            document_count,
        ),
        normalized_squared_error=grouped_sum(
            squared_error_energy,
            matched_documents,
            document_count,
        ),
        task_squared_error=grouped_sum(
            task_cover.squared_error * row_validity,
            matched_documents,
            document_count,
        ),
        differentiable_normalized_squared_error=grouped_sum(
            squared_error,
            matched_documents,
            document_count,
        ),
        matched_row_counts=matched_row_counts,
        matched_scalar_counts=grouped_sum(
            valid_counts * row_validity,
            matched_documents,
            document_count,
        ),
        target_row_counts=target_layout.rows.document_offsets.diff(),
        target_scalar_counts=basis_row_layout_document_scalar_counts(
            target_layout.rows
        ),
        reconstruction_row_counts=matched_row_counts,
        reconstruction_scalar_counts=grouped_sum(
            valid_counts * row_validity,
            matched_documents,
            document_count,
        ),
    )
__all__ = [
    "PackedTaskBasisDocumentContinuationSchedule",
    "TaskBasisDocumentContinuationSpan",
    "TaskBasisNormalizedRowError",
    "task_basis_population_normalized_span_error",
    "task_basis_document_continuation_schedule",
    "task_basis_document_continuation_span",
]
