"""Bounded execution relations for packed literal task-basis documents.

Each document's logical sequence remains ``[header][coefficient body]``.
Physical spans own disjoint body rows across the ragged pack and recompute only
same-document present rows that can reach them through the configured
local-causal transformer stack.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_rows import PackedBasisLayout, PackedBasisRows
from .coefficient_population_preconditioning import (
    coefficient_population_sigmas,
    precondition_coefficient_values,
)
from .task_metric_relation import sum_by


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
    owned_body_row_positions: torch.Tensor


class TaskBasisDocumentReceiptRelation(NamedTuple):
    """Exact row and physical-span receipts for one reconstructed document."""

    summed_values: torch.Tensor
    row_receipt_counts: torch.Tensor
    span_receipt_counts: torch.Tensor


class TaskBasisNormalizedRowError(NamedTuple):
    """Population-coordinate moments plus the model-dtype backward operand."""

    normalized_target_squared_sum: torch.Tensor
    normalized_reconstruction_squared_sum: torch.Tensor
    normalized_squared_error: torch.Tensor
    differentiable_normalized_squared_error: torch.Tensor
    matched_row_counts: torch.Tensor
    matched_scalar_counts: torch.Tensor
    target_row_counts: torch.Tensor
    target_scalar_counts: torch.Tensor
    reconstruction_row_counts: torch.Tensor
    reconstruction_scalar_counts: torch.Tensor


class _PackedLocalCausalSearch(NamedTuple):
    document_ids: torch.Tensor
    logical_positions: torch.Tensor
    packed_logical_positions: torch.Tensor
    document_position_bases: torch.Tensor


def _packed_local_causal_search(
    present_document_ids: torch.Tensor,
    present_document_offsets: torch.Tensor,
    present_logical_positions: torch.Tensor,
) -> _PackedLocalCausalSearch:
    document_count = present_document_offsets.shape[0] - 1
    position_extents = (
        present_logical_positions.new_zeros(document_count)
        .scatter_reduce(
            0,
            present_document_ids,
            present_logical_positions,
            reduce="amax",
            include_self=True,
        )
        .add(1)
    )
    position_bases = torch.cat(
        (position_extents.new_zeros(1), position_extents.cumsum(0))
    )
    packed_logical_positions = (
        present_logical_positions
        + position_bases.index_select(0, present_document_ids)
    )
    return _PackedLocalCausalSearch(
        document_ids=present_document_ids,
        logical_positions=present_logical_positions,
        packed_logical_positions=packed_logical_positions,
        document_position_bases=position_bases,
    )


def _search_present_local_causal_reachability(
    search: _PackedLocalCausalSearch,
    owned_physical_positions: torch.Tensor,
    *,
    layer_count: int,
    local_window: int,
) -> torch.Tensor:
    match owned_physical_positions.shape[0]:
        case 0:
            return owned_physical_positions
        case _owned_row_count:
            reachable = owned_physical_positions

    for _layer_ordinal in range(layer_count):
        reachable_documents = search.document_ids.index_select(0, reachable)
        reachable_logical_positions = (
            search.packed_logical_positions.index_select(0, reachable)
        )
        predecessor_starts = torch.searchsorted(
            search.packed_logical_positions,
            torch.maximum(
                reachable_logical_positions - (local_window - 1),
                search.document_position_bases.index_select(
                    0,
                    reachable_documents,
                ),
            ),
        )
        predecessor_stops = torch.searchsorted(
            search.packed_logical_positions,
            reachable_logical_positions,
            right=True,
        )
        cumulative_stops = predecessor_stops.cummax(0).values
        group_start_mask = torch.cat(
            (
                torch.ones(
                    1,
                    dtype=torch.bool,
                    device=search.logical_positions.device,
                ),
                predecessor_starts[1:] > cumulative_stops[:-1],
            )
        )
        group_start_ordinals = torch.nonzero(group_start_mask).flatten()
        group_stop_ordinals = torch.cat(
            (
                group_start_ordinals[1:] - 1,
                group_start_ordinals.new_tensor(
                    (predecessor_starts.shape[0] - 1,)
                ),
            )
        )
        merged_starts = predecessor_starts.index_select(
            0,
            group_start_ordinals,
        )
        merged_stops = cumulative_stops.index_select(
            0,
            group_stop_ordinals,
        )
        merged_lengths = merged_stops - merged_starts
        merged_offsets = torch.cat(
            (
                merged_lengths.new_zeros(1),
                merged_lengths.cumsum(0)[:-1],
            )
        )
        repeated_starts = torch.repeat_interleave(
            merged_starts,
            merged_lengths,
        )
        repeated_offsets = torch.repeat_interleave(
            merged_offsets,
            merged_lengths,
        )
        within_merged_range = torch.arange(
            repeated_starts.shape[0],
            dtype=torch.int64,
            device=search.document_ids.device,
        ) - repeated_offsets
        reachable = repeated_starts + within_merged_range
    return reachable


def present_local_causal_reachability(
    present_document_ids: torch.Tensor,
    present_document_offsets: torch.Tensor,
    present_logical_positions: torch.Tensor,
    owned_physical_positions: torch.Tensor,
    *,
    layer_count: int,
    local_window: int,
) -> torch.Tensor:
    """Return physical present rows that can reach packed owned outputs.

    Each reverse layer maps the currently required query rows to the union of
    present keys in the same document and local-causal window.  Document-local
    positions are lifted into a monotone packed search coordinate solely for
    the range search, while returned indices remain positions in the original
    physical relation.  Repeating the reduction once per layer follows actual
    rows across holes without allowing a predecessor interval to cross a
    document boundary.
    """

    return _search_present_local_causal_reachability(
        _packed_local_causal_search(
            present_document_ids,
            present_document_offsets,
            present_logical_positions,
        ),
        owned_physical_positions,
        layer_count=layer_count,
        local_window=local_window,
    )


def task_basis_document_continuation_schedule(
    available_document_ids: torch.Tensor,
    available_document_offsets: torch.Tensor,
    available_logical_positions: torch.Tensor,
    body_physical_positions: torch.Tensor,
    *,
    physical_row_capacity: int,
    layer_count: int,
    local_window: int,
) -> PackedTaskBasisDocumentContinuationSchedule:
    """Partition packed ragged bodies while charging exact causal overlap."""

    owned_body_starts = []
    owned_body_stops = []
    body_start = 0
    body_row_count = body_physical_positions.shape[0]
    causal_search = _packed_local_causal_search(
        available_document_ids,
        available_document_offsets,
        available_logical_positions,
    )
    while body_start < body_row_count:
        largest_candidate_body_stop = min(
            body_row_count,
            body_start + physical_row_capacity,
        )
        candidate_body_start = body_start + 1
        candidate_body_stop = largest_candidate_body_stop
        accepted_body_stop = body_start
        while candidate_body_start <= candidate_body_stop:
            midpoint_body_stop = (
                candidate_body_start + candidate_body_stop
            ) // 2
            midpoint_input_physical_positions = (
                _search_present_local_causal_reachability(
                    causal_search,
                    body_physical_positions[body_start:midpoint_body_stop],
                    layer_count=layer_count,
                    local_window=local_window,
                )
            )
            match (
                midpoint_input_physical_positions.shape[0]
                <= physical_row_capacity
            ):
                case True:
                    accepted_body_stop = midpoint_body_stop
                    candidate_body_start = midpoint_body_stop + 1
                case False:
                    candidate_body_stop = midpoint_body_stop - 1
        match accepted_body_stop > body_start:
            case True:
                pass
            case False:
                one_row_input_count = _search_present_local_causal_reachability(
                    causal_search,
                    body_physical_positions[body_start : body_start + 1],
                    layer_count=layer_count,
                    local_window=local_window,
                ).shape[0]
                raise ValueError(
                    "physical row capacity cannot own a new logical body row "
                    "after exact present-row causal reachability: capacity="
                    f"{physical_row_capacity}, reachable_rows="
                    f"{one_row_input_count}"
                )
        owned_body_starts.append(body_start)
        owned_body_stops.append(accepted_body_stop)
        body_start = accepted_body_stop
    return PackedTaskBasisDocumentContinuationSchedule(
        owned_body_starts=available_logical_positions.new_tensor(
            owned_body_starts,
            dtype=torch.int64,
        ),
        owned_body_stops=available_logical_positions.new_tensor(
            owned_body_stops,
            dtype=torch.int64,
        ),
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
        owned_body_row_positions=torch.arange(
            owned_body_start,
            owned_body_stop,
            dtype=torch.int64,
            device=available_logical_positions.device,
        ),
    )


def select_task_basis_rows(
    rows: PackedBasisRows,
    row_positions: torch.Tensor,
) -> PackedBasisRows:
    """Select explicit coefficient rows while retaining complete identities."""

    document_ids = rows.document_ids.index_select(0, row_positions)
    document_counts = torch.bincount(
        document_ids,
        minlength=rows.document_offsets.shape[0] - 1,
    )
    document_offsets = torch.cat(
        (document_counts.new_zeros(1), document_counts.cumsum(0))
    )
    return PackedBasisRows(
        values=rows.values.index_select(0, row_positions),
        addresses=rows.addresses.index_select(0, row_positions),
        root_span_positions=rows.root_span_positions.index_select(
            0,
            row_positions,
        ),
        refinement_stages=rows.refinement_stages.index_select(0, row_positions),
        refinement_node_positions=rows.refinement_node_positions.index_select(
            0,
            row_positions,
        ),
        complete_row_positions=rows.complete_row_positions.index_select(
            0,
            row_positions,
        ),
        valid_counts=rows.valid_counts.index_select(0, row_positions),
        document_ids=document_ids,
        document_offsets=document_offsets,
    )


def task_basis_population_normalized_row_error_at_positions(
    target: PackedBasisRows,
    normalized_reconstruction: PackedBasisRows,
    target_layout: PackedBasisLayout,
    target_positions: torch.Tensor,
    reconstruction_positions: torch.Tensor,
    target_row_counts: torch.Tensor,
    target_scalar_counts: torch.Tensor,
) -> TaskBasisNormalizedRowError:
    """Reduce one already-aligned bounded row relation."""

    target_values = target.values.index_select(0, target_positions)
    population_sigmas = coefficient_population_sigmas(
        target_layout.population_sigma,
        target_layout.population_sigma_positions.index_select(
            0,
            target_positions,
        ),
        target_values,
    )
    normalized_target = precondition_coefficient_values(
        target_values,
        population_sigmas,
    )
    scalar_capacity = target.values.shape[1]
    lanes = torch.arange(scalar_capacity, device=target.values.device)
    valid_counts = target.valid_counts.index_select(0, target_positions)
    live = lanes[None, :] < valid_counts[:, None]
    normalized_output = normalized_reconstruction.values.index_select(
        0,
        reconstruction_positions,
    )[:, :scalar_capacity]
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
    matched_documents = target.document_ids.index_select(0, target_positions)
    document_count = target.document_offsets.shape[0] - 1
    reconstruction_row_counts = torch.bincount(
        normalized_reconstruction.document_ids,
        minlength=document_count,
    )
    return TaskBasisNormalizedRowError(
        normalized_target_squared_sum=sum_by(
            target_squared,
            matched_documents,
            document_count,
        ),
        normalized_reconstruction_squared_sum=sum_by(
            reconstruction_squared,
            matched_documents,
            document_count,
        ),
        normalized_squared_error=sum_by(
            squared_error_energy,
            matched_documents,
            document_count,
        ),
        differentiable_normalized_squared_error=sum_by(
            squared_error,
            matched_documents,
            document_count,
        ),
        matched_row_counts=torch.bincount(
            matched_documents,
            minlength=document_count,
        ),
        matched_scalar_counts=sum_by(
            valid_counts,
            matched_documents,
            document_count,
        ),
        target_row_counts=target_row_counts,
        target_scalar_counts=target_scalar_counts,
        reconstruction_row_counts=reconstruction_row_counts,
        reconstruction_scalar_counts=sum_by(
            normalized_reconstruction.valid_counts,
            normalized_reconstruction.document_ids,
            document_count,
        ),
    )


def task_basis_population_normalized_row_error(
    target: PackedBasisRows,
    normalized_reconstruction: PackedBasisRows,
    target_layout: PackedBasisLayout,
) -> TaskBasisNormalizedRowError:
    """Measure an arbitrary nested row relation before population ``c_out``."""

    target_identities, target_order = torch.sort(
        target.complete_row_positions
    )
    insertion = torch.searchsorted(
        target_identities,
        normalized_reconstruction.complete_row_positions,
    )
    searchable = torch.cat(
        (target_identities, target_identities.new_full((1,), -1))
    )
    matched = searchable.index_select(
        0,
        insertion.clamp_max(target_identities.shape[0]),
    ).eq(normalized_reconstruction.complete_row_positions)
    reconstruction_positions = torch.nonzero(matched).flatten()
    target_positions = target_order.index_select(
        0,
        insertion.index_select(0, reconstruction_positions),
    )
    return task_basis_population_normalized_row_error_at_positions(
        target,
        normalized_reconstruction,
        target_layout,
        target_positions,
        reconstruction_positions,
        torch.bincount(
            target.document_ids,
            minlength=target.document_offsets.shape[0] - 1,
        ),
        sum_by(
            target.valid_counts,
            target.document_ids,
            target.document_offsets.shape[0] - 1,
        ),
    )


def task_basis_complete_population_normalized_span_error(
    complete_target: PackedBasisRows,
    normalized_span: PackedBasisRows,
    complete_layout: PackedBasisLayout,
    complete_document_row_counts: torch.Tensor,
    complete_document_scalar_counts: torch.Tensor,
) -> TaskBasisNormalizedRowError:
    """Measure a decoder span by its canonical complete-row ordinals.

    A complete row identity is literally its ordinal in the source-authored
    complete relation.  Decoder spans retain those ordinals, so no complete
    coefficient population is sorted, copied, or normalized to measure a
    bounded output.
    """

    reconstruction_positions = torch.arange(
        normalized_span.values.shape[0],
        dtype=torch.int64,
        device=normalized_span.values.device,
    )
    return task_basis_population_normalized_row_error_at_positions(
        complete_target,
        normalized_span,
        complete_layout,
        normalized_span.complete_row_positions,
        reconstruction_positions,
        complete_document_row_counts,
        complete_document_scalar_counts,
    )


def allocate_task_basis_document_receipt_relation(
    reference_values: torch.Tensor,
    complete_layout: PackedBasisLayout,
    span_count: int,
) -> TaskBasisDocumentReceiptRelation:
    """Allocate an exact document receipt without a second coefficient packet."""

    return TaskBasisDocumentReceiptRelation(
        summed_values=reference_values.new_zeros(
            complete_layout.addresses.shape[0],
            reference_values.shape[1],
        ),
        row_receipt_counts=complete_layout.complete_row_positions.new_zeros(
            complete_layout.addresses.shape[0]
        ),
        span_receipt_counts=(
            complete_layout.complete_row_positions.new_zeros(span_count)
        ),
    )


def accumulate_task_basis_document_span_receipt_relation(
    receipts: TaskBasisDocumentReceiptRelation,
    span_ordinal: int,
    owned_body_row_positions: torch.Tensor,
    rows: PackedBasisRows,
) -> None:
    """Fold decoder values through the schedule's exact ownership relation."""

    row_positions = owned_body_row_positions
    receipts.summed_values.index_add_(0, row_positions, rows.values)
    receipts.row_receipt_counts.index_add_(
        0,
        row_positions,
        torch.ones_like(row_positions),
    )
    receipt_position = receipts.span_receipt_counts.new_tensor((span_ordinal,))
    receipts.span_receipt_counts.index_add_(
        0,
        receipt_position,
        torch.ones_like(receipt_position),
    )


def materialize_task_basis_document_rows(
    receipts: TaskBasisDocumentReceiptRelation,
    complete_layout: PackedBasisLayout,
) -> PackedBasisRows:
    """Materialize only an exactly-once complete document span sweep."""

    exact_rows = bool(receipts.row_receipt_counts.eq(1).all().to("cpu"))
    exact_spans = bool(receipts.span_receipt_counts.eq(1).all().to("cpu"))
    match exact_rows, exact_spans:
        case True, True:
            return PackedBasisRows(
                values=receipts.summed_values,
                addresses=complete_layout.addresses,
                root_span_positions=complete_layout.root_span_positions,
                refinement_stages=complete_layout.refinement_stages,
                refinement_node_positions=(
                    complete_layout.refinement_node_positions
                ),
                complete_row_positions=complete_layout.complete_row_positions,
                valid_counts=complete_layout.valid_counts,
                document_ids=complete_layout.document_ids,
                document_offsets=complete_layout.document_offsets,
            )
        case receipt_state:
            raise ValueError(
                "document continuation is not an exactly-once complete "
                f"receipt relation: {receipt_state!r}"
            )


__all__ = [
    "PackedTaskBasisDocumentContinuationSchedule",
    "TaskBasisDocumentContinuationSpan",
    "TaskBasisDocumentReceiptRelation",
    "TaskBasisNormalizedRowError",
    "accumulate_task_basis_document_span_receipt_relation",
    "allocate_task_basis_document_receipt_relation",
    "materialize_task_basis_document_rows",
    "present_local_causal_reachability",
    "select_task_basis_rows",
    "task_basis_complete_population_normalized_span_error",
    "task_basis_document_continuation_schedule",
    "task_basis_document_continuation_span",
    "task_basis_population_normalized_row_error",
    "task_basis_population_normalized_row_error_at_positions",
]
