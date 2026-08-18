"""Shared A/B field sampling over an existing coefficient carrier."""

from __future__ import annotations

from typing import NamedTuple

import torch
from quack.sparse_tree_policy import sample_sparse_tree_policy_masks_out

from src.data.sparse_multilod import SparseTreeExecution, SparseTreeRoute

from .counted_epsilon_ztc_route_selected import publish_counted_selected_route
from .counted_epsilon_ztc_route_supervision import counted_route_supervision
from .counted_epsilon_ztc_route_workspace import (
    CountedEpsilonZTCRouteWorkspace,
)
from .epsilon_ztc_field_types import ContinuousEpsilonZTCField
from .epsilon_ztc_sample_weighting import EpsilonZTCSampleWeighting


class CountedEpsilonZTCRoute(NamedTuple):
    """One carrier-bounded sampled route and its direct field supervision."""

    route: SparseTreeRoute
    execution: SparseTreeExecution
    nll_sum: torch.Tensor | None
    correct_count: torch.Tensor | None
    supervised_count: torch.Tensor | None


def counted_route_from_workspace(
    workspace: CountedEpsilonZTCRouteWorkspace,
    *,
    document_count: int,
    scale_count: int,
    nll_sum: torch.Tensor | None,
    correct_count: torch.Tensor | None,
    supervised_count: torch.Tensor | None,
) -> CountedEpsilonZTCRoute:
    """Expose one already-published route without changing its semantics."""

    route = SparseTreeRoute(
        successor_masks=workspace.route_successor_masks[: workspace.row_capacity],
        document_ids=workspace.route_document_ids[: workspace.row_capacity],
        scale_ids=workspace.route_scale_ids[: workspace.row_capacity],
        ordinals=workspace.route_ordinals[: workspace.row_capacity],
        logical_row_count=workspace.logical_row_count,
        scale_offsets=workspace.scale_offsets[: scale_count + 1],
        scale_document_offsets=workspace.scale_document_offsets[
            :scale_count, : document_count + 1
        ],
        root_capacities=workspace.root_capacities[:document_count],
    )
    execution = SparseTreeExecution(
        document_ids=workspace.route_document_ids[: workspace.row_capacity],
        scale_ids=workspace.route_scale_ids[: workspace.row_capacity],
        ordinals=workspace.route_ordinals[: workspace.row_capacity],
        logical_row_count=workspace.logical_row_count,
        scale_offsets=workspace.scale_offsets[: scale_count + 1],
        scale_document_offsets=workspace.scale_document_offsets[
            :scale_count, : document_count + 1
        ],
        content_document_offsets=workspace.content_document_offsets[
            : document_count + 1
        ],
        source_to_sequence=workspace.source_to_sequence,
        sequence_index_base=0,
        sequence_scale_ids=workspace.sequence_scale_ids,
        sequence_ordinals=workspace.sequence_ordinals,
    )
    return CountedEpsilonZTCRoute(
        route=route,
        execution=execution,
        nll_sum=nll_sum,
        correct_count=correct_count,
        supervised_count=supervised_count,
    )


# The carrier sampler is a host-scheduled program of cute-compiled policy
# kernels writing caller-owned route storage under no_grad; it is one opaque
# boundary for whole-forward compilation rather than a set of untraceable
# launches inside the traced region.
@torch.compiler.disable
def sample_counted_epsilon_ztc_carrier(
    *,
    sample_weighting: EpsilonZTCSampleWeighting,
    workspace: CountedEpsilonZTCRouteWorkspace,
    supervision_field: ContinuousEpsilonZTCField,
    log_relative_epsilon: torch.Tensor,
    target_route: SparseTreeRoute,
    target_execution: SparseTreeExecution,
    target_log_critical_epsilon: torch.Tensor,
    estimator_selections: torch.Tensor,
    rejection_w_own: torch.Tensor,
    rejection_w_sibling_deviation: torch.Tensor,
    rejection_w_concentration: torch.Tensor,
    rejection_budget: torch.Tensor,
    rejection_rng_state: torch.Tensor,
    active_scale_count: torch.Tensor,
    minimum_threshold_scale: torch.Tensor,
    budget_minimum_scale: torch.Tensor,
    scale_count: int,
) -> CountedEpsilonZTCRoute:
    """Evaluate supervision, sample its PDF, then compact the input carrier.

    This is the complete shared A/B operation.  It cannot invent a Morton
    address, load another coefficient, grow a frontier, or choose a workspace.
    The estimator returns the field; the staged task operands control sampling;
    publication only removes rows from ``target_route``.
    """

    carrier_capacity = min(
        workspace.source_row_capacity,
        target_route.document_ids.shape[0],
        target_route.scale_ids.shape[0],
        target_route.ordinals.shape[0],
        target_route.successor_masks.shape[0],
        target_execution.source_to_sequence.shape[0],
        target_log_critical_epsilon.shape[0],
    )
    target_documents = target_route.document_ids[:carrier_capacity]
    target_scales = target_route.scale_ids[:carrier_capacity]
    target_ordinals = target_route.ordinals[:carrier_capacity]
    target_successor_masks = target_route.successor_masks[:carrier_capacity]
    target_source_to_sequence = target_execution.source_to_sequence[
        :carrier_capacity
    ]
    selected_successor_masks = workspace.selected_scale_major_masks[
        :carrier_capacity
    ]
    target_log_critical_epsilon = target_log_critical_epsilon[
        :carrier_capacity
    ]
    target_count = target_route.logical_row_count
    nll_sum, correct_count, supervised_count = counted_route_supervision(
        supervision_field.log_critical_epsilon,
        supervision_field.precision,
        target_source_to_sequence,
        log_relative_epsilon,
        target_documents,
        target_log_critical_epsilon,
        target_count,
        workspace.mask,
    )
    with torch.no_grad():
        document_count = estimator_selections.shape[0]
        workspace.publication.active_document_count.fill_(document_count)
        active_documents = workspace.publication.active_documents[
            :document_count
        ]
        published_budgets = workspace.publication.rejection_budget[
            :document_count
        ]
        sample_weighting.publish_document_budgets(
            active_documents=active_documents,
            supplied_budgets=rejection_budget,
            minimum_scale=budget_minimum_scale,
            root_capacities=target_route.root_capacities,
            document_count=workspace.publication.active_document_count,
            rng_state=rejection_rng_state,
            output_budgets=published_budgets,
        )
        sample_sparse_tree_policy_masks_out(
            sample_weighting.tree_function,
            sample_weighting.tree_operands(
                field=supervision_field,
                source_to_sequence=target_source_to_sequence,
                estimator_selections=estimator_selections,
                active_documents=active_documents,
                document_log_epsilon=log_relative_epsilon,
                w_own=rejection_w_own,
                w_sibling_deviation=rejection_w_sibling_deviation,
                w_concentration=rejection_w_concentration,
                minimum_threshold_scale=minimum_threshold_scale,
                published_budgets=published_budgets,
                budget_minimum_scale=budget_minimum_scale,
            ),
            target_scales,
            target_documents,
            target_ordinals,
            target_successor_masks,
            target_count,
            document_count,
            rejection_rng_state,
            active_scale_count,
            selected_successor_masks,
            workspace.rejection_candidate_counts,
        )
        publish_counted_selected_route(
            workspace,
            source_document_ids=target_documents,
            source_scale_ids=target_scales,
            source_ordinals=target_ordinals,
            source_logical_row_count=target_count,
            selected_successor_masks=(
                selected_successor_masks
            ),
            document_count=estimator_selections.shape[0],
            scale_count=scale_count,
        )
    return counted_route_from_workspace(
        workspace,
        document_count=estimator_selections.shape[0],
        scale_count=scale_count,
        nll_sum=nll_sum,
        correct_count=correct_count,
        supervised_count=supervised_count,
    )


def epsilon_ztc_field_positions(
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact scale/Morton coordinates independent of route density."""

    return scale_ids, ordinals


__all__ = [
    "CountedEpsilonZTCRoute",
    "counted_route_from_workspace",
    "epsilon_ztc_field_positions",
    "sample_counted_epsilon_ztc_carrier",
]
