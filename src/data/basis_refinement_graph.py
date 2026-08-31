"""Causal epsilon-ZTC reduction over one occupied product-refinement forest.

The source supplies explicit root spans, product paths, present CSR edges, and
coefficient alignment.  This module applies document-local causal ordering,
constructs one target per present edge, and converts every rejected frontier
edge into its precomputed later-stage node intervals. Selection consumes the
already-analyzed complete coefficient relation; rejected rows do not enter the
selected transfer, embedding, sequence allocation, or attention relation.

There are no modality cases, scalar path codes, fixed arities, successor
bitmasks, or independent sparsification orderings.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_rows import (
    BasisRefinementSelection,
    PackedBasisGraphField,
    PackedBasisRefinementGraph,
)
from .product_refinement import (
    bounded_maximum_stage,
    ProductRefinementIndex,
    causal_product_order,
    descendant_frontiers_for_nodes,
    reindex_product_refinement,
)
from .source_sampling import exclusive_prefix_offsets


class PackedRefinementLogEpsilonRateCoordinates(NamedTuple):
    """One aligned rate-observation slot per source document.

    ``observed`` selects documents with a finite coefficient-bearing
    transition. ``achieved_coefficient_rows`` records the indivisible-node
    floor-side rate represented by each selected log-epsilon coordinate.
    """

    observed: torch.Tensor
    sampled_log_epsilon: torch.Tensor
    achieved_coefficient_rows: torch.Tensor


def edge_parent_positions(index: ProductRefinementIndex) -> torch.Tensor:
    """THE per-edge parent-position relation over the present CSR children."""

    return torch.repeat_interleave(
        torch.arange(
            index.node_stages.shape[0],
            dtype=torch.int64,
            device=index.child_positions.device,
        ),
        index.child_offsets.diff(),
    )


def _interval_node_positions(
    starts: torch.Tensor,
    stops: torch.Tensor,
) -> torch.Tensor:
    lengths = stops - starts
    interval_rows = torch.repeat_interleave(
        torch.arange(starts.shape[0], dtype=torch.int64, device=starts.device),
        lengths,
    )
    interval_offsets = exclusive_prefix_offsets(lengths)
    local_positions = (
        torch.arange(
            interval_rows.shape[0],
            dtype=torch.int64,
            device=starts.device,
        )
        - interval_offsets.index_select(0, interval_rows)
    )
    return starts.index_select(0, interval_rows) + local_positions


def critical_refinement_field(
    own_log_epsilon: torch.Tensor,
    parent_positions: torch.Tensor,
    node_stages: torch.Tensor,
) -> torch.Tensor:
    """Compute every node's maximum descendant transition coordinate."""

    critical = own_log_epsilon.clone()
    maximum_stage = bounded_maximum_stage(node_stages)
    for stage in reversed(range(1, maximum_stage + 1)):
        children = torch.nonzero(node_stages.eq(stage)).flatten()
        parents = parent_positions.index_select(0, children)
        critical.scatter_reduce_(
            0,
            parents,
            critical.index_select(0, children),
            reduce="amax",
            include_self=True,
        )
    return critical


def refinement_graph(
    *,
    index: ProductRefinementIndex,
    coefficient_mandatory: torch.Tensor,
    coefficient_own_log_epsilon: torch.Tensor,
    coefficient_child_log_priority: torch.Tensor,
) -> PackedBasisRefinementGraph:
    """Publish one ordered forest with distinct threshold and priority fields."""

    node_order = causal_product_order(index)
    ordered_index = reindex_product_refinement(index, node_order)
    mandatory_values = coefficient_mandatory.index_select(
        0,
        ordered_index.coefficient_row_positions,
    )
    epsilon_values = coefficient_own_log_epsilon.index_select(
        0,
        ordered_index.coefficient_row_positions,
    )
    priority_values = coefficient_child_log_priority.index_select(
        0,
        ordered_index.coefficient_row_positions,
    )
    node_count = ordered_index.node_stages.shape[0]
    mandatory_count = torch.zeros(
        node_count,
        dtype=torch.int64,
        device=mandatory_values.device,
    ).index_add(
        0,
        ordered_index.coefficient_node_positions,
        mandatory_values.to(torch.int64),
    )
    own_log_epsilon = torch.full(
        (node_count,),
        -torch.inf,
        dtype=epsilon_values.dtype,
        device=epsilon_values.device,
    )
    own_log_epsilon.scatter_reduce_(
        0,
        ordered_index.coefficient_node_positions,
        epsilon_values,
        reduce="amax",
        include_self=True,
    )
    own_log_priority = torch.full(
        (node_count,),
        -torch.inf,
        dtype=priority_values.dtype,
        device=priority_values.device,
    )
    own_log_priority.scatter_reduce_(
        0,
        ordered_index.coefficient_node_positions,
        priority_values,
        reduce="amax",
        include_self=True,
    )
    return PackedBasisRefinementGraph(
        index=ordered_index,
        node_mandatory=mandatory_count > 0,
        critical_log_epsilon=critical_refinement_field(
            own_log_epsilon,
            ordered_index.parent_positions,
            ordered_index.node_stages,
        ),
        child_log_priority=critical_refinement_field(
            own_log_priority,
            ordered_index.parent_positions,
            ordered_index.node_stages,
        ),
    )


def _realize_refinement_node_mask(
    graph: PackedBasisRefinementGraph,
    raw_retained: torch.Tensor,
) -> BasisRefinementSelection:
    """Apply one ancestor-aware node proposal to the present CSR frontier."""

    index = graph.index
    node_count = index.node_stages.shape[0]
    edge_parents = edge_parent_positions(index)
    children = index.child_positions
    maximum_stage = bounded_maximum_stage(index.node_stages)
    retained = torch.zeros(
        node_count,
        dtype=torch.bool,
        device=index.node_stages.device,
    )
    roots = torch.nonzero(index.parent_positions < 0).flatten()
    retained[roots] = True
    suppressed = torch.zeros_like(retained)
    accepted_parts = [children.new_empty(0)]
    rejected_parts = [children.new_empty(0)]
    child_stages = index.node_stages.index_select(0, children)
    for stage in range(1, maximum_stage + 1):
        stage_edges = torch.nonzero(child_stages.eq(stage)).flatten()
        stage_children = children.index_select(0, stage_edges)
        stage_parents = edge_parents.index_select(0, stage_edges)
        parent_live = retained.index_select(0, stage_parents)
        child_live = (
            parent_live
            & raw_retained.index_select(0, stage_children)
            & ~suppressed.index_select(0, stage_children)
        )
        retained[stage_children] = child_live
        accepted_parts.append(stage_edges[child_live])
        rejected_edges = stage_edges[parent_live & ~child_live]
        rejected_parts.append(rejected_edges)
        rejected_children = children.index_select(0, rejected_edges)
        _, rejected_starts, rejected_stops, _ = (
            descendant_frontiers_for_nodes(index, rejected_children)
        )
        suppressed[
            _interval_node_positions(rejected_starts, rejected_stops)
        ] = True

    accepted_edge_positions = torch.cat(accepted_parts)
    rejected_edge_positions = torch.cat(rejected_parts)
    rejected_children = children.index_select(0, rejected_edge_positions)
    (
        rejected_frontier_stages,
        rejected_frontier_starts,
        rejected_frontier_stops,
        rejected_frontier_offsets,
    ) = descendant_frontiers_for_nodes(index, rejected_children)
    rejected_coefficient_starts = index.node_coefficient_offsets.index_select(
        0,
        rejected_frontier_starts,
    )
    rejected_coefficient_stops = index.node_coefficient_offsets.index_select(
        0,
        rejected_frontier_stops,
    )
    node_positions = torch.nonzero(retained).flatten()
    coefficient_positions = torch.nonzero(
        retained.index_select(0, index.coefficient_node_positions)
    ).flatten()
    return BasisRefinementSelection(
        node_positions=node_positions,
        coefficient_positions=coefficient_positions,
        accepted_edge_positions=accepted_edge_positions,
        rejected_edge_positions=rejected_edge_positions,
        rejected_descendant_frontier_stages=rejected_frontier_stages,
        rejected_descendant_frontier_starts=rejected_frontier_starts,
        rejected_descendant_frontier_stops=rejected_frontier_stops,
        rejected_descendant_frontier_offsets=rejected_frontier_offsets,
        rejected_descendant_coefficient_starts=rejected_coefficient_starts,
        rejected_descendant_coefficient_stops=rejected_coefficient_stops,
    )


def _minimum_retained_node_mask(
    graph: PackedBasisRefinementGraph,
) -> torch.Tensor:
    """Return roots plus the ancestor closure of source-mandatory nodes."""

    index = graph.index
    retained = graph.node_mandatory.clone()
    retained[index.parent_positions < 0] = True
    maximum_stage = bounded_maximum_stage(index.node_stages)
    for stage in reversed(range(1, maximum_stage + 1)):
        selected = torch.nonzero(
            index.node_stages.eq(stage) & retained
        ).flatten()
        retained[
            index.parent_positions.index_select(0, selected)
        ] = True
    return retained


def close_refinement_node_mask(
    graph: PackedBasisRefinementGraph,
    retained_nodes: torch.Tensor,
) -> torch.Tensor:
    """Close one node mask through roots, mandatory rows, and ancestry.

    Idempotent; the complete-row PDF/budget reduction and source-declared
    coefficient-mask comparators reach realization through this one closure.
    """

    index = graph.index
    raw_retained = _minimum_retained_node_mask(graph) | retained_nodes
    maximum_stage = bounded_maximum_stage(index.node_stages)
    for stage in reversed(range(1, maximum_stage + 1)):
        selected = torch.nonzero(
            index.node_stages.eq(stage) & raw_retained
        ).flatten()
        raw_retained[
            index.parent_positions.index_select(0, selected)
        ] = True
    return raw_retained


def select_refinement_nodes_from_node_mask(
    graph: PackedBasisRefinementGraph,
    retained_nodes: torch.Tensor,
) -> BasisRefinementSelection:
    """Realize one node mask after the shared root/mandatory/ancestor closure."""

    return _realize_refinement_node_mask(
        graph,
        close_refinement_node_mask(graph, retained_nodes),
    )


def select_refinement_nodes_from_coefficient_mask(
    graph: PackedBasisRefinementGraph,
    coefficient_retained: torch.Tensor,
) -> BasisRefinementSelection:
    """Close one source-declared coefficient support through graph ancestry."""

    index = graph.index
    raw_retained = _minimum_retained_node_mask(graph)
    selected_count = torch.zeros(
        index.node_stages.shape[0],
        dtype=torch.int64,
        device=coefficient_retained.device,
    ).index_add(
        0,
        index.coefficient_node_positions,
        coefficient_retained.to(torch.int64),
    )
    raw_retained |= selected_count > 0
    maximum_stage = bounded_maximum_stage(index.node_stages)
    for stage in reversed(range(1, maximum_stage + 1)):
        selected = torch.nonzero(
            index.node_stages.eq(stage) & raw_retained
        ).flatten()
        raw_retained[
            index.parent_positions.index_select(0, selected)
        ] = True
    return _realize_refinement_node_mask(graph, raw_retained)


def minimum_refinement_coefficient_row_floor(
    graph: PackedBasisRefinementGraph,
) -> torch.Tensor:
    """Count unavoidable root/mandatory coefficient rows per document."""

    index = graph.index
    retained = _minimum_retained_node_mask(graph)
    node_documents = index.root_spans.document_ids.index_select(
        0,
        index.node_root_span_positions,
    )
    document_count = index.root_spans.document_offsets.shape[0] - 1
    floor = index.node_coefficient_offsets.new_zeros(document_count)
    floor.index_add_(
        0,
        node_documents[retained],
        index.node_coefficient_offsets.diff()[retained],
    )
    return floor


def refinement_log_epsilon_rate_coordinates(
    graph: PackedBasisRefinementGraph,
    row_budgets: torch.Tensor,
) -> PackedRefinementLogEpsilonRateCoordinates:
    """Invert the complete intrinsic epsilon-selection row curve by document.

    Roots and the ancestor closure of mandatory nodes form the unavoidable
    floor.  Every other graph node is an indivisible transition whose cost is
    its number of coefficient rows; connector-only nodes cost zero.  The
    returned threshold represents the largest attainable coefficient-row
    count no greater than the sampled budget, except when the mandatory floor
    itself exceeds that budget.

    Adjacent distinct finite critical values are represented by their
    midpoint.  The no-discretionary-row extreme uses ``nextafter(max, +inf)``
    because epsilon selection is inclusive; the all-finite-rows extreme uses
    the minimum finite critical value itself.  This is only a same-rate
    coordinate.  It does not replace a codec donor's realized support target.
    """

    index = graph.index
    minimum_retained = _minimum_retained_node_mask(graph)
    node_counts = index.node_coefficient_offsets.diff()
    node_documents = index.root_spans.document_ids.index_select(
        0,
        index.node_root_span_positions,
    )
    document_count = row_budgets.shape[0]
    floor = node_counts.new_zeros(document_count)
    floor.index_add_(
        0,
        node_documents[minimum_retained],
        node_counts[minimum_retained],
    )
    discretionary = ~minimum_retained & torch.isfinite(
        graph.critical_log_epsilon
    )
    critical = graph.critical_log_epsilon[discretionary]
    costs = node_counts[discretionary]
    documents = node_documents[discretionary]

    critical_order = torch.argsort(critical, descending=True, stable=True)
    critical_ordered_documents = documents.index_select(0, critical_order)
    document_order = torch.argsort(
        critical_ordered_documents,
        stable=True,
    )
    order = critical_order.index_select(0, document_order)
    ordered_critical = critical.index_select(0, order)
    ordered_costs = costs.index_select(0, order)
    ordered_documents = documents.index_select(0, order)
    ordered_positions = torch.arange(
        ordered_critical.shape[0],
        dtype=torch.int64,
        device=ordered_critical.device,
    )
    previous_positions = (ordered_positions - 1).clamp_min(0)
    level_starts = ordered_positions.eq(0) | ordered_documents.ne(
        ordered_documents.index_select(0, previous_positions)
    ) | ordered_critical.ne(
        ordered_critical.index_select(0, previous_positions)
    )
    level_ids = level_starts.to(torch.int64).cumsum(0) - 1
    level_id_positions = level_ids[level_starts]
    level_cost_storage = torch.zeros_like(ordered_costs)
    level_cost_storage.index_add_(0, level_ids, ordered_costs)
    level_costs = level_cost_storage.index_select(0, level_id_positions)
    level_critical = ordered_critical[level_starts]
    level_documents = ordered_documents[level_starts]

    level_counts = torch.bincount(
        level_documents,
        minlength=document_count,
    )
    level_offsets = exclusive_prefix_offsets(level_counts)
    cumulative_level_costs = level_costs.cumsum(0)
    cumulative_with_origin = torch.cat(
        (cumulative_level_costs.new_zeros(1), cumulative_level_costs)
    )
    document_cost_origins = cumulative_with_origin.index_select(
        0,
        level_offsets[:-1],
    )
    document_level_costs = cumulative_level_costs - (
        document_cost_origins.index_select(0, level_documents)
    )
    achieved_at_levels = document_level_costs + floor.index_select(
        0,
        level_documents,
    )
    feasible_levels = achieved_at_levels <= row_budgets.index_select(
        0,
        level_documents,
    )
    feasible_level_counts = torch.bincount(
        level_documents[feasible_levels],
        minlength=document_count,
    )

    level_count = level_critical.shape[0]
    safe_critical = torch.cat(
        (level_critical, level_critical.new_zeros(1))
    )
    safe_achieved = torch.cat(
        (achieved_at_levels, achieved_at_levels.new_zeros(1))
    )
    has_levels = level_counts > 0
    first_level_positions = torch.where(
        has_levels,
        level_offsets[:-1],
        level_offsets.new_full((document_count,), level_count),
    )
    first_levels = safe_critical.index_select(0, first_level_positions)
    upper_extremes = torch.nextafter(
        first_levels,
        torch.full_like(first_levels, torch.inf),
    )

    level_positions = torch.arange(
        level_count,
        dtype=torch.int64,
        device=level_critical.device,
    )
    last_document_levels = level_positions + 1 == level_offsets.index_select(
        0,
        level_documents + 1,
    )
    next_levels = safe_critical.index_select(
        0,
        (level_positions + 1).clamp_max(level_count),
    )
    threshold_after_level = torch.where(
        last_document_levels,
        level_critical,
        next_levels + (level_critical - next_levels) * 0.5,
    )
    safe_threshold_after_level = torch.cat(
        (
            threshold_after_level,
            threshold_after_level.new_zeros(1),
        )
    )
    selected_level_positions = torch.where(
        feasible_level_counts > 0,
        level_offsets[:-1] + feasible_level_counts - 1,
        level_offsets.new_full((document_count,), level_count),
    )
    sampled = torch.where(
        feasible_level_counts > 0,
        safe_threshold_after_level.index_select(0, selected_level_positions),
        upper_extremes,
    )
    achieved = torch.where(
        feasible_level_counts > 0,
        safe_achieved.index_select(0, selected_level_positions),
        floor,
    )
    total_discretionary_cost = node_counts.new_zeros(document_count)
    total_discretionary_cost.index_add_(
        0,
        level_documents,
        level_costs,
    )
    observed = total_discretionary_cost > 0
    return PackedRefinementLogEpsilonRateCoordinates(
        observed=observed,
        sampled_log_epsilon=torch.where(
            observed,
            sampled,
            torch.zeros_like(sampled),
        ),
        achieved_coefficient_rows=torch.where(
            observed,
            achieved,
            torch.zeros_like(achieved),
        ),
    )


def induced_refinement_graph(
    graph: PackedBasisRefinementGraph,
    selection: BasisRefinementSelection,
) -> PackedBasisRefinementGraph:
    """Restrict the complete forest to the accepted causal frontier."""

    index = reindex_product_refinement(
        graph.index,
        selection.node_positions,
    )
    return PackedBasisRefinementGraph(
        index=index,
        node_mandatory=graph.node_mandatory.index_select(
            0,
            selection.node_positions,
        ),
        critical_log_epsilon=graph.critical_log_epsilon.index_select(
            0,
            selection.node_positions,
        ),
        child_log_priority=graph.child_log_priority.index_select(
            0,
            selection.node_positions,
        ),
    )


def intrinsic_refinement_field(
    graph: PackedBasisRefinementGraph,
) -> PackedBasisGraphField:
    """Expose one transition coordinate for every present CSR edge."""

    child_nodes = graph.index.child_positions
    return PackedBasisGraphField(
        values=graph.critical_log_epsilon.index_select(0, child_nodes)[:, None],
        index=graph.index,
        field_node_positions=child_nodes,
    )


def realized_refinement_field(
    complete: PackedBasisRefinementGraph,
    realized: PackedBasisRefinementGraph,
) -> PackedBasisGraphField:
    """Expose one Boolean ancestor-closure target per present CSR edge."""

    realized_presence_by_original = torch.zeros(
        complete.index.original_node_positions.shape[0],
        dtype=torch.bool,
        device=complete.index.original_node_positions.device,
    )
    realized_presence_by_original.index_fill_(
        0,
        realized.index.original_node_positions,
        True,
    )
    complete_presence = realized_presence_by_original.index_select(
        0,
        complete.index.original_node_positions,
    )
    child_nodes = complete.index.child_positions
    return PackedBasisGraphField(
        values=(
            complete_presence.index_select(0, child_nodes).to(torch.float32)
            * 2.0
            - 1.0
        )[:, None],
        index=complete.index,
        field_node_positions=child_nodes,
    )


__all__ = [
    "PackedRefinementLogEpsilonRateCoordinates",
    "close_refinement_node_mask",
    "critical_refinement_field",
    "edge_parent_positions",
    "induced_refinement_graph",
    "intrinsic_refinement_field",
    "minimum_refinement_coefficient_row_floor",
    "refinement_log_epsilon_rate_coordinates",
    "realized_refinement_field",
    "refinement_graph",
    "select_refinement_nodes_from_coefficient_mask",
    "select_refinement_nodes_from_node_mask",
]
