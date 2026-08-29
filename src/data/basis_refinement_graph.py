"""Causal epsilon-ZTC reduction over one occupied product-refinement forest.

The source supplies explicit root spans, product paths, present CSR edges, and
coefficient alignment.  This module applies document-local causal ordering,
constructs one target per present edge, and converts every rejected frontier
edge into its precomputed later-stage node intervals before coefficient rows
are read, transferred, embedded, or attended to.

There are no modality cases, scalar path codes, fixed arities, successor
bitmasks, or independent sparsification orderings.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from .basis_rows import (
    BasisRefinementSelection,
    PackedBasisGraphField,
    PackedBasisRefinementGraph,
)
from .product_refinement import (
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
    maximum_stage = int(
        torch.cat((node_stages, node_stages.new_zeros(1))).max().to("cpu")
    )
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


def refinement_graph_with_coefficient_child_log_priority(
    graph: PackedBasisRefinementGraph,
    coefficient_child_log_priority: torch.Tensor,
) -> PackedBasisRefinementGraph:
    """Replace allocation logits from rows already in graph coefficient order."""

    index = graph.index
    own_log_priority = torch.full(
        (index.node_stages.shape[0],),
        -torch.inf,
        dtype=coefficient_child_log_priority.dtype,
        device=coefficient_child_log_priority.device,
    )
    own_log_priority.scatter_reduce_(
        0,
        index.coefficient_node_positions,
        coefficient_child_log_priority,
        reduce="amax",
        include_self=True,
    )
    return PackedBasisRefinementGraph(
        index=index,
        node_mandatory=graph.node_mandatory,
        critical_log_epsilon=graph.critical_log_epsilon,
        child_log_priority=critical_refinement_field(
            own_log_priority,
            index.parent_positions,
            index.node_stages,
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
    maximum_stage = int(
        torch.cat((index.node_stages, index.node_stages.new_zeros(1)))
        .max()
        .to("cpu")
    )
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


def child_commitment_probability(
    graph: PackedBasisRefinementGraph,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-edge parent positions and sibling-softmax commitment shares.

    The share is the softmax over one parent's present children of
    ``child_log_priority``.  This is the single definition of child
    commitment; both the deterministic tail-mass selection and the
    rejection-sampling density fields consume it.
    """

    index = graph.index
    node_count = index.node_stages.shape[0]
    edge_parents = edge_parent_positions(index)
    children = index.child_positions
    child_logits = graph.child_log_priority.index_select(0, children)
    parent_maximum = torch.full(
        (node_count,),
        -torch.inf,
        dtype=child_logits.dtype,
        device=child_logits.device,
    ).scatter_reduce(
        0,
        edge_parents,
        child_logits,
        reduce="amax",
        include_self=True,
    )
    exponentials = torch.exp(
        child_logits - parent_maximum.index_select(0, edge_parents)
    )
    parent_mass = torch.zeros_like(parent_maximum).index_add(
        0,
        edge_parents,
        exponentials,
    )
    probability = exponentials / parent_mass.index_select(
        0,
        edge_parents,
    ).clamp_min(torch.finfo(exponentials.dtype).tiny)
    return edge_parents, probability


def select_refinement_nodes(
    graph: PackedBasisRefinementGraph,
    *,
    critical_epsilon: float,
    child_logit_tail_mass: float,
) -> BasisRefinementSelection:
    """Accept causal edges and suppress rejected descendant intervals."""

    index = graph.index
    children = index.child_positions
    _, probability = child_commitment_probability(graph)

    raw_retained = graph.critical_log_epsilon >= math.log(critical_epsilon)
    raw_retained[children] &= probability >= child_logit_tail_mass
    mandatory_closure = graph.node_mandatory.clone()
    maximum_stage = int(
        torch.cat((index.node_stages, index.node_stages.new_zeros(1)))
        .max()
        .to("cpu")
    )
    for stage in reversed(range(1, maximum_stage + 1)):
        mandatory_nodes = torch.nonzero(
            index.node_stages.eq(stage) & mandatory_closure
        ).flatten()
        mandatory_closure[
            index.parent_positions.index_select(0, mandatory_nodes)
        ] = True
    raw_retained |= mandatory_closure

    return _realize_refinement_node_mask(graph, raw_retained)


def _minimum_retained_node_mask(
    graph: PackedBasisRefinementGraph,
) -> torch.Tensor:
    """Return roots plus the ancestor closure of source-mandatory nodes."""

    index = graph.index
    retained = graph.node_mandatory.clone()
    retained[index.parent_positions < 0] = True
    maximum_stage = int(
        torch.cat((index.node_stages, index.node_stages.new_zeros(1)))
        .max()
        .to("cpu")
    )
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

    Idempotent; every selection rule — deterministic thresholds and
    rejection sampling alike — reaches realization through this one
    closure.
    """

    index = graph.index
    raw_retained = _minimum_retained_node_mask(graph) | retained_nodes
    maximum_stage = int(
        torch.cat((index.node_stages, index.node_stages.new_zeros(1)))
        .max()
        .to("cpu")
    )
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
    maximum_stage = int(
        torch.cat((index.node_stages, index.node_stages.new_zeros(1)))
        .max()
        .to("cpu")
    )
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
    observed_document_parts = []
    sampled_log_epsilon_parts = []
    achieved_row_parts = []
    valid_parts = []

    for document in range(row_budgets.shape[0]):
        document_nodes = node_documents.eq(document)
        floor = node_counts[document_nodes & minimum_retained].sum().reshape(1)
        discretionary = (
            document_nodes
            & ~minimum_retained
            & torch.isfinite(graph.critical_log_epsilon)
        )
        critical = graph.critical_log_epsilon[discretionary]
        costs = node_counts[discretionary]
        finite_levels = torch.unique(critical, sorted=True)
        match finite_levels.shape[0]:
            case 0:
                continue
            case _:
                level_positions = torch.searchsorted(finite_levels, critical)
                level_costs = costs.new_zeros(finite_levels.shape[0])
                level_costs.index_add_(0, level_positions, costs)
                descending_levels = finite_levels.flip(0)
                descending_costs = level_costs.flip(0)
                achieved_candidates = torch.cat(
                    (
                        floor,
                        floor + descending_costs.cumsum(0),
                    )
                )
                upper_extreme = torch.nextafter(
                    descending_levels[:1],
                    torch.full_like(descending_levels[:1], torch.inf),
                )
                interior = descending_levels[1:] + (
                    descending_levels[:-1] - descending_levels[1:]
                ) * 0.5
                threshold_candidates = torch.cat(
                    (
                        upper_extreme,
                        interior,
                        descending_levels[-1:],
                    )
                )
                candidate_positions = torch.arange(
                    achieved_candidates.shape[0],
                    dtype=torch.int64,
                    device=achieved_candidates.device,
                )
                feasible = (
                    achieved_candidates <= row_budgets[document]
                ) | candidate_positions.eq(0)
                attained = torch.where(
                    feasible,
                    achieved_candidates,
                    torch.full_like(achieved_candidates, -1),
                ).max()
                selected_position = torch.where(
                    feasible & achieved_candidates.eq(attained),
                    candidate_positions,
                    torch.full_like(candidate_positions, -1),
                ).max().reshape(1)
                observed_document_parts.append(
                    torch.full_like(selected_position, document)
                )
                sampled_log_epsilon_parts.append(
                    threshold_candidates.index_select(0, selected_position)
                )
                achieved_row_parts.append(
                    achieved_candidates.index_select(0, selected_position)
                )
                valid_parts.append(level_costs.sum().gt(0).reshape(1))

    match observed_document_parts:
        case []:
            return PackedRefinementLogEpsilonRateCoordinates(
                observed=torch.zeros_like(row_budgets, dtype=torch.bool),
                sampled_log_epsilon=graph.critical_log_epsilon.new_zeros(
                    row_budgets.shape
                ),
                achieved_coefficient_rows=row_budgets.new_zeros(
                    row_budgets.shape
                ),
            )
        case _:
            documents = torch.cat(observed_document_parts)
            sampled = torch.cat(sampled_log_epsilon_parts)
            achieved = torch.cat(achieved_row_parts)
            valid = torch.cat(valid_parts)
            observed_documents = documents[valid]
            observed = torch.zeros_like(row_budgets, dtype=torch.bool)
            observed.index_fill_(0, observed_documents, True)
            sampled_by_document = graph.critical_log_epsilon.new_zeros(
                row_budgets.shape
            )
            sampled_by_document.index_copy_(
                0,
                observed_documents,
                sampled[valid],
            )
            achieved_by_document = row_budgets.new_zeros(row_budgets.shape)
            achieved_by_document.index_copy_(
                0,
                observed_documents,
                achieved[valid],
            )
            return PackedRefinementLogEpsilonRateCoordinates(
                observed=observed,
                sampled_log_epsilon=sampled_by_document,
                achieved_coefficient_rows=achieved_by_document,
            )


def select_finest_lattice_nodes_by_coefficient_row_budget(
    graph: PackedBasisRefinementGraph,
    row_budgets: torch.Tensor,
) -> BasisRefinementSelection:
    """Select a prioritized finest-lattice support at swept source rates.

    Each document retains the longest global priority prefix whose indivisible
    coefficient-row cost fits its source-rate ceiling.  Prefix selection makes
    every edge outcome monotone as the ceiling rises.  Connector nodes enter
    only through the final ancestor closure and never consume rate themselves.
    """

    index = graph.index
    node_counts = index.node_coefficient_offsets.diff()
    node_documents = index.root_spans.document_ids.index_select(
        0,
        index.node_root_span_positions,
    )
    selected_nodes = _minimum_retained_node_mask(graph)
    retained_rows = row_budgets.new_zeros(row_budgets.shape[0])
    retained_rows.index_add_(
        0,
        node_documents[selected_nodes],
        node_counts[selected_nodes],
    )

    for document in range(row_budgets.shape[0]):
        candidates = torch.nonzero(
            node_documents.eq(document)
            & node_counts.gt(0)
            & ~selected_nodes
        ).flatten()
        match candidates.shape[0]:
            case 0:
                pass
            case _:
                costs = node_counts.index_select(0, candidates)
                priorities = graph.child_log_priority.index_select(
                    0,
                    candidates,
                )
                order = torch.argsort(
                    priorities - torch.log(costs.to(torch.float32)),
                    descending=True,
                    stable=True,
                )
                ranked_nodes = candidates.index_select(0, order)
                ranked_costs = costs.index_select(0, order)
                remaining = (
                    row_budgets[document] - retained_rows[document]
                ).clamp_min(0)
                accepted = ranked_costs.cumsum(0) <= remaining
                selected_nodes[
                    ranked_nodes[accepted]
                ] = True

    coefficient_retained = selected_nodes.index_select(
        0,
        index.coefficient_node_positions,
    )
    return select_refinement_nodes_from_coefficient_mask(
        graph,
        coefficient_retained,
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
    "child_commitment_probability",
    "close_refinement_node_mask",
    "critical_refinement_field",
    "edge_parent_positions",
    "induced_refinement_graph",
    "intrinsic_refinement_field",
    "minimum_refinement_coefficient_row_floor",
    "refinement_log_epsilon_rate_coordinates",
    "realized_refinement_field",
    "refinement_graph",
    "refinement_graph_with_coefficient_child_log_priority",
    "select_finest_lattice_nodes_by_coefficient_row_budget",
    "select_refinement_nodes_from_coefficient_mask",
    "select_refinement_nodes_from_node_mask",
    "select_refinement_nodes",
]
