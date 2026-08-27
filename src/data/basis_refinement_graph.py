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


def _edge_parent_positions(index: ProductRefinementIndex) -> torch.Tensor:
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
) -> PackedBasisRefinementGraph:
    """Publish one document/root-span/stage/Morton ordered forest."""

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
    return PackedBasisRefinementGraph(
        index=ordered_index,
        node_mandatory=mandatory_count > 0,
        critical_log_epsilon=critical_refinement_field(
            own_log_epsilon,
            ordered_index.parent_positions,
            ordered_index.node_stages,
        ),
    )


def select_refinement_nodes(
    graph: PackedBasisRefinementGraph,
    *,
    critical_epsilon: float,
    child_logit_tail_mass: float,
) -> BasisRefinementSelection:
    """Accept causal edges and suppress rejected descendant intervals."""

    index = graph.index
    node_count = index.node_stages.shape[0]
    edge_positions = torch.arange(
        index.child_positions.shape[0],
        dtype=torch.int64,
        device=index.child_positions.device,
    )
    edge_parents = _edge_parent_positions(index)
    children = index.child_positions
    child_logits = graph.critical_log_epsilon.index_select(0, children)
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

    retained = torch.zeros(
        node_count,
        dtype=torch.bool,
        device=index.node_stages.device,
    )
    roots = torch.nonzero(index.parent_positions < 0).flatten()
    # Roots are structural availability records, not candidate edges.  Every
    # root enters the causal frontier; epsilon-ZTC rejection begins at its
    # explicit outgoing CSR edges.
    retained[roots] = True
    suppressed = torch.zeros_like(retained)
    accepted_parts = [edge_positions.new_empty(0)]
    rejected_parts = [edge_positions.new_empty(0)]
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
    "critical_refinement_field",
    "induced_refinement_graph",
    "intrinsic_refinement_field",
    "realized_refinement_field",
    "refinement_graph",
    "select_refinement_nodes",
]
