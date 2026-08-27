"""Source-authored refinement forests shared by every task basis.

Morton and binary path codes order nodes whose semantic parent relation has
already been declared by the selected basis. They never manufacture a graph
from a tuple of coefficient coordinates. Orientation, channel, gauge, basis
kind, and other row coordinates remain outside the path.
"""

from __future__ import annotations

import math

import torch

from .basis_rows import PackedBasisGraphField, PackedBasisRefinementGraph
from .source_sampling import exclusive_prefix_offsets


def quadtree_path_codes(
    local_rows: torch.Tensor,
    local_columns: torch.Tensor,
    depths: torch.Tensor,
) -> torch.Tensor:
    """Encode root-relative spatial decisions most-significant first."""

    codes = torch.zeros_like(local_rows)
    maximum_depth = int(
        torch.cat((depths, depths.new_zeros(1))).max().to("cpu")
    )
    for ordinal in range(maximum_depth):
        bit = depths - ordinal - 1
        active = bit >= 0
        row_bit = torch.bitwise_and(
            torch.bitwise_right_shift(local_rows, bit.clamp_min(0)),
            1,
        )
        column_bit = torch.bitwise_and(
            torch.bitwise_right_shift(local_columns, bit.clamp_min(0)),
            1,
        )
        child = row_bit * 2 + column_bit
        codes = torch.where(active, codes * 4 + child, codes)
    return codes


def quadtree_path_coordinates(
    codes: torch.Tensor,
    depths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert root-relative quadtree paths into local row and column."""

    rows = torch.zeros_like(codes)
    columns = torch.zeros_like(codes)
    maximum_depth = int(
        torch.cat((depths, depths.new_zeros(1))).max().to("cpu")
    )
    for ordinal in range(maximum_depth):
        remaining = depths - ordinal - 1
        active = remaining >= 0
        child = torch.remainder(
            torch.bitwise_right_shift(codes, 2 * remaining.clamp_min(0)),
            4,
        )
        rows = torch.where(
            active,
            rows * 2 + torch.div(child, 2, rounding_mode="floor"),
            rows,
        )
        columns = torch.where(
            active,
            columns * 2 + torch.remainder(child, 2),
            columns,
        )
    return rows, columns


def critical_refinement_field(
    own_log_epsilon: torch.Tensor,
    parent_positions: torch.Tensor,
    node_depths: torch.Tensor,
) -> torch.Tensor:
    """Compute each node's maximum descendant significance."""

    critical = own_log_epsilon.clone()
    maximum_depth = int(
        torch.cat((node_depths, node_depths.new_zeros(1))).max().to("cpu")
    )
    for depth in reversed(range(1, maximum_depth + 1)):
        children = torch.nonzero(node_depths.eq(depth)).flatten()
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
    node_tree_ids: torch.Tensor,
    node_codes: torch.Tensor,
    node_depths: torch.Tensor,
    node_arities: torch.Tensor,
    node_mandatory: torch.Tensor,
    node_document_ids: torch.Tensor,
    parent_positions: torch.Tensor,
    child_slots: torch.Tensor,
    own_log_epsilon: torch.Tensor,
    document_count: int,
) -> PackedBasisRefinementGraph:
    """Publish one already-topologically-ordered semantic forest."""

    successor_masks = torch.zeros_like(node_codes)
    children = torch.nonzero(parent_positions >= 0).flatten()
    successor_masks.index_add_(
        0,
        parent_positions.index_select(0, children),
        torch.bitwise_left_shift(
            torch.ones_like(children),
            child_slots.index_select(0, children),
        ),
    )
    return PackedBasisRefinementGraph(
        node_tree_ids=node_tree_ids,
        node_codes=node_codes,
        node_depths=node_depths,
        node_arities=node_arities,
        node_mandatory=node_mandatory,
        node_document_ids=node_document_ids,
        node_document_offsets=exclusive_prefix_offsets(
            torch.bincount(node_document_ids, minlength=document_count)
        ),
        parent_positions=parent_positions,
        child_slots=child_slots,
        successor_masks=successor_masks,
        coefficient_node_positions=torch.arange(
            node_codes.shape[0],
            dtype=torch.int64,
            device=node_codes.device,
        ),
        critical_log_epsilon=critical_refinement_field(
            own_log_epsilon,
            parent_positions,
            node_depths,
        ),
    )


def select_refinement_nodes(
    graph: PackedBasisRefinementGraph,
    *,
    critical_epsilon: float,
    child_logit_tail_mass: float,
) -> torch.Tensor:
    """Apply epsilon and sibling-tail rejection on the declared edges."""

    node_count = graph.node_codes.shape[0]
    roots = graph.parent_positions < 0
    children = torch.nonzero(~roots).flatten()
    parents = graph.parent_positions.index_select(0, children)
    child_logits = graph.critical_log_epsilon.index_select(0, children)
    parent_maximum = torch.full(
        (node_count,),
        -torch.inf,
        dtype=child_logits.dtype,
        device=child_logits.device,
    ).scatter_reduce(
        0,
        parents,
        child_logits,
        reduce="amax",
        include_self=True,
    )
    exponentials = torch.exp(
        child_logits - parent_maximum.index_select(0, parents)
    )
    parent_mass = torch.zeros_like(parent_maximum).index_add(
        0,
        parents,
        exponentials,
    )
    probability = exponentials / parent_mass.index_select(0, parents).clamp_min(
        torch.finfo(exponentials.dtype).tiny
    )
    retained = graph.node_mandatory.clone()
    retained[roots] |= (
        graph.critical_log_epsilon[roots] >= math.log(critical_epsilon)
    )
    retained[children] = (
        child_logits >= math.log(critical_epsilon)
    ) & (probability >= child_logit_tail_mass)
    maximum_depth = int(
        torch.cat((graph.node_depths, graph.node_depths.new_zeros(1)))
        .max()
        .to("cpu")
    )
    for depth in range(1, maximum_depth + 1):
        level = torch.nonzero(graph.node_depths.eq(depth)).flatten()
        retained[level] &= retained.index_select(
            0,
            graph.parent_positions.index_select(0, level),
        )
    return torch.nonzero(retained).flatten()


def induced_refinement_graph(
    graph: PackedBasisRefinementGraph,
    selected_positions: torch.Tensor,
) -> PackedBasisRefinementGraph:
    """Restrict an ancestor-closed forest to its selected nodes."""

    old_to_new = torch.full(
        (graph.node_codes.shape[0],),
        -1,
        dtype=torch.int64,
        device=graph.node_codes.device,
    )
    old_to_new.index_copy_(
        0,
        selected_positions,
        torch.arange(selected_positions.shape[0], device=graph.node_codes.device),
    )
    old_parents = graph.parent_positions.index_select(0, selected_positions)
    parents = torch.where(
        old_parents >= 0,
        old_to_new.index_select(0, old_parents.clamp_min(0)),
        old_parents,
    )
    child_slots = graph.child_slots.index_select(0, selected_positions)
    successor_masks = torch.zeros_like(selected_positions)
    children = torch.nonzero(parents >= 0).flatten()
    successor_masks.index_add_(
        0,
        parents.index_select(0, children),
        torch.bitwise_left_shift(
            torch.ones_like(children),
            child_slots.index_select(0, children),
        ),
    )
    documents = graph.node_document_ids.index_select(0, selected_positions)
    document_count = graph.node_document_offsets.shape[0] - 1
    return PackedBasisRefinementGraph(
        node_tree_ids=graph.node_tree_ids.index_select(0, selected_positions),
        node_codes=graph.node_codes.index_select(0, selected_positions),
        node_depths=graph.node_depths.index_select(0, selected_positions),
        node_arities=graph.node_arities.index_select(0, selected_positions),
        node_mandatory=graph.node_mandatory.index_select(0, selected_positions),
        node_document_ids=documents,
        node_document_offsets=exclusive_prefix_offsets(
            torch.bincount(documents, minlength=document_count)
        ),
        parent_positions=parents,
        child_slots=child_slots,
        successor_masks=successor_masks,
        coefficient_node_positions=torch.arange(
            selected_positions.shape[0],
            dtype=torch.int64,
            device=selected_positions.device,
        ),
        critical_log_epsilon=graph.critical_log_epsilon.index_select(
            0,
            selected_positions,
        ),
    )


def intrinsic_refinement_field(
    graph: PackedBasisRefinementGraph,
) -> PackedBasisGraphField:
    """Expose the complete critical-epsilon field without a censoring floor."""

    return PackedBasisGraphField(
        values=graph.critical_log_epsilon[:, None],
        node_tree_ids=graph.node_tree_ids,
        node_codes=graph.node_codes,
        node_depths=graph.node_depths,
        node_arities=graph.node_arities,
        node_document_ids=graph.node_document_ids,
        node_document_offsets=graph.node_document_offsets,
    )


def realized_refinement_field(
    complete: PackedBasisRefinementGraph,
    realized: PackedBasisRefinementGraph,
) -> PackedBasisGraphField:
    """Enumerate every root decision and child decision of one realization."""

    maximum_arity = int(
        torch.cat((realized.node_arities, realized.node_arities.new_zeros(1)))
        .max()
        .to("cpu")
    )
    complete_roots = torch.nonzero(complete.parent_positions < 0).flatten()
    realized_roots = torch.nonzero(realized.parent_positions < 0).flatten()
    complete_root_keys = torch.stack(
        (
            complete.node_document_ids.index_select(0, complete_roots),
            complete.node_tree_ids.index_select(0, complete_roots),
            complete.node_depths.index_select(0, complete_roots),
            complete.node_codes.index_select(0, complete_roots),
        ),
        dim=1,
    )
    realized_root_keys = torch.stack(
        (
            realized.node_document_ids.index_select(0, realized_roots),
            realized.node_tree_ids.index_select(0, realized_roots),
            realized.node_depths.index_select(0, realized_roots),
            realized.node_codes.index_select(0, realized_roots),
        ),
        dim=1,
    )
    combined_keys = torch.cat((realized_root_keys, complete_root_keys))
    _, groups = torch.unique(
        combined_keys,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    realized_groups = groups[: realized_root_keys.shape[0]]
    complete_groups = groups[realized_root_keys.shape[0] :]
    group_count = int(
        torch.cat((groups, groups.new_zeros(1))).max().to("cpu")
    ) + 1
    root_presence = torch.zeros(
        group_count,
        dtype=torch.int64,
        device=groups.device,
    ).index_add(
        0,
        realized_groups,
        torch.ones_like(realized_groups),
    ).index_select(0, complete_groups).gt(0)
    parents = torch.nonzero(realized.node_arities > 0).flatten()
    slots = torch.arange(
        maximum_arity,
        dtype=torch.int64,
        device=realized.node_codes.device,
    )
    live = slots[None, :] < realized.node_arities.index_select(0, parents)[:, None]
    candidate_parents = parents[:, None].expand(-1, maximum_arity)[live]
    candidate_slots = slots[None, :].expand(parents.shape[0], -1)[live]
    parent_arities = realized.node_arities.index_select(0, candidate_parents)
    child_tree_ids = realized.node_tree_ids.index_select(0, candidate_parents)
    child_codes = (
        realized.node_codes.index_select(0, candidate_parents) * parent_arities
        + candidate_slots
    )
    child_depths = realized.node_depths.index_select(0, candidate_parents) + 1
    child_documents = realized.node_document_ids.index_select(0, candidate_parents)
    child_labels = torch.bitwise_and(
        torch.bitwise_right_shift(
            realized.successor_masks.index_select(0, candidate_parents),
            candidate_slots,
        ),
        1,
    )
    tree_ids = torch.cat(
        (
            complete.node_tree_ids.index_select(0, complete_roots),
            child_tree_ids,
        )
    )
    codes = torch.cat(
        (complete.node_codes.index_select(0, complete_roots), child_codes)
    )
    depths = torch.cat(
        (complete.node_depths.index_select(0, complete_roots), child_depths)
    )
    arities = torch.cat(
        (complete.node_arities.index_select(0, complete_roots), parent_arities)
    )
    documents = torch.cat(
        (
            complete.node_document_ids.index_select(0, complete_roots),
            child_documents,
        )
    )
    labels = torch.cat((root_presence.to(torch.int64), child_labels))
    order = torch.argsort(codes, stable=True)
    order = order.index_select(
        0,
        torch.argsort(depths.index_select(0, order), stable=True),
    )
    order = order.index_select(
        0,
        torch.argsort(tree_ids.index_select(0, order), stable=True),
    )
    order = order.index_select(
        0,
        torch.argsort(documents.index_select(0, order), stable=True),
    )
    tree_ids = tree_ids.index_select(0, order)
    codes = codes.index_select(0, order)
    depths = depths.index_select(0, order)
    arities = arities.index_select(0, order)
    documents = documents.index_select(0, order)
    labels = labels.index_select(0, order)
    document_count = complete.node_document_offsets.shape[0] - 1
    return PackedBasisGraphField(
        values=(labels * 2 - 1)[:, None].to(torch.float32),
        node_tree_ids=tree_ids,
        node_codes=codes,
        node_depths=depths,
        node_arities=arities,
        node_document_ids=documents,
        node_document_offsets=exclusive_prefix_offsets(
            torch.bincount(documents, minlength=document_count)
        ),
    )


__all__ = [
    "critical_refinement_field",
    "induced_refinement_graph",
    "intrinsic_refinement_field",
    "quadtree_path_codes",
    "quadtree_path_coordinates",
    "realized_refinement_field",
    "refinement_graph",
    "select_refinement_nodes",
]
