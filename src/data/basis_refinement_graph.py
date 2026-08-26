"""Morton refinement products shared by sortable task-basis relations."""

from __future__ import annotations

import torch

from .basis_rows import PackedBasisGraphField, PackedBasisRefinementGraph
from .source_sampling import exclusive_prefix_offsets


def signed_frequency_ordinals(frequencies: torch.Tensor) -> torch.Tensor:
    """Map signed DFT coordinates to a nonnegative, reversible ordinal."""

    return torch.where(
        frequencies >= 0,
        frequencies * 2,
        -frequencies * 2 - 1,
    )


def morton_prefix_codes(
    coordinates: torch.Tensor,
    axis_bit_widths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleave the declared coordinate bits into document-local paths.

    Bits are appended low-to-high and axis-left-to-right.  Axes stop
    contributing once their declared width is exhausted, so ``code >> 1``
    removes exactly the last refinement decision rather than a padded bit.
    """

    codes = torch.zeros(
        coordinates.shape[0],
        dtype=torch.int64,
        device=coordinates.device,
    )
    depths = axis_bit_widths.sum(1)
    maximum_width = int(axis_bit_widths.max().to("cpu"))
    for bit in range(maximum_width):
        for axis in range(coordinates.shape[1]):
            active = bit < axis_bit_widths[:, axis]
            digit = torch.bitwise_and(
                torch.bitwise_right_shift(coordinates[:, axis], bit),
                1,
            )
            codes = torch.where(active, codes * 2 + digit, codes)
    return codes, depths


def morton_leaf_coordinates(
    codes: torch.Tensor,
    axis_bit_widths: torch.Tensor,
) -> torch.Tensor:
    """Invert full-depth Morton prefix codes into nonnegative coordinates."""

    coordinates = torch.zeros_like(axis_bit_widths)
    match codes.shape[0]:
        case 0:
            return coordinates
        case _:
            pass
    depths = axis_bit_widths.sum(1)
    path_ordinals = torch.zeros_like(depths)
    maximum_width = int(axis_bit_widths.max().to("cpu"))
    for bit in range(maximum_width):
        for axis in range(axis_bit_widths.shape[1]):
            active = bit < axis_bit_widths[:, axis]
            shifts = depths - path_ordinals - 1
            digits = torch.bitwise_and(
                torch.bitwise_right_shift(codes, shifts.clamp_min(0)),
                1,
            )
            coordinates[:, axis] = torch.where(
                active,
                coordinates[:, axis] + torch.bitwise_left_shift(digits, bit),
                coordinates[:, axis],
            )
            path_ordinals = path_ordinals + active.to(torch.int64)
    return coordinates


def signed_frequency_coordinates(ordinals: torch.Tensor) -> torch.Tensor:
    """Invert ``signed_frequency_ordinals`` without a lookup table."""

    return torch.where(
        torch.remainder(ordinals, 2).eq(0),
        torch.div(ordinals, 2, rounding_mode="floor"),
        -torch.div(ordinals + 1, 2, rounding_mode="floor"),
    )


def child_logit_tail_selection(
    document_ids: torch.Tensor,
    leaf_codes: torch.Tensor,
    leaf_depths: torch.Tensor,
    logits: torch.Tensor,
    tail_mass: float,
) -> torch.Tensor:
    """Reject low-mass sibling subtrees from fine leaves toward the root."""

    retained = torch.ones_like(leaf_codes, dtype=torch.bool)
    maximum_depth = int(
        torch.cat((leaf_depths, leaf_depths.new_zeros(1))).max().to("cpu")
    )
    for depth in range(maximum_depth, 0, -1):
        active_positions = torch.nonzero(
            retained & leaf_depths.ge(depth)
        ).flatten()
        if active_positions.shape[0] == 0:
            continue
        active_documents = document_ids.index_select(0, active_positions)
        active_depths = leaf_depths.index_select(0, active_positions)
        active_codes = torch.bitwise_right_shift(
            leaf_codes.index_select(0, active_positions),
            active_depths - depth,
        )
        nodes, node_inverse = torch.unique(
            torch.stack((active_documents, active_codes), dim=1),
            dim=0,
            sorted=True,
            return_inverse=True,
        )
        node_count = nodes.shape[0]
        active_logits = logits.index_select(0, active_positions)
        node_maxima = torch.full(
            (node_count,),
            -torch.inf,
            dtype=logits.dtype,
            device=logits.device,
        ).scatter_reduce(
            0,
            node_inverse,
            active_logits,
            reduce="amax",
            include_self=True,
        )
        node_mass = torch.zeros_like(node_maxima).index_add(
            0,
            node_inverse,
            torch.exp(active_logits - node_maxima.index_select(0, node_inverse)),
        )
        node_log_mass = node_maxima + torch.log(node_mass)
        _, sibling_groups = torch.unique(
            torch.stack(
                (nodes[:, 0], torch.bitwise_right_shift(nodes[:, 1], 1)),
                dim=1,
            ),
            dim=0,
            sorted=True,
            return_inverse=True,
        )
        sibling_count = int(sibling_groups.max().to("cpu")) + 1
        sibling_maxima = torch.full(
            (sibling_count,),
            -torch.inf,
            dtype=logits.dtype,
            device=logits.device,
        ).scatter_reduce(
            0,
            sibling_groups,
            node_log_mass,
            reduce="amax",
            include_self=True,
        )
        sibling_mass = torch.zeros_like(sibling_maxima).index_add(
            0,
            sibling_groups,
            torch.exp(
                node_log_mass
                - sibling_maxima.index_select(0, sibling_groups)
            ),
        )
        node_probability = torch.exp(
            node_log_mass - sibling_maxima.index_select(0, sibling_groups)
        ) / sibling_mass.index_select(0, sibling_groups)
        retained[active_positions] = retained.index_select(
            0,
            active_positions,
        ) & (node_probability >= tail_mass).index_select(0, node_inverse)
    return retained


def realized_refinement_graph(
    *,
    document_ids: torch.Tensor,
    leaf_codes: torch.Tensor,
    leaf_depths: torch.Tensor,
    leaf_log_epsilon: torch.Tensor,
    document_count: int,
) -> PackedBasisRefinementGraph:
    """Materialize retained ancestors with one bounded level at a time."""

    node_documents_by_level = [document_ids]
    node_depths_by_level = [leaf_depths]
    node_codes_by_level = [leaf_codes]
    node_epsilon_by_level = [leaf_log_epsilon]
    successor_masks_by_level = [torch.zeros_like(leaf_codes)]
    edge_children = [leaf_codes.new_empty(0)]
    edge_parents = [leaf_codes.new_empty(0)]
    current_documents = document_ids
    current_depths = leaf_depths
    current_codes = leaf_codes
    current_epsilon = leaf_log_epsilon
    current_start = 0
    node_count = leaf_codes.shape[0]
    remaining_depth = int(
        torch.cat((leaf_depths, leaf_depths.new_zeros(1))).max().to("cpu")
    )
    while remaining_depth > 0:
        active = current_depths > 0
        active_positions = torch.nonzero(active).flatten()
        parent_relation, parent_inverse = torch.unique(
            torch.stack(
                (
                    current_documents[active],
                    current_depths[active] - 1,
                    torch.bitwise_right_shift(current_codes[active], 1),
                ),
                dim=1,
            ),
            dim=0,
            sorted=True,
            return_inverse=True,
        )
        parent_count = parent_relation.shape[0]
        parent_epsilon = torch.full(
            (parent_count,),
            -torch.inf,
            dtype=leaf_log_epsilon.dtype,
            device=leaf_log_epsilon.device,
        )
        parent_epsilon.scatter_reduce_(
            0,
            parent_inverse,
            current_epsilon[active],
            reduce="amax",
            include_self=True,
        )
        child_slots = torch.bitwise_and(current_codes[active], 1)
        child_zero = torch.bincount(
            parent_inverse[child_slots == 0],
            minlength=parent_count,
        ).gt(0)
        child_one = torch.bincount(
            parent_inverse[child_slots == 1],
            minlength=parent_count,
        ).gt(0)
        successor_masks_by_level.append(
            child_zero.to(torch.int64) + 2 * child_one.to(torch.int64)
        )
        edge_children.append(current_start + active_positions)
        edge_parents.append(node_count + parent_inverse)
        current_start = node_count
        node_count += parent_count
        current_documents = parent_relation[:, 0]
        current_depths = parent_relation[:, 1]
        current_codes = parent_relation[:, 2]
        current_epsilon = parent_epsilon
        node_documents_by_level.append(current_documents)
        node_depths_by_level.append(current_depths)
        node_codes_by_level.append(current_codes)
        node_epsilon_by_level.append(current_epsilon)
        remaining_depth -= 1
    unsorted_documents = torch.cat(node_documents_by_level)
    unsorted_depths = torch.cat(node_depths_by_level)
    unsorted_codes = torch.cat(node_codes_by_level)
    unsorted_epsilon = torch.cat(node_epsilon_by_level)
    unsorted_successors = torch.cat(successor_masks_by_level)
    unsorted_parents = torch.full(
        (node_count,),
        -1,
        dtype=torch.int64,
        device=leaf_codes.device,
    )
    unsorted_parents.index_copy_(
        0,
        torch.cat(edge_children),
        torch.cat(edge_parents),
    )
    order = torch.argsort(unsorted_codes, stable=True)
    order = order[torch.argsort(unsorted_depths[order], stable=True)]
    order = order[torch.argsort(unsorted_documents[order], stable=True)]
    old_to_new = torch.empty_like(order)
    old_to_new[order] = torch.arange(node_count, device=leaf_codes.device)
    ordered_parents = unsorted_parents[order]
    parent_positions = torch.where(
        ordered_parents >= 0,
        old_to_new[ordered_parents.clamp_min(0)],
        ordered_parents,
    )
    node_documents = unsorted_documents[order]
    return PackedBasisRefinementGraph(
        node_codes=unsorted_codes[order],
        node_depths=unsorted_depths[order],
        node_document_ids=node_documents,
        node_document_offsets=exclusive_prefix_offsets(
            torch.bincount(node_documents, minlength=document_count)
        ),
        parent_positions=parent_positions,
        successor_masks=unsorted_successors[order],
        leaf_node_positions=old_to_new[: leaf_codes.shape[0]],
        leaf_codes=leaf_codes,
        leaf_depths=leaf_depths,
        critical_log_epsilon=unsorted_epsilon[order],
    )


def intrinsic_refinement_field(
    graph: PackedBasisRefinementGraph,
) -> PackedBasisGraphField:
    """Expose the intrinsic critical-epsilon field on visited graph nodes."""

    return PackedBasisGraphField(
        values=graph.critical_log_epsilon[:, None],
        node_codes=graph.node_codes,
        node_depths=graph.node_depths,
        node_document_ids=graph.node_document_ids,
        node_document_offsets=graph.node_document_offsets,
    )


def realized_refinement_field(
    graph: PackedBasisRefinementGraph,
) -> PackedBasisGraphField:
    """Enumerate the bounded child relation with literal keep logits.

    Every visited non-leaf node contributes its two possible successors.
    Present children receive ``+1`` and absent siblings receive ``-1``.  This
    is at most twice the visited non-leaf population and never enumerates the
    unused virtual address space.
    """

    document_count = graph.node_document_offsets.shape[0] - 1
    maximum_depths = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=graph.node_codes.device,
    ).scatter_reduce(
        0,
        graph.node_document_ids,
        graph.node_depths,
        reduce="amax",
        include_self=True,
    )
    parents = torch.nonzero(
        graph.node_depths
        < maximum_depths.index_select(0, graph.node_document_ids)
    ).flatten()
    parent_codes = graph.node_codes.index_select(0, parents)
    parent_depths = graph.node_depths.index_select(0, parents)
    parent_documents = graph.node_document_ids.index_select(0, parents)
    child_bits = torch.arange(
        2,
        dtype=torch.int64,
        device=graph.node_codes.device,
    )
    child_codes = (
        parent_codes[:, None] * 2 + child_bits[None, :]
    ).reshape(-1)
    child_depths = (parent_depths[:, None] + 1).expand(-1, 2).reshape(-1)
    child_documents = parent_documents[:, None].expand(-1, 2).reshape(-1)
    nodes = torch.stack(
        (graph.node_document_ids, graph.node_depths, graph.node_codes),
        dim=1,
    )
    candidates = torch.stack(
        (child_documents, child_depths, child_codes),
        dim=1,
    )
    _, inverse = torch.unique(
        torch.cat((nodes, candidates), dim=0),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    group_count = int(
        torch.cat((inverse, inverse.new_zeros(1))).max().to("cpu")
    ) + 1
    present = torch.zeros(
        group_count,
        dtype=torch.int64,
        device=graph.node_codes.device,
    ).scatter_reduce(
        0,
        inverse[: nodes.shape[0]],
        torch.ones(
            nodes.shape[0],
            dtype=torch.int64,
            device=graph.node_codes.device,
        ),
        reduce="amax",
        include_self=True,
    )
    labels = present.index_select(0, inverse[nodes.shape[0] :]) * 2 - 1
    return PackedBasisGraphField(
        values=labels[:, None].to(torch.float32),
        node_codes=child_codes,
        node_depths=child_depths,
        node_document_ids=child_documents,
        node_document_offsets=exclusive_prefix_offsets(
            torch.bincount(child_documents, minlength=document_count)
        ),
    )


__all__ = [
    "child_logit_tail_selection",
    "intrinsic_refinement_field",
    "morton_leaf_coordinates",
    "morton_prefix_codes",
    "realized_refinement_field",
    "realized_refinement_graph",
    "signed_frequency_coordinates",
    "signed_frequency_ordinals",
]
