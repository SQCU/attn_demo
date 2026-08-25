"""Morton refinement products shared by sortable task-basis relations."""

from __future__ import annotations

import torch

from .basis_rows import PackedBasisRefinementGraph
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


def child_logit_tail_selection(
    document_ids: torch.Tensor,
    leaf_codes: torch.Tensor,
    leaf_depths: torch.Tensor,
    logits: torch.Tensor,
    tail_mass: float,
) -> torch.Tensor:
    """Retain child decisions whose sibling-normalized mass clears the tail."""

    parent_relation = torch.stack(
        (
            document_ids,
            leaf_depths - 1,
            torch.bitwise_right_shift(leaf_codes, 1),
        ),
        dim=1,
    )
    _, groups = torch.unique(parent_relation, dim=0, return_inverse=True)
    group_count = int(groups.max().to("cpu")) + 1
    maxima = torch.full(
        (group_count,),
        -torch.inf,
        dtype=logits.dtype,
        device=logits.device,
    )
    maxima.scatter_reduce_(0, groups, logits, reduce="amax", include_self=True)
    mass = torch.exp(logits - maxima[groups])
    totals = torch.zeros_like(maxima).index_add(0, groups, mass)
    return mass / totals[groups] >= tail_mass


def realized_refinement_graph(
    *,
    document_ids: torch.Tensor,
    leaf_codes: torch.Tensor,
    leaf_depths: torch.Tensor,
    leaf_log_epsilon: torch.Tensor,
    document_count: int,
) -> PackedBasisRefinementGraph:
    """Materialize only ancestors of retained atomic coefficient leaves."""

    maximum_depth = int(leaf_depths.max().to("cpu"))
    levels = torch.arange(
        maximum_depth + 1,
        dtype=torch.int64,
        device=leaf_codes.device,
    )
    live = levels[None, :] <= leaf_depths[:, None]
    occurrence_depths = levels[None, :].expand_as(live)[live]
    occurrence_documents = document_ids[:, None].expand_as(live)[live]
    occurrence_leaf_codes = leaf_codes[:, None].expand_as(live)[live]
    occurrence_leaf_depths = leaf_depths[:, None].expand_as(live)[live]
    occurrence_codes = torch.bitwise_right_shift(
        occurrence_leaf_codes,
        occurrence_leaf_depths - occurrence_depths,
    )
    nodes, inverse = torch.unique(
        torch.stack(
            (
                occurrence_documents,
                occurrence_depths,
                occurrence_codes,
            ),
            dim=1,
        ),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    node_documents = nodes[:, 0]
    node_depths = nodes[:, 1]
    node_codes = nodes[:, 2]
    node_count = nodes.shape[0]
    occurrence_offsets = exclusive_prefix_offsets(leaf_depths + 1)
    leaf_occurrences = occurrence_offsets[1:] - 1
    leaf_positions = inverse[leaf_occurrences]
    nonroot = occurrence_depths > 0
    child_positions = inverse[nonroot]
    parent_occurrences = torch.nonzero(nonroot).flatten() - 1
    parent_positions = torch.full(
        (node_count,),
        -1,
        dtype=torch.int64,
        device=leaf_codes.device,
    )
    parent_positions.index_copy_(
        0,
        child_positions,
        inverse[parent_occurrences],
    )
    occurrence_parent_positions = inverse[parent_occurrences]
    child_slots = torch.bitwise_and(occurrence_codes[nonroot], 1)
    child_zero = torch.bincount(
        occurrence_parent_positions[child_slots == 0],
        minlength=node_count,
    ).gt(0)
    child_one = torch.bincount(
        occurrence_parent_positions[child_slots == 1],
        minlength=node_count,
    ).gt(0)
    successor_masks = child_zero.to(torch.int64) + 2 * child_one.to(torch.int64)
    occurrence_epsilon = leaf_log_epsilon[:, None].expand_as(live)[live]
    node_epsilon = torch.full(
        (node_count,),
        -torch.inf,
        dtype=leaf_log_epsilon.dtype,
        device=leaf_log_epsilon.device,
    )
    node_epsilon.scatter_reduce_(
        0,
        inverse,
        occurrence_epsilon,
        reduce="amax",
        include_self=True,
    )
    return PackedBasisRefinementGraph(
        node_codes=node_codes,
        node_depths=node_depths,
        node_document_ids=node_documents,
        node_document_offsets=exclusive_prefix_offsets(
            torch.bincount(node_documents, minlength=document_count)
        ),
        parent_positions=parent_positions,
        successor_masks=successor_masks,
        leaf_node_positions=leaf_positions,
        leaf_codes=leaf_codes,
        leaf_depths=leaf_depths,
        critical_log_epsilon=node_epsilon,
    )


__all__ = [
    "child_logit_tail_selection",
    "morton_prefix_codes",
    "realized_refinement_graph",
    "signed_frequency_ordinals",
]
