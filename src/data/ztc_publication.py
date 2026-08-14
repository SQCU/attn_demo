"""The one home of sparse ZTC coefficient publication semantics.

Owner rule: the survival/closure/mask/packing semantics that decide which
measured coefficient rows a source publishes as model input live in this
module only.  Data sources arrange operands (arenas, streams, storage,
layout) and call these functions; they never re-implement the rules
locally.  Production kernels remain the measurement engine (visited-tree
construction and critical-edge measurement for estimator supervision);
publication decisions do not live there either.

The published model input is always the sampled-epsilon subtree.  Over a
visited ancestor-closed arena measured at the analysis floor, a row
survives at its document's sampled epsilon iff its scale is below
``minimum_embedded_scales`` or its parent's measured critical edge for
its child slot meets the sampled threshold.  Subtree maxima are monotone
toward the root, so the thresholded set is ancestor-closed without a
closure pass.  Successor-mask bits are re-derived by the same edge
comparison (children below the forced scales stay set), ANDed with floor
membership.  Compaction is stable, preserving the arena's scale-major
``(scale, document, ordinal)`` row order, and offsets are recomputed
with one O(S*D) pass.  Surviving rows keep their floor-measured values,
significance flags, and critical edges: only membership, successor
masks, offsets, and the logical row count change.

Every function is pure torch over explicit operands: no configuration
reads, no ambient state, no stream or device management.  Callers invoke
them under their own device/stream scope.
"""

from dataclasses import dataclass

import torch


def parent_critical_edges(
    scale_ids: torch.Tensor,
    document_ids: torch.Tensor,
    ordinals: torch.Tensor,
    log_critical_epsilon: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    """Gather each row's parent's measured critical edge for its child slot.

    Rows must be sorted by the composite ``(scale, document, ordinal)``
    key (the scale-major arena invariant) and ancestor-closed, so every
    detail row's parent is present and found by ``searchsorted``.  Scale
    1 shares the root span with scale 0, so its parent ordinal maps 1:1
    through child slot 0.  Scale-0 rows produce an out-of-range key
    whose clamped garbage gather is harmless: survival never consults
    the parent edge below ``minimum_embedded_scales`` (>= 1).
    """

    row_count = scale_ids.shape[0]
    ordinal_span = ordinals.max() + 1
    row_keys = (
        (scale_ids * document_count + document_ids) * ordinal_span + ordinals
    )
    parent_ordinals = torch.where(
        scale_ids == 1, ordinals, ordinals >> 2
    )
    child_slots = torch.where(
        scale_ids == 1, torch.zeros_like(ordinals), ordinals & 3
    )
    parent_keys = (
        ((scale_ids - 1) * document_count + document_ids) * ordinal_span
        + parent_ordinals
    )
    parent_rows = torch.searchsorted(row_keys, parent_keys).clamp_(
        max=row_count - 1
    )
    return log_critical_epsilon[parent_rows, child_slots]


def sampled_epsilon_survival(
    scale_ids: torch.Tensor,
    parent_edges: torch.Tensor,
    log_sampled_epsilon: torch.Tensor,
    minimum_embedded_scales: int,
) -> torch.Tensor:
    """The publication survival rule.

    A row survives iff its scale is below ``minimum_embedded_scales`` or
    its parent's measured critical edge for its child slot meets the
    row's (per-document, pre-gathered) log sampled relative epsilon.
    """

    return scale_ids.lt(minimum_embedded_scales) | (
        parent_edges.ge(log_sampled_epsilon)
    )


def sampled_epsilon_successor_masks(
    successor_masks: torch.Tensor,
    log_critical_epsilon: torch.Tensor,
    log_sampled_epsilon: torch.Tensor,
    scale_ids: torch.Tensor,
    minimum_embedded_scales: int,
) -> torch.Tensor:
    """Re-derive successor-mask bits at the sampled epsilon.

    A child slot's bit is set iff its measured edge meets the sampled
    epsilon or the child's scale is still below
    ``minimum_embedded_scales``, ANDed with floor membership (the
    measured mask): publication never invents successors the
    measurement did not visit.
    """

    forced_children = (scale_ids + 1).lt(minimum_embedded_scales)
    edge_bits = (
        log_critical_epsilon.ge(log_sampled_epsilon[:, None])
        | forced_children[:, None]
    ).to(torch.uint8)
    return successor_masks & (
        edge_bits[:, 0]
        | (edge_bits[:, 1] << 1)
        | (edge_bits[:, 2] << 2)
        | (edge_bits[:, 3] << 3)
    )


@dataclass(slots=True)
class SampledEpsilonPublicationPlan:
    """One arena's publication decision, ready for storage arrangement.

    ``destinations`` maps every arena row to its stable compacted
    position; dropped rows map to the one-past-the-end sentinel
    ``row_count``, so a caller scattering with ``index_copy_`` needs one
    spare row past the arena's logical extent.  Offsets are the
    recompacted scale-major layout and ``logical_row_count`` is the
    device scalar surviving-row count.
    """

    survive: torch.Tensor
    destinations: torch.Tensor
    successor_masks: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor
    logical_row_count: torch.Tensor


def plan_sampled_epsilon_publication(
    *,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    log_critical_epsilon: torch.Tensor,
    successor_masks: torch.Tensor,
    log_relative_epsilon: torch.Tensor,
    minimum_embedded_scales: int,
    document_count: int,
    scale_count: int,
) -> SampledEpsilonPublicationPlan:
    """Decide one measured arena's sampled-epsilon publication.

    The single entry point both the analytic production arena and the
    frame per-batch arena call: operands are the packed row identities,
    the floor-measured critical edges and successor masks, and the
    per-document log sampled relative epsilon.  Returns the survival
    flags, stable compaction destinations, re-derived successor masks,
    recompacted O(S*D) offsets, and the device logical row count.
    """

    row_count = scale_ids.shape[0]
    log_epsilon = log_relative_epsilon.index_select(0, document_ids)
    parent_edges = parent_critical_edges(
        scale_ids,
        document_ids,
        ordinals,
        log_critical_epsilon,
        document_count,
    )
    survive = sampled_epsilon_survival(
        scale_ids,
        parent_edges,
        log_epsilon,
        minimum_embedded_scales,
    )
    survivors = survive.to(torch.int64)
    inclusive_rows = survivors.cumsum(0)
    destinations = torch.where(
        survive,
        inclusive_rows - 1,
        torch.full_like(inclusive_rows, row_count),
    )
    pruned_masks = sampled_epsilon_successor_masks(
        successor_masks,
        log_critical_epsilon,
        log_epsilon,
        scale_ids,
        minimum_embedded_scales,
    )
    counts = torch.zeros(
        scale_count * document_count,
        dtype=torch.int64,
        device=scale_ids.device,
    )
    counts.scatter_add_(
        0, scale_ids * document_count + document_ids, survivors
    )
    inclusive = counts.cumsum(0).view(scale_count, document_count)
    exclusive = inclusive - counts.view(scale_count, document_count)
    scale_document_offsets = torch.cat(
        (exclusive, inclusive[:, -1:]), dim=1
    )
    scale_offsets = torch.cat(
        (exclusive[:, 0], inclusive[-1:, -1])
    )
    return SampledEpsilonPublicationPlan(
        survive=survive,
        destinations=destinations,
        successor_masks=pruned_masks,
        scale_offsets=scale_offsets,
        scale_document_offsets=scale_document_offsets,
        logical_row_count=inclusive_rows[-1],
    )


__all__ = [
    "SampledEpsilonPublicationPlan",
    "parent_critical_edges",
    "plan_sampled_epsilon_publication",
    "sampled_epsilon_successor_masks",
    "sampled_epsilon_survival",
]
