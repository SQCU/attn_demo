"""Ground-truth sampled-epsilon sparse support publication.

The measured critical field is subtree-monotone, so publication is an O(rows)
scatter/gather operation with no dense logical-domain mask, sort, or per-scale
host loop. Rejection policy operations remain available from this module for
source compatibility, but their implementations live in their own headers.
"""

from typing import NamedTuple

import torch

from .analytic_sparse_haar import PackedSparseHaarCoefficients
from .ztc_rejection import (
    REJECTION_BUDGET_STREAM,
    REJECTION_NO_BUDGET,
    REJECTION_TIEBREAK_SEED_STREAM,
    REJECTION_TIEBREAK_STREAM,
    REJECTION_W_CONCENTRATION_STREAM,
    REJECTION_W_OWN_STREAM,
    REJECTION_W_SIBLING_DEVIATION_STREAM,
    RejectionFamilyConfiguration,
    draw_rejection_operands,
    mix_u64,
    parse_rejection_family,
    rejection_mask_from_logits,
    rejection_score,
    rejection_valid_child_mask,
    uniform_u24,
)
from .ztc_rejection_budget import apply_counted_rejection_budget
from .ztc_topology import (
    parent_critical_edges,
    parent_topology,
    sibling_rejection_scores,
)


class SampledEpsilonPublicationArena(NamedTuple):
    """Caller-owned storage for one sampled subtree publication."""

    values: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    log_critical_epsilon: torch.Tensor
    logical_row_count: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor


class SampledEpsilonPublicationPlan(NamedTuple):
    """One arena's publication decision, ready for storage arrangement.

    ``destinations`` maps every arena row to its stable compacted
    position; dropped rows map to the one-past-the-end sentinel
    ``row_count``, so a caller scattering with ``index_copy_`` needs one
    spare row past the arena's logical extent.  Offsets are the
    recompacted scale-major layout, ``logical_row_count`` is the device
    scalar surviving-row count, and ``document_row_counts`` is the
    per-document count of ADMITTED rows (callers may publish it).
    """

    survive: torch.Tensor
    destinations: torch.Tensor
    successor_masks: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor
    logical_row_count: torch.Tensor
    document_row_counts: torch.Tensor


def allocate_sampled_epsilon_publication_arena(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    scale_capacity: int,
    document_capacity: int,
) -> SampledEpsilonPublicationArena:
    """Allocate the one private padded arena used by every sparse source."""

    device = reference.device
    rows = row_capacity + 1
    return SampledEpsilonPublicationArena(
        values=torch.empty(
            rows,
            reference.shape[1],
            dtype=reference.dtype,
            device=device,
        ),
        document_ids=torch.empty(rows, dtype=torch.int64, device=device),
        scale_ids=torch.empty(rows, dtype=torch.int64, device=device),
        ordinals=torch.empty(rows, dtype=torch.int64, device=device),
        valid_counts=torch.empty(rows, dtype=torch.int32, device=device),
        significant=torch.empty(rows, dtype=torch.bool, device=device),
        successor_masks=torch.empty(rows, dtype=torch.uint8, device=device),
        log_critical_epsilon=torch.empty(
            rows, 4, dtype=torch.float32, device=device
        ),
        logical_row_count=torch.zeros((), dtype=torch.int64, device=device),
        scale_offsets=torch.zeros(
            scale_capacity + 1, dtype=torch.int64, device=device
        ),
        scale_document_offsets=torch.zeros(
            scale_capacity,
            document_capacity + 1,
            dtype=torch.int64,
            device=device,
        ),
    )


def reserve_sampled_epsilon_publication_arena(
    arena: SampledEpsilonPublicationArena,
    reference: torch.Tensor,
    *,
    row_capacity: int,
    scale_capacity: int,
    document_capacity: int,
) -> SampledEpsilonPublicationArena:
    """Return the existing arena or one source-neutral grown replacement."""

    if (
        arena.values.shape[0] >= row_capacity + 1
        and arena.values.shape[1:] == reference.shape[1:]
        and arena.values.dtype == reference.dtype
        and arena.scale_offsets.shape[0] >= scale_capacity + 1
        and arena.scale_document_offsets.shape[0] >= scale_capacity
        and arena.scale_document_offsets.shape[1] >= document_capacity + 1
    ):
        return arena
    return allocate_sampled_epsilon_publication_arena(
        reference,
        row_capacity=max(row_capacity, arena.values.shape[0] - 1),
        scale_capacity=max(scale_capacity, arena.scale_offsets.shape[0] - 1),
        document_capacity=max(
            document_capacity,
            arena.scale_document_offsets.shape[1] - 1,
        ),
    )


def compact_sampled_epsilon_publication(
    publication: PackedSparseHaarCoefficients,
    row_count: int,
) -> PackedSparseHaarCoefficients:
    """Return the sole public zero-copy view of a retired counted carrier."""

    return publication._replace(
        values=publication.values[:row_count],
        document_ids=publication.document_ids[:row_count],
        scale_ids=publication.scale_ids[:row_count],
        ordinals=publication.ordinals[:row_count],
        valid_counts=publication.valid_counts[:row_count],
        significant=publication.significant[:row_count],
        successor_masks=publication.successor_masks[:row_count],
        log_critical_epsilon=publication.log_critical_epsilon[:row_count],
    )


def plan_sampled_epsilon_publication(
    *,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    log_critical_epsilon: torch.Tensor,
    successor_masks: torch.Tensor,
    logical_row_count: torch.Tensor,
    log_relative_epsilon: torch.Tensor,
    minimum_threshold_scale: int,
    document_count: int,
    scale_count: int,
) -> SampledEpsilonPublicationPlan:
    """Publish the ground-truth sampled-epsilon subtree in O(rows).

    This is source presentation, not the learned A/B rejection policy. The
    measured critical field is subtree-monotone, so every row's parent-edge
    comparison is independent and already entails ancestor closure. No scale
    loop, sort, host read, or coefficient-capacity mask participates.
    """

    row_count = scale_ids.shape[0]
    rows = torch.arange(row_count, dtype=torch.int64, device=scale_ids.device)
    live = rows < logical_row_count
    safe_document_ids = torch.where(live, document_ids, 0)
    safe_scale_ids = torch.where(live, scale_ids, scale_count)
    safe_ordinals = torch.where(live, ordinals, 0)
    log_epsilon = log_relative_epsilon.index_select(0, safe_document_ids)
    parent_rows, child_slots = parent_topology(
        safe_scale_ids,
        safe_document_ids,
        safe_ordinals,
        document_count,
    )
    parent_edges = log_critical_epsilon[parent_rows, child_slots]
    survive = live & (
        safe_scale_ids.lt(minimum_threshold_scale)
        | parent_edges.ge(log_epsilon)
    )
    survivors = survive.to(torch.int64)
    inclusive_rows = survivors.cumsum(0)
    destinations = torch.where(
        survive,
        inclusive_rows - 1,
        torch.full_like(inclusive_rows, row_count),
    )
    edge_bits = log_critical_epsilon.ge(log_epsilon[:, None]).to(torch.uint8)
    threshold_masks = (
        edge_bits[:, 0]
        | (edge_bits[:, 1] << 1)
        | (edge_bits[:, 2] << 2)
        | (edge_bits[:, 3] << 3)
    )
    child_is_forced = safe_scale_ids.add(1).lt(minimum_threshold_scale)
    pruned_masks = successor_masks & torch.where(
        child_is_forced,
        torch.full_like(successor_masks, 15),
        threshold_masks,
    )
    counts = torch.zeros(
        scale_count * document_count,
        dtype=torch.int64,
        device=scale_ids.device,
    )
    count_indices = torch.where(
        live,
        safe_scale_ids * document_count + safe_document_ids,
        0,
    )
    counts.scatter_add_(0, count_indices, survivors)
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
        document_row_counts=counts.view(
            scale_count, document_count
        ).sum(0),
    )


def publish_sampled_epsilon_support(
    coefficients: PackedSparseHaarCoefficients,
    arena: SampledEpsilonPublicationArena,
    *,
    row_count: int,
    document_count: int,
    scale_count: int,
    minimum_threshold_scale: int,
) -> PackedSparseHaarCoefficients:
    """Scatter one measured floor tree into its sampled-epsilon subtree."""

    document_ids = coefficients.document_ids[:row_count]
    scale_ids = coefficients.scale_ids[:row_count]
    ordinals = coefficients.ordinals[:row_count]
    edges = coefficients.log_critical_epsilon[:row_count]
    plan = plan_sampled_epsilon_publication(
        document_ids=document_ids,
        scale_ids=scale_ids,
        ordinals=ordinals,
        log_critical_epsilon=edges,
        successor_masks=coefficients.successor_masks[:row_count],
        logical_row_count=coefficients.logical_row_count,
        log_relative_epsilon=coefficients.log_relative_epsilon,
        minimum_threshold_scale=minimum_threshold_scale,
        document_count=document_count,
        scale_count=scale_count,
    )
    destinations = plan.destinations
    arena.values[: row_count + 1].index_copy_(
        0, destinations, coefficients.values[:row_count]
    )
    arena.document_ids[: row_count + 1].index_copy_(
        0, destinations, document_ids
    )
    arena.scale_ids[: row_count + 1].index_copy_(
        0, destinations, scale_ids
    )
    arena.ordinals[: row_count + 1].index_copy_(0, destinations, ordinals)
    arena.valid_counts[: row_count + 1].index_copy_(
        0, destinations, coefficients.valid_counts[:row_count]
    )
    arena.significant[: row_count + 1].index_copy_(
        0, destinations, coefficients.significant[:row_count]
    )
    arena.successor_masks[: row_count + 1].index_copy_(
        0, destinations, plan.successor_masks
    )
    arena.log_critical_epsilon[: row_count + 1].index_copy_(
        0, destinations, edges
    )
    scale_offsets = arena.scale_offsets[: scale_count + 1]
    scale_document_offsets = arena.scale_document_offsets[
        :scale_count, : document_count + 1
    ]
    scale_offsets.copy_(plan.scale_offsets)
    scale_document_offsets.copy_(plan.scale_document_offsets)
    arena.logical_row_count.copy_(plan.logical_row_count)
    return coefficients._replace(
        values=arena.values[:row_count],
        document_ids=arena.document_ids[:row_count],
        scale_ids=arena.scale_ids[:row_count],
        ordinals=arena.ordinals[:row_count],
        valid_counts=arena.valid_counts[:row_count],
        significant=arena.significant[:row_count],
        successor_masks=arena.successor_masks[:row_count],
        log_critical_epsilon=arena.log_critical_epsilon[:row_count],
        logical_row_count=arena.logical_row_count,
        scale_offsets=scale_offsets,
        scale_document_offsets=scale_document_offsets,
    )

__all__ = [
    "REJECTION_BUDGET_STREAM",
    "REJECTION_NO_BUDGET",
    "REJECTION_TIEBREAK_SEED_STREAM",
    "REJECTION_TIEBREAK_STREAM",
    "REJECTION_W_CONCENTRATION_STREAM",
    "REJECTION_W_OWN_STREAM",
    "REJECTION_W_SIBLING_DEVIATION_STREAM",
    "RejectionFamilyConfiguration",
    "SampledEpsilonPublicationArena",
    "SampledEpsilonPublicationPlan",
    "allocate_sampled_epsilon_publication_arena",
    "apply_counted_rejection_budget",
    "compact_sampled_epsilon_publication",
    "draw_rejection_operands",
    "mix_u64",
    "parent_critical_edges",
    "parse_rejection_family",
    "plan_sampled_epsilon_publication",
    "publish_sampled_epsilon_support",
    "reserve_sampled_epsilon_publication_arena",
    "rejection_score",
    "rejection_mask_from_logits",
    "rejection_valid_child_mask",
    "sibling_rejection_scores",
    "uniform_u24",
]
