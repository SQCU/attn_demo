"""Device kernels and caller-owned arenas for coefficient rejection.

The measured critical field is subtree-monotone, so publication is an O(rows)
scatter/gather operation with no dense logical-domain mask, sort, or per-scale
host loop.  The public higher-order composition is owned by
``sparse_coefficient_rejection``; this file contains its device leaf only.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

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
    survive: torch.Tensor
    destinations: torch.Tensor
    pruned_successor_masks: torch.Tensor
    scale_document_counts: torch.Tensor
    scale_document_prefix: torch.Tensor


@triton.jit
def _key_precedes(
    candidate_scale,
    candidate_document,
    candidate_ordinal,
    scale,
    document,
    ordinal,
):
    return (
        (candidate_scale < scale)
        | (
            (candidate_scale == scale)
            & (candidate_document < document)
        )
        | (
            (candidate_scale == scale)
            & (candidate_document == document)
            & (candidate_ordinal < ordinal)
        )
    )


@triton.jit(
    do_not_specialize=[
        "row_capacity",
        "documents",
        "minimum_threshold_scale",
    ],
    do_not_specialize_on_alignment=["row_capacity"],
)
def _plan_sampled_epsilon_rows_kernel(
    document_ids,
    scale_ids,
    ordinals,
    log_critical_epsilon,
    successor_masks,
    logical_row_count,
    log_relative_epsilon,
    survive,
    pruned_successor_masks,
    scale_document_counts,
    row_capacity,
    documents,
    minimum_threshold_scale,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    logical = tl.minimum(tl.load(logical_row_count), row_capacity)
    live = row < logical
    document = tl.load(document_ids + row, mask=live, other=0)
    scale = tl.load(scale_ids + row, mask=live, other=0)
    ordinal = tl.load(ordinals + row, mask=live, other=0)
    log_epsilon = tl.load(
        log_relative_epsilon + document, mask=live, other=0.0
    )

    parent_scale = scale - 1
    parent_ordinal = tl.where(scale == 1, ordinal, ordinal >> 2)
    child_slot = tl.where(scale == 1, 0, ordinal & 3)
    low = tl.zeros(row.shape, tl.int64)
    high = tl.where(live & (scale > 0), logical, 0)
    searching = low < high
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        candidate_scale = tl.load(
            scale_ids + middle, mask=searching, other=0
        )
        candidate_document = tl.load(
            document_ids + middle, mask=searching, other=0
        )
        candidate_ordinal = tl.load(
            ordinals + middle, mask=searching, other=0
        )
        precedes = _key_precedes(
            candidate_scale,
            candidate_document,
            candidate_ordinal,
            parent_scale,
            document,
            parent_ordinal,
        )
        low = tl.where(searching & precedes, middle + 1, low)
        high = tl.where(searching & ~precedes, middle, high)
        searching = low < high

    found = live & (scale > 0) & (low < logical)
    found &= tl.load(scale_ids + low, mask=found, other=-1) == parent_scale
    found &= tl.load(document_ids + low, mask=found, other=-1) == document
    found &= tl.load(ordinals + low, mask=found, other=-1) == parent_ordinal
    parent_edge = tl.load(
        log_critical_epsilon + low * 4 + child_slot,
        mask=found,
        other=-float("inf"),
    )
    selected = live & (
        (scale < minimum_threshold_scale)
        | (found & (parent_edge >= log_epsilon))
    )
    tl.store(survive + row, selected.to(tl.int64), mask=row < row_capacity)

    source_mask = tl.load(successor_masks + row, mask=live, other=0).to(
        tl.int32
    )
    threshold_mask = tl.zeros(row.shape, tl.int32)
    for slot in range(4):
        edge = tl.load(
            log_critical_epsilon + row * 4 + slot,
            mask=live,
            other=-float("inf"),
        )
        threshold_mask |= (edge >= log_epsilon).to(tl.int32) << slot
    forced_children = scale + 1 < minimum_threshold_scale
    output_mask = source_mask & tl.where(
        forced_children, tl.full(row.shape, 15, tl.int32), threshold_mask
    )
    tl.store(
        pruned_successor_masks + row,
        tl.where(live, output_mask, 0).to(tl.uint8),
        mask=row < row_capacity,
    )
    tl.atomic_add(
        scale_document_counts + scale * documents + document,
        1,
        mask=selected,
    )


@triton.jit(
    do_not_specialize=["documents", "scales"],
    do_not_specialize_on_alignment=["documents", "scales"],
)
def _publish_sampled_epsilon_offsets_kernel(
    counts,
    inclusive_prefix,
    scale_offsets,
    scale_document_offsets,
    output_logical_row_count,
    documents,
    scales,
    document_stride,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    terminal = documents * scales
    live = index < terminal
    scale = index // documents
    document = index - scale * documents
    inclusive = tl.load(inclusive_prefix + index, mask=live, other=0)
    count = tl.load(counts + index, mask=live, other=0)
    exclusive = inclusive - count
    output = scale * document_stride + document
    tl.store(scale_document_offsets + output, exclusive, mask=live)
    tl.store(
        scale_document_offsets + output + 1,
        inclusive,
        mask=live & (document + 1 == documents),
    )
    tl.store(scale_offsets + scale, exclusive, mask=live & (document == 0))
    tl.store(
        scale_offsets + scales + (index - index),
        inclusive,
        mask=live & (index + 1 == terminal),
    )
    tl.store(
        output_logical_row_count + (index - index),
        inclusive,
        mask=live & (index + 1 == terminal),
    )


@triton.jit(
    do_not_specialize=["row_capacity", "documents", "scale_count"],
    do_not_specialize_on_alignment=["row_capacity"],
)
def _apply_budgeted_survival_kernel(
    document_ids,
    scale_ids,
    ordinals,
    selected_successor_masks,
    logical_row_count,
    survive,
    scale_document_counts,
    row_capacity,
    documents,
    scale_count,
    budget_minimum_scale,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    logical = tl.minimum(tl.load(logical_row_count), row_capacity)
    live = row < logical
    document = tl.load(document_ids + row, mask=live, other=0)
    scale = tl.load(scale_ids + row, mask=live, other=0)
    ordinal = tl.load(ordinals + row, mask=live, other=0)
    was_selected = tl.load(survive + row, mask=live, other=0) != 0

    parent_scale = scale - 1
    parent_ordinal = tl.where(scale == 1, ordinal, ordinal >> 2)
    child_slot = tl.where(scale == 1, 0, ordinal & 3)
    low = tl.zeros(row.shape, tl.int64)
    high = tl.where(live & (scale > 0), logical, 0)
    searching = low < high
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        candidate_scale = tl.load(scale_ids + middle, mask=searching, other=0)
        candidate_document = tl.load(
            document_ids + middle, mask=searching, other=0
        )
        candidate_ordinal = tl.load(ordinals + middle, mask=searching, other=0)
        precedes = _key_precedes(
            candidate_scale,
            candidate_document,
            candidate_ordinal,
            parent_scale,
            document,
            parent_ordinal,
        )
        low = tl.where(searching & precedes, middle + 1, low)
        high = tl.where(searching & ~precedes, middle, high)
        searching = low < high

    found = live & (scale > 0) & (low < logical)
    found &= tl.load(scale_ids + low, mask=found, other=-1) == parent_scale
    found &= tl.load(document_ids + low, mask=found, other=-1) == document
    found &= tl.load(ordinals + low, mask=found, other=-1) == parent_ordinal
    parent_mask = tl.load(
        selected_successor_masks + low, mask=found, other=0
    )
    budget_selected = (
        (scale < budget_minimum_scale)
        | (found & ((parent_mask & (1 << child_slot)) != 0))
    )
    selected = live & was_selected & budget_selected
    tl.store(survive + row, selected.to(tl.int64), mask=row < row_capacity)
    group = scale * documents + document
    tl.atomic_add(
        scale_document_counts + group,
        selected.to(tl.int64),
        mask=live & (scale < scale_count),
    )


@triton.jit(
    do_not_specialize=["row_capacity"],
    do_not_specialize_on_alignment=["row_capacity"],
)
def _publish_sampled_epsilon_rows_kernel(
    source_values,
    source_document_ids,
    source_scale_ids,
    source_ordinals,
    source_valid_counts,
    source_significant,
    source_successor_masks,
    source_log_critical_epsilon,
    source_logical_row_count,
    survive,
    inclusive_destinations,
    output_values,
    output_document_ids,
    output_scale_ids,
    output_ordinals,
    output_valid_counts,
    output_significant,
    output_successor_masks,
    output_log_critical_epsilon,
    row_capacity,
    VALUE_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    thread = tl.arange(0, BLOCK)
    lane = thread & 31
    warp = thread >> 5
    warps = BLOCK // 32
    row = tl.program_id(0) * warps + warp
    stride = tl.num_programs(0) * warps
    logical = tl.minimum(tl.load(source_logical_row_count), row_capacity)
    active = row < logical
    while tl.sum(active.to(tl.int32), axis=0) > 0:
        selected = active & (
            tl.load(survive + row, mask=active, other=0) != 0
        )
        destination = tl.load(
            inclusive_destinations + row, mask=selected, other=1
        ) - 1
        for base in range(0, VALUE_WIDTH, 32):
            column = base + lane
            value_live = selected & (column < VALUE_WIDTH)
            value = tl.load(
                source_values + row * VALUE_WIDTH + column,
                mask=value_live,
                other=0.0,
            )
            tl.store(
                output_values + destination * VALUE_WIDTH + column,
                value,
                mask=value_live,
            )
        edge_live = selected & (lane < 4)
        edge = tl.load(
            source_log_critical_epsilon + row * 4 + lane,
            mask=edge_live,
            other=0.0,
        )
        tl.store(
            output_log_critical_epsilon + destination * 4 + lane,
            edge,
            mask=edge_live,
        )
        scalar_live = selected & (lane == 0)
        tl.store(
            output_document_ids + destination,
            tl.load(source_document_ids + row, mask=scalar_live, other=0),
            mask=scalar_live,
        )
        tl.store(
            output_scale_ids + destination,
            tl.load(source_scale_ids + row, mask=scalar_live, other=0),
            mask=scalar_live,
        )
        tl.store(
            output_ordinals + destination,
            tl.load(source_ordinals + row, mask=scalar_live, other=0),
            mask=scalar_live,
        )
        tl.store(
            output_valid_counts + destination,
            tl.load(source_valid_counts + row, mask=scalar_live, other=0),
            mask=scalar_live,
        )
        tl.store(
            output_significant + destination,
            tl.load(source_significant + row, mask=scalar_live, other=False),
            mask=scalar_live,
        )
        tl.store(
            output_successor_masks + destination,
            tl.load(source_successor_masks + row, mask=scalar_live, other=0),
            mask=scalar_live,
        )
        row += stride
        active = row < logical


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
        survive=torch.empty(rows, dtype=torch.int64, device=device),
        destinations=torch.empty(rows, dtype=torch.int64, device=device),
        pruned_successor_masks=torch.empty(
            rows, dtype=torch.uint8, device=device
        ),
        scale_document_counts=torch.empty(
            scale_capacity * document_capacity,
            dtype=torch.int64,
            device=device,
        ),
        scale_document_prefix=torch.empty(
            scale_capacity * document_capacity,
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
    arena.scale_document_counts[: scale_count * document_count].zero_()
    _plan_sampled_epsilon_rows_kernel[(triton.cdiv(row_count, 256),)](
        document_ids,
        scale_ids,
        ordinals,
        edges,
        coefficients.successor_masks,
        coefficients.logical_row_count,
        coefficients.log_relative_epsilon,
        arena.survive,
        arena.pruned_successor_masks,
        arena.scale_document_counts,
        row_count,
        document_count,
        minimum_threshold_scale,
        BLOCK=256,
    )
    apply_counted_rejection_budget(
        selected_masks=arena.pruned_successor_masks[:row_count],
        document_ids=document_ids,
        scale_ids=scale_ids,
        logical_row_count=coefficients.logical_row_count,
        budgets=coefficients.rejection_budget,
        tiebreak_seeds=coefficients.rejection_tiebreak_seed,
        candidate_counts=arena.destinations[: scale_count * document_count],
        scale_document_row_counts=arena.scale_document_counts,
        scale_document_prefix=arena.scale_document_prefix,
        scale_count=scale_count,
        budget_minimum_scale=coefficients.rejection_budget_minimum_scale,
    )
    arena.scale_document_counts[: scale_count * document_count].zero_()
    _apply_budgeted_survival_kernel[(triton.cdiv(row_count, 256),)](
        document_ids,
        scale_ids,
        ordinals,
        arena.pruned_successor_masks,
        coefficients.logical_row_count,
        arena.survive,
        arena.scale_document_counts,
        row_count,
        document_count,
        scale_count,
        coefficients.rejection_budget_minimum_scale,
        BLOCK=256,
    )
    torch.cumsum(
        arena.survive[:row_count],
        dim=0,
        out=arena.destinations[:row_count],
    )
    group_count = scale_count * document_count
    torch.cumsum(
        arena.scale_document_counts[:group_count],
        dim=0,
        out=arena.scale_document_prefix[:group_count],
    )
    block = 256
    warps = block // 32
    _publish_sampled_epsilon_rows_kernel[(
        min(256, triton.cdiv(row_count, warps)),
    )](
        coefficients.values,
        document_ids,
        scale_ids,
        ordinals,
        coefficients.valid_counts,
        coefficients.significant,
        arena.pruned_successor_masks,
        edges,
        coefficients.logical_row_count,
        arena.survive,
        arena.destinations,
        arena.values,
        arena.document_ids,
        arena.scale_ids,
        arena.ordinals,
        arena.valid_counts,
        arena.significant,
        arena.successor_masks,
        arena.log_critical_epsilon,
        row_count,
        VALUE_WIDTH=coefficients.values.shape[1],
        BLOCK=block,
        num_warps=8,
    )
    _publish_sampled_epsilon_offsets_kernel[(
        triton.cdiv(group_count, 256),
    )](
        arena.scale_document_counts,
        arena.scale_document_prefix,
        arena.scale_offsets,
        arena.scale_document_offsets,
        arena.logical_row_count,
        document_count,
        scale_count,
        arena.scale_document_offsets.shape[1],
        BLOCK=256,
    )
    scale_offsets = arena.scale_offsets[: scale_count + 1]
    scale_document_offsets = arena.scale_document_offsets[
        :scale_count, : document_count + 1
    ]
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
    "allocate_sampled_epsilon_publication_arena",
    "apply_counted_rejection_budget",
    "compact_sampled_epsilon_publication",
    "draw_rejection_operands",
    "mix_u64",
    "parent_critical_edges",
    "parse_rejection_family",
    "publish_sampled_epsilon_support",
    "reserve_sampled_epsilon_publication_arena",
    "rejection_score",
    "rejection_mask_from_logits",
    "rejection_valid_child_mask",
    "sibling_rejection_scores",
    "uniform_u24",
]
