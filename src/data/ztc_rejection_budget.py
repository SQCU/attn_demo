"""Exact counted scatter/gather caps for sampled rejection routes."""

from __future__ import annotations

import torch


def apply_counted_rejection_budget(
    *,
    selected_masks: torch.Tensor,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    logical_row_count: torch.Tensor,
    budgets: torch.Tensor,
    tiebreak_seeds: torch.Tensor,
    candidate_counts: torch.Tensor,
    scale_document_row_counts: torch.Tensor,
    scale_document_prefix: torch.Tensor,
    scale_count: int,
    budget_minimum_scale: int,
) -> None:
    """Apply one exact external row cap to every document.

    The carrier is already ordered by ``(scale, document, Morton ordinal)``.
    Each selected successor is one retained child row. Per-scale/document
    counts provide its coarse-to-fine global document rank without sorting or
    enumerating rejected coefficient addresses.
    """

    row_capacity = selected_masks.shape[0]
    document_capacity = budgets.shape[0]
    rows = torch.arange(
        row_capacity,
        dtype=torch.int64,
        device=selected_masks.device,
    )
    live_rows = rows < logical_row_count
    absolute_rows = rows.clamp_max(document_ids.shape[0] - 1)
    documents = document_ids.index_select(0, absolute_rows)
    scales = scale_ids.index_select(0, absolute_rows)
    documents = torch.where(live_rows, documents, torch.zeros_like(documents))
    scales = torch.where(live_rows, scales, torch.zeros_like(scales))

    child_slots = torch.arange(
        4,
        dtype=torch.int64,
        device=selected_masks.device,
    )
    selected = (
        selected_masks.to(torch.int64)[:, None] >> child_slots[None, :]
    ).bitwise_and_(1).to(torch.bool)
    selected.bitwise_and_(live_rows[:, None])

    parent_groups = (
        scales[:, None] * document_capacity + documents[:, None]
    ).expand(-1, 4).reshape(-1)
    flat_selected = selected.reshape(-1)
    flat_selected_i64 = flat_selected.to(torch.int64)

    candidate_counts.zero_()
    candidate_counts.scatter_add_(
        0,
        parent_groups,
        flat_selected.to(candidate_counts.dtype),
    )

    inclusive = flat_selected_i64.cumsum(0)
    previous_groups = torch.roll(parent_groups, 1)
    boundaries = parent_groups.ne(previous_groups)
    boundaries.bitwise_or_(
        torch.arange(
            parent_groups.shape[0],
            dtype=torch.int64,
            device=parent_groups.device,
        ).eq(0)
    )
    prefix_before = inclusive - flat_selected_i64
    segment_bases = torch.where(
        boundaries,
        prefix_before,
        torch.zeros_like(prefix_before),
    ).cummax(0).values
    ranks = inclusive - segment_bases - 1

    flat_documents = documents[:, None].expand(-1, 4).reshape(-1)
    flat_scales = scales[:, None].expand(-1, 4).reshape(-1)
    totals = candidate_counts.index_select(0, parent_groups).to(torch.int64)
    safe_totals = totals.clamp_min(1)
    seeds = tiebreak_seeds.index_select(0, flat_documents)
    rotations = torch.remainder(seeds ^ (flat_scales + 1), safe_totals)
    rotated_ranks = torch.remainder(ranks - rotations, safe_totals)
    row_counts = scale_document_row_counts[: scale_count * document_capacity]
    row_prefix = scale_document_prefix[: scale_count * document_capacity]
    torch.cumsum(
        row_counts.view(scale_count, document_capacity),
        dim=0,
        out=row_prefix.view(scale_count, document_capacity),
    )
    prior_rows = row_prefix.index_select(0, parent_groups)
    global_ranks = prior_rows + rotated_ranks
    caps = budgets.index_select(0, flat_documents)
    uncapped = caps.lt(0) | (flat_scales + 1 < budget_minimum_scale)
    kept = flat_selected & (
        uncapped | global_ranks.lt(caps.clamp_min(0))
    )

    packed = (
        kept.reshape(row_capacity, 4).to(torch.int64)
        << child_slots[None, :]
    ).sum(1).to(selected_masks.dtype)
    selected_masks.copy_(packed)


__all__ = ["apply_counted_rejection_budget"]
