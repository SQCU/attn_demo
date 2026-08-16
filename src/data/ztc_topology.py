"""Sparse quadtree parent-edge and sibling-score functionals."""

import torch

def parent_topology(
    scale_ids: torch.Tensor,
    document_ids: torch.Tensor,
    ordinals: torch.Tensor,
    document_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Locate each row's parent row and child slot in the sorted arena.

    Rows must be sorted by the composite ``(scale, document, ordinal)``
    key (the scale-major arena invariant) and ancestor-closed, so every
    detail row's parent is present and found by ``searchsorted``.  Scale
    1 shares the root span with scale 0, so its parent ordinal maps 1:1
    through child slot 0.  Scale-0 rows produce an out-of-range key
    whose clamped garbage index is harmless: no publication decision
    consults a scale-0 row's parent.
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
    return parent_rows, child_slots


def parent_critical_edges(
    scale_ids: torch.Tensor,
    document_ids: torch.Tensor,
    ordinals: torch.Tensor,
    log_critical_epsilon: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    """Gather each row's parent's measured critical edge for its child slot."""

    parent_rows, child_slots = parent_topology(
        scale_ids, document_ids, ordinals, document_count
    )
    return log_critical_epsilon[parent_rows, child_slots]


def sibling_rejection_scores(
    log_critical_epsilon: torch.Tensor,
    successor_masks: torch.Tensor,
    log_sampled_epsilon: torch.Tensor,
    w_own: torch.Tensor,
    w_sibling_deviation: torch.Tensor,
    w_concentration: torch.Tensor,
) -> torch.Tensor:
    """Per-edge linear scores of the rejection family, one [rows, 4] map.

    All operands are pre-gathered per row (``log_sampled_epsilon`` and
    the three weights are ``[rows]``).  Valid child slots come from the
    floor successor mask; the mean and mean-absolute-deviation reduce
    over valid slots only (empty rows clamp the count to one so leaf
    rows stay finite -- their scores are never consulted).  Scores at
    invalid slots may be arbitrary: no child row exists there, so
    nothing ever gathers them.
    """

    device = log_critical_epsilon.device
    slot_weights = torch.tensor(
        (1, 2, 4, 8), dtype=torch.uint8, device=device
    )
    valid = successor_masks[:, None].bitwise_and(slot_weights[None, :]).ne(0)
    counts = valid.sum(1).clamp_min(1).to(log_critical_epsilon.dtype)
    zero = torch.zeros(
        (), dtype=log_critical_epsilon.dtype, device=device
    )
    mean = torch.where(valid, log_critical_epsilon, zero).sum(1) / counts
    deviation = log_critical_epsilon - mean[:, None]
    dispersion = torch.where(valid, deviation.abs(), zero).sum(1) / counts
    return (
        w_own[:, None]
        * (log_critical_epsilon - log_sampled_epsilon[:, None])
        + w_sibling_deviation[:, None] * deviation
        + w_concentration[:, None] * dispersion[:, None]
    )



__all__ = [
    "parent_critical_edges",
    "parent_topology",
    "sibling_rejection_scores",
]
