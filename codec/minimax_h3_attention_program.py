"""Construction-owned compact operands for sparse H3 attention."""

from __future__ import annotations

from typing import NamedTuple

import torch

from src.dnn.modules.minimax_h3_sparse_attention import (
    H3AttentionReferentCarrier,
    H3IndexerOperands,
    H3SparseAttentionOperands,
)


class H3LocalAttentionReferents(NamedTuple):
    """Padded local referents and their logical per-query counts."""

    indices: torch.Tensor
    counts: torch.Tensor


def construct_h3_sparse_attention_operands(
    rotary: tuple[torch.Tensor, torch.Tensor],
    indexer_features: torch.Tensor,
    indexer_positions: torch.Tensor,
    indexer_candidate_bounds: torch.Tensor,
    retained_fraction: torch.Tensor,
    local_referents: H3LocalAttentionReferents,
    routed_capacity: int,
) -> H3SparseAttentionOperands:
    """Allocate one bounded sparse-stage local-plus-routed carrier.

    The dense-score teacher endpoint is a separately scheduled implicit
    compute product whose measured producer emits a compact top-p witness
    relation.  It is never represented by ``S x S`` evaluator metadata.  This
    constructor owns only the routed/student referents of a bounded sparse
    stage.
    """

    local_indices = local_referents.indices.to(torch.int32)
    local_counts = local_referents.counts.to(torch.int32)
    selected_indices = torch.full(
        (*local_indices.shape[:-1], local_indices.shape[-1] + routed_capacity),
        -1,
        dtype=torch.int32,
        device=local_indices.device,
    )
    selected_indices[..., : local_indices.shape[-1]].copy_(local_indices)
    selected_counts = local_counts.clone()
    selected_logit_bias = torch.zeros_like(
        selected_indices,
        dtype=torch.float32,
    )
    return H3SparseAttentionOperands(
        rotary,
        H3AttentionReferentCarrier(
            local_indices,
            local_counts,
            selected_indices,
            selected_counts,
            selected_logit_bias,
        ),
        H3IndexerOperands(
            indexer_features,
            retained_fraction,
            indexer_positions,
            indexer_candidate_bounds,
        ),
    )


__all__ = [
    "H3LocalAttentionReferents",
    "construct_h3_sparse_attention_operands",
]
