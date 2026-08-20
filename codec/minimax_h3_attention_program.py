"""Construction-owned geometry and operands for sparse H3 attention."""

from __future__ import annotations

from typing import NamedTuple

import torch

from codec.minimax_h3_attention_compiler import h3_bidirectional_local_mask
from src.dnn.modules.minimax_h3_sparse_attention import (
    H3IndexerOperands,
    H3SparseAttentionOperands,
)


class H3AttentionGeometry(NamedTuple):
    """The sole local-neighborhood and cross-modal support authority."""

    modality_radii: torch.Tensor
    cross_modal_support: torch.Tensor
    mandatory_mask: torch.Tensor


def construct_h3_sparse_attention_operands(
    rotary: tuple[torch.Tensor, torch.Tensor],
    position_ids: torch.Tensor,
    modality_ids: torch.Tensor,
    indexer_features: torch.Tensor,
    indexer_positions: torch.Tensor,
    indexer_candidate_bounds: torch.Tensor,
    retained_fraction: torch.Tensor,
    geometry: H3AttentionGeometry,
) -> H3SparseAttentionOperands:
    """Compile geometry and one homotopy coordinate into runtime operands."""

    local_support = h3_bidirectional_local_mask(
        position_ids,
        modality_ids,
        geometry.modality_radii,
        geometry.cross_modal_support,
        geometry.mandatory_mask,
    )
    return H3SparseAttentionOperands(
        rotary,
        local_support,
        H3IndexerOperands(
            indexer_features,
            retained_fraction,
            indexer_positions,
            indexer_candidate_bounds,
        ),
    )


__all__ = [
    "H3AttentionGeometry",
    "construct_h3_sparse_attention_operands",
]
