"""DCA Lightning-indexer selection composed with bidirectional FlexAttention."""

from __future__ import annotations

import torch

from .minimax_h3_sparse_attention import (
    H3IndexerOperands,
    H3IndexerSelection,
    H3SparseAttentionBackend,
)


class H3TiledLightningIndexer(torch.nn.Module):
    """DSA scorer backed by DCA's no-S-by-S tensor-core selection program."""

    def __init__(
        self,
        feature_width: int,
        index_heads: int,
        index_width: int,
        route_capacity: int,
    ) -> None:
        super().__init__()
        self.query = torch.nn.Linear(
            feature_width,
            index_heads * index_width,
            bias=False,
        )
        self.key = torch.nn.Linear(feature_width, index_width, bias=False)
        self.head_gate = torch.nn.Linear(feature_width, index_heads, bias=False)
        self.index_heads = int(index_heads)
        self.index_width = int(index_width)
        self.route_capacity = int(route_capacity)

    def forward(
        self,
        hidden: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        operands: H3IndexerOperands,
    ) -> H3IndexerSelection:
        del hidden, query, key
        from dc_attention.generic_gqa_lightning_indexer import (
            TENSORCORE_TILED_INDEXER_BACKEND,
            generic_gqa_lightning_indexer,
        )

        features = operands.features.float()
        query_index = self.query(features).unflatten(
            -1,
            (self.index_heads, self.index_width),
        )
        selection = generic_gqa_lightning_indexer(
            query_index,
            self.key(features),
            self.head_gate(features),
            operands.positions,
            route_capacity=self.route_capacity,
            window_size=None,
            candidate_bounds=operands.candidate_bounds,
            routed_position_fraction=operands.retained_fraction,
            score_backend=TENSORCORE_TILED_INDEXER_BACKEND,
        )
        return H3IndexerSelection(
            selection.selected_probabilities,
            selection.indices,
            selection.indices.ge(0).sum(dim=-1),
        )


def h3_indexed_flex_mask(
    local_support: torch.Tensor,
    selected_indices: torch.Tensor,
):
    """Return the pure mask function consumed by FlexAttention construction."""

    valid = selected_indices >= 0
    safe_indices = selected_indices.clamp_min(0)
    indexed = torch.zeros(
        *selected_indices.shape[:-1],
        local_support.shape[-1],
        device=selected_indices.device,
        dtype=torch.int32,
    ).scatter_add(-1, safe_indices, valid.to(torch.int32)) > 0
    support = local_support[None, :, :] | indexed

    def mask_mod(
        batch: torch.Tensor,
        head: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> torch.Tensor:
        del head
        return support[batch, query, key]

    return mask_mod


class H3FlexBidirectionalIndexedAttention(torch.nn.Module):
    """FlexAttention execution over local support plus indexer referents."""

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        selected_indices: torch.Tensor,
        local_support: torch.Tensor,
    ) -> torch.Tensor:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        batch, sequence, heads, _ = query.shape
        block_mask = create_block_mask(
            h3_indexed_flex_mask(local_support, selected_indices),
            batch,
            heads,
            sequence,
            key.shape[1],
            device=query.device,
            _compile=True,
        )
        attended = flex_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            block_mask=block_mask,
        )
        return attended.transpose(1, 2)


def construct_h3_flex_attention_backend(
    rotary: torch.nn.Module,
    feature_width: int,
    index_heads: int,
    index_width: int,
    route_capacity: int,
) -> H3SparseAttentionBackend:
    """Construct the complete Lightning-indexer/FlexAttention backend once."""

    return H3SparseAttentionBackend(
        rotary,
        H3TiledLightningIndexer(
            feature_width,
            index_heads,
            index_width,
            route_capacity,
        ),
        H3FlexBidirectionalIndexedAttention(),
    )


__all__ = [
    "H3FlexBidirectionalIndexedAttention",
    "H3TiledLightningIndexer",
    "construct_h3_flex_attention_backend",
    "h3_indexed_flex_mask",
]
