"""DCA Lightning selection composed with compact bidirectional attention."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .minimax_h3_sparse_attention import (
    H3AttentionReferentCarrier,
    H3IndexerEvidence,
    H3IndexerOperands,
    H3IndexerSelection,
    H3InferenceSparseAttentionBackend,
    H3MeasuredSparseAttentionBackend,
    H3SelectedAttentionReferents,
    H3SparseAttentionBackend,
)


H3_INDEXER_QUERY_TILE_SIZE = 2048


class _H3ProjectedIndexerRows(NamedTuple):
    query: torch.Tensor
    key: torch.Tensor
    head_gate: torch.Tensor


class _H3RoutedAttentionReferents(NamedTuple):
    indices: torch.Tensor
    counts: torch.Tensor
    logit_bias: torch.Tensor


class _H3LightningIndexerProjection(torch.nn.Module):
    """The one learnable projection shared by ordinary and measured products."""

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

    def projected_rows(
        self,
        operands: H3IndexerOperands,
    ) -> _H3ProjectedIndexerRows:
        features = operands.features.float()
        return _H3ProjectedIndexerRows(
            self.query(features).unflatten(
                -1,
                (self.index_heads, self.index_width),
            ),
            self.key(features),
            self.head_gate(features),
        )


def _h3_indexer_selection(selection) -> H3IndexerSelection:
    probabilities = selection.selected_probabilities
    indices = selection.indices
    return H3IndexerSelection(
        probabilities,
        indices,
        indices.ge(0).sum(dim=-1),
        selection.logit_bias,
    )


class H3LightningIndexer(_H3LightningIndexerProjection):
    """Ordinary tensor-core Lightning selection with no measurement tape."""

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

        rows = self.projected_rows(operands)
        selection = generic_gqa_lightning_indexer(
            rows.query,
            rows.key,
            rows.head_gate,
            operands.positions,
            route_capacity=self.route_capacity,
            window_size=None,
            candidate_bounds=operands.candidate_bounds,
            routed_position_fraction=operands.retained_fraction,
            score_backend=TENSORCORE_TILED_INDEXER_BACKEND,
            query_tile_size=H3_INDEXER_QUERY_TILE_SIZE,
        )
        return _h3_indexer_selection(selection)


class H3MeasuredLightningIndexer(_H3LightningIndexerProjection):
    """Measured packed selection publishing only bounded indexer evidence."""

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
            generic_gqa_measured_lightning_indexer,
        )

        rows = self.projected_rows(operands)
        measured = generic_gqa_measured_lightning_indexer(
            rows.query,
            rows.key,
            rows.head_gate,
            operands.positions,
            route_capacity=self.route_capacity,
            window_size=None,
            candidate_bounds=operands.candidate_bounds,
            routed_position_fraction=operands.retained_fraction,
            score_backend=TENSORCORE_TILED_INDEXER_BACKEND,
            query_tile_size=H3_INDEXER_QUERY_TILE_SIZE,
        )
        selection = _h3_indexer_selection(measured.selection)
        self.indexer_evidence = H3IndexerEvidence(
            selection.indices,
            selection.scores,
            selection.counts,
            measured.route_entropy,
            measured.log_normalizer,
            measured.candidate_count,
            measured.retained_probability_mass,
        )
        return selection


def _h3_routed_attention_referents(
    selection: H3IndexerSelection,
    referents: H3AttentionReferentCarrier,
) -> _H3RoutedAttentionReferents:

    routed = selection.indices
    duplicate = (
        routed.unsqueeze(-1) == referents.local_indices.unsqueeze(-2)
    ).any(dim=-1)
    active = routed.ge(0) & ~duplicate
    return _H3RoutedAttentionReferents(
        torch.where(active, routed, -1),
        active.sum(dim=-1).to(referents.local_counts.dtype),
        torch.where(active, selection.logit_bias, 0.0),
    )


def h3_functional_attention_referents(
    selection: H3IndexerSelection,
    referents: H3AttentionReferentCarrier,
) -> H3SelectedAttentionReferents:
    """Form the trainable local/routed union without a dense support field."""

    routed = _h3_routed_attention_referents(selection, referents)
    return H3SelectedAttentionReferents(
        torch.cat((referents.local_indices, routed.indices), dim=-1),
        torch.cat(
            (
                torch.zeros_like(referents.local_indices, dtype=torch.float32),
                routed.logit_bias,
            ),
            dim=-1,
        ),
    )


def h3_compose_attention_referents(
    selection: H3IndexerSelection,
    carrier: H3AttentionReferentCarrier,
) -> H3SelectedAttentionReferents:
    """Publish the exact local/routed union into its resident sparse carrier."""

    routed = _h3_routed_attention_referents(selection, carrier)
    local_capacity = carrier.local_indices.shape[-1]
    carrier.selected_indices[..., local_capacity:].copy_(
        routed.indices
    )
    carrier.selected_counts.copy_(
        carrier.local_counts + routed.counts
    )
    carrier.selected_logit_bias[..., local_capacity:].copy_(
        routed.logit_bias
    )
    return H3SelectedAttentionReferents(
        carrier.selected_indices,
        carrier.selected_logit_bias,
    )


class H3SelectedBidirectionalAttention(torch.nn.Module):
    """Trainable DCA attention over a functional bounded referent union."""

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        selection: H3IndexerSelection,
        referents: H3AttentionReferentCarrier,
    ) -> torch.Tensor:
        from dc_attention.generic_gqa_selected_attention import (
            generic_gqa_selected_attention,
        )

        selected = h3_functional_attention_referents(selection, referents)
        attended = generic_gqa_selected_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            selected.indices,
            index_topk_logit_bias=selected.logit_bias,
        )
        return attended.transpose(1, 2)


class H3ResidentSelectedBidirectionalAttention(torch.nn.Module):
    """Forward-only DCA attention over the resident sparse referent carrier."""

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        selection: H3IndexerSelection,
        referents: H3AttentionReferentCarrier,
    ) -> torch.Tensor:
        from dc_attention.generic_gqa_selected_attention import (
            generic_gqa_selected_attention,
        )

        selected = h3_compose_attention_referents(selection, referents)
        attended = generic_gqa_selected_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            selected.indices,
            index_topk_logit_bias=selected.logit_bias,
        )
        return attended.transpose(1, 2)


def construct_h3_trainable_sparse_attention_backend(
    rotary: torch.nn.Module,
    feature_width: int,
    index_heads: int,
    index_width: int,
    route_capacity: int,
) -> H3SparseAttentionBackend:
    """Construct sparse attention whose union and indexer bias retain autograd."""

    return H3SparseAttentionBackend(
        rotary,
        H3LightningIndexer(
            feature_width,
            index_heads,
            index_width,
            route_capacity,
        ),
        H3SelectedBidirectionalAttention(),
    )


def construct_h3_sparse_attention_backend(
    rotary: torch.nn.Module,
    feature_width: int,
    index_heads: int,
    index_width: int,
    route_capacity: int,
) -> H3InferenceSparseAttentionBackend:
    """Construct one ordinary bounded sparse-stage execution product."""

    return H3InferenceSparseAttentionBackend(
        rotary,
        H3LightningIndexer(
            feature_width,
            index_heads,
            index_width,
            route_capacity,
        ),
        H3ResidentSelectedBidirectionalAttention(),
    )


def construct_h3_measured_sparse_attention_backend(
    rotary: torch.nn.Module,
    feature_width: int,
    index_heads: int,
    index_width: int,
    route_capacity: int,
) -> H3MeasuredSparseAttentionBackend:
    """Construct the distinct product that also owns compact indexer evidence."""

    return H3MeasuredSparseAttentionBackend(
        rotary,
        H3MeasuredLightningIndexer(
            feature_width,
            index_heads,
            index_width,
            route_capacity,
        ),
        H3ResidentSelectedBidirectionalAttention(),
    )


__all__ = [
    "H3LightningIndexer",
    "H3MeasuredLightningIndexer",
    "H3ResidentSelectedBidirectionalAttention",
    "H3SelectedBidirectionalAttention",
    "construct_h3_measured_sparse_attention_backend",
    "construct_h3_sparse_attention_backend",
    "construct_h3_trainable_sparse_attention_backend",
    "h3_compose_attention_referents",
    "h3_functional_attention_referents",
]
