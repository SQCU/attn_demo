"""Construction-bound bidirectional local-plus-indexed H3 attention."""

from __future__ import annotations

from typing import NamedTuple

import torch


class H3IndexerSelection(NamedTuple):
    """Selected utilities plus padded ragged key referents for every query row."""

    scores: torch.Tensor
    indices: torch.Tensor
    counts: torch.Tensor
    logit_bias: torch.Tensor


class H3IndexerEvidence(NamedTuple):
    """Bounded indexer evidence; this is not an attention edge-effect oracle."""

    selected_indices: torch.Tensor
    selected_probabilities: torch.Tensor
    selected_counts: torch.Tensor
    route_entropy: torch.Tensor
    log_normalizer: torch.Tensor
    candidate_counts: torch.Tensor
    retained_probability_mass: torch.Tensor


class H3IndexerOperands(NamedTuple):
    """Indexer features and the scheduled retained support fraction."""

    features: torch.Tensor
    retained_fraction: torch.Tensor
    positions: torch.Tensor
    candidate_bounds: torch.Tensor


class H3AttentionReferentCarrier(NamedTuple):
    """Construction-owned local referents and mutable local-plus-routed slots."""

    local_indices: torch.Tensor
    local_counts: torch.Tensor
    selected_indices: torch.Tensor
    selected_counts: torch.Tensor
    selected_logit_bias: torch.Tensor


class H3SelectedAttentionReferents(NamedTuple):
    """The exact sparse indices and zero-forward differentiable route bias."""

    indices: torch.Tensor
    logit_bias: torch.Tensor


class H3SparseAttentionOperands(NamedTuple):
    """All row geometry and bounded referent storage authored before execution."""

    rotary: tuple[torch.Tensor, torch.Tensor]
    referents: H3AttentionReferentCarrier
    indexer: H3IndexerOperands


class H3SparseAttentionBackend(torch.nn.Module):
    """One resident rotary/indexer/ragged-attention implementation."""

    def __init__(
        self,
        rotary: torch.nn.Module,
        indexer: torch.nn.Module,
        indexed_attention: torch.nn.Module,
    ) -> None:
        super().__init__()
        self.rotary = rotary
        self.indexer = indexer
        self.indexed_attention = indexed_attention

    def forward(
        self,
        hidden: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        operands: H3SparseAttentionOperands,
    ) -> torch.Tensor:
        query, key = self.rotary(query, key, operands.rotary)
        selection = self.indexer(hidden, query, key, operands.indexer)
        return self.indexed_attention(
            query, key, value, selection, operands.referents
        )


class H3InferenceSparseAttentionBackend(H3SparseAttentionBackend):
    """Forward-only resident-carrier attention selected at construction."""

    @torch.no_grad()
    def forward(
        self,
        hidden: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        operands: H3SparseAttentionOperands,
    ) -> torch.Tensor:
        return super().forward(hidden, query, key, value, operands)


class H3MeasuredSparseAttentionBackend(H3InferenceSparseAttentionBackend):
    """Separately constructed sparse backend that publishes indexer evidence."""

    @property
    def indexer_evidence(self) -> H3IndexerEvidence:
        return self.indexer.indexer_evidence


class CompiledH3BidirectionalSparseAttention(torch.nn.Module):
    """H3 QKV projections around construction-selected indexer/attention ops."""

    def __init__(
        self,
        query: torch.nn.Module,
        key: torch.nn.Module,
        value: torch.nn.Module,
        query_norm: torch.nn.Module,
        key_norm: torch.nn.Module,
        output: torch.nn.Module,
        heads: int,
        backend: H3SparseAttentionBackend,
    ) -> None:
        super().__init__()
        self.query = query
        self.key = key
        self.value = value
        self.query_norm = query_norm
        self.key_norm = key_norm
        self.output = output
        self.heads = int(heads)
        self.backend = backend

    def forward(
        self,
        hidden: torch.Tensor,
        operands: H3SparseAttentionOperands,
    ) -> torch.Tensor:
        query = self.query(hidden).unflatten(-1, (self.heads, -1))
        key = self.key(hidden).unflatten(-1, (self.heads, -1))
        value = self.value(hidden).unflatten(-1, (self.heads, -1))
        query = self.query_norm(query)
        key = self.key_norm(key)
        attended = self.backend(hidden, query, key, value, operands)
        return self.output(attended.flatten(-2, -1))


__all__ = [
    "CompiledH3BidirectionalSparseAttention",
    "H3AttentionReferentCarrier",
    "H3IndexerOperands",
    "H3IndexerEvidence",
    "H3IndexerSelection",
    "H3InferenceSparseAttentionBackend",
    "H3MeasuredSparseAttentionBackend",
    "H3SelectedAttentionReferents",
    "H3SparseAttentionBackend",
    "H3SparseAttentionOperands",
]
