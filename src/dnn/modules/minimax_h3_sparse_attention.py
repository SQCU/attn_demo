"""Construction-bound bidirectional local-plus-indexed H3 attention."""

from __future__ import annotations

from typing import NamedTuple

import torch


class H3IndexerSelection(NamedTuple):
    """Indexer scores and fixed-width key referents for every query row."""

    scores: torch.Tensor
    indices: torch.Tensor


class H3SparseAttentionOperands(NamedTuple):
    """All row geometry and local support authored before block execution."""

    rotary: tuple[torch.Tensor, torch.Tensor]
    local_support: torch.Tensor
    indexer: torch.Tensor


class H3SparseAttentionBackend(torch.nn.Module):
    """One resident rotary/indexer/selected-attention implementation."""

    def __init__(
        self,
        rotary: torch.nn.Module,
        indexer: torch.nn.Module,
        selected_attention: torch.nn.Module,
    ) -> None:
        super().__init__()
        self.rotary = rotary
        self.indexer = indexer
        self.selected_attention = selected_attention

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
        return self.selected_attention(
            query,
            key,
            value,
            selection.indices,
            operands.local_support,
        )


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
        attended = self.backend(
            hidden,
            query,
            key,
            value,
            operands,
        )
        return self.output(attended.flatten(-2, -1))


__all__ = [
    "CompiledH3BidirectionalSparseAttention",
    "H3IndexerSelection",
    "H3SparseAttentionBackend",
    "H3SparseAttentionOperands",
]
