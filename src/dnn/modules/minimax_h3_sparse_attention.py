"""Construction-bound bidirectional local-plus-indexed H3 attention."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch


class H3IndexerSelection(NamedTuple):
    """Indexer scores and fixed-width key referents for every query row."""

    scores: torch.Tensor
    indices: torch.Tensor


class H3SparseAttentionOperands(NamedTuple):
    """All row geometry and local support authored before block execution."""

    rotary: object
    local_support: object
    indexer: object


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
        indexer_operation: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, object], H3IndexerSelection
        ],
        rotary_operation: Callable[
            [torch.Tensor, torch.Tensor, object], tuple[torch.Tensor, torch.Tensor]
        ],
        selected_attention_operation: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, object], torch.Tensor
        ],
    ) -> None:
        super().__init__()
        self.query = query
        self.key = key
        self.value = value
        self.query_norm = query_norm
        self.key_norm = key_norm
        self.output = output
        self.heads = int(heads)
        self._indexer_operation = indexer_operation
        self._rotary_operation = rotary_operation
        self._selected_attention_operation = selected_attention_operation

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
        query, key = self._rotary_operation(query, key, operands.rotary)
        selection = self._indexer_operation(hidden, query, key, operands.indexer)
        attended = self._selected_attention_operation(
            query,
            key,
            value,
            selection.indices,
            operands.local_support,
        )
        return self.output(attended.flatten(-2, -1))


__all__ = [
    "CompiledH3BidirectionalSparseAttention",
    "H3IndexerSelection",
    "H3SparseAttentionOperands",
]
