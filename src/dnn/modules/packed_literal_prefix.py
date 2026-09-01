"""Ragged literal-prefix and H-row interleave without semantic dispatch."""

from typing import NamedTuple

import torch
from torch import nn

from src.data.header import PackedLiteralPrefixLayout


class PackedLiteralPrefixSpanPositions(NamedTuple):
    """Literal/body source positions aligned to one physical row selection."""

    literal_physical_positions: torch.Tensor
    literal_row_positions: torch.Tensor
    continuous_physical_positions: torch.Tensor
    continuous_row_positions: torch.Tensor


def packed_literal_prefix_span_positions(
    layout: PackedLiteralPrefixLayout,
    physical_positions: torch.Tensor,
) -> PackedLiteralPrefixSpanPositions:
    """Resolve packed sequence rows to their literal or continuous operands."""

    literal_insertions = torch.searchsorted(
        layout.literal_positions,
        physical_positions,
    )
    literal_searchable = torch.cat(
        (
            layout.literal_positions,
            layout.literal_positions.new_full((1,), -1),
        )
    )
    literal_present = literal_searchable.index_select(
        0,
        literal_insertions.clamp_max(layout.literal_positions.shape[0]),
    ).eq(physical_positions)
    literal_physical_positions = torch.nonzero(literal_present).flatten()

    continuous_insertions = torch.searchsorted(
        layout.continuous_positions,
        physical_positions,
    )
    continuous_searchable = torch.cat(
        (
            layout.continuous_positions,
            layout.continuous_positions.new_full((1,), -1),
        )
    )
    continuous_present = continuous_searchable.index_select(
        0,
        continuous_insertions.clamp_max(
            layout.continuous_positions.shape[0]
        ),
    ).eq(physical_positions)
    continuous_physical_positions = torch.nonzero(
        continuous_present
    ).flatten()
    return PackedLiteralPrefixSpanPositions(
        literal_physical_positions=literal_physical_positions,
        literal_row_positions=literal_insertions.index_select(
            0,
            literal_physical_positions,
        ),
        continuous_physical_positions=continuous_physical_positions,
        continuous_row_positions=continuous_insertions.index_select(
            0,
            continuous_physical_positions,
        ),
    )


class PackedLiteralPrefixEmbedding(nn.Module):
    """Own the one shared literal-token embedding table."""

    def __init__(
        self,
        vocabulary_size: int,
        hidden_dim: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(
            vocabulary_size,
            hidden_dim,
            device=device,
            dtype=dtype,
        )

__all__ = [
    "PackedLiteralPrefixEmbedding",
    "PackedLiteralPrefixSpanPositions",
    "packed_literal_prefix_span_positions",
]
