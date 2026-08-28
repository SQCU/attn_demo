"""Ragged literal-prefix and H-row interleave without semantic dispatch."""

from typing import NamedTuple

import torch
from torch import nn


class PackedLiteralPrefixLayout(NamedTuple):
    document_offsets: torch.Tensor
    document_ids: torch.Tensor
    local_ordinals: torch.Tensor
    literal_positions: torch.Tensor
    continuous_positions: torch.Tensor


class PackedLiteralPrefixSpanPositions(NamedTuple):
    """Literal/body source positions aligned to one physical row selection."""

    literal_physical_positions: torch.Tensor
    literal_row_positions: torch.Tensor
    continuous_physical_positions: torch.Tensor
    continuous_row_positions: torch.Tensor


def prepare_packed_literal_prefix_layout(
    literal_document_offsets: torch.Tensor,
    continuous_document_offsets: torch.Tensor,
) -> PackedLiteralPrefixLayout:
    """Compile ``[literal prefix][H rows]`` positions for each document."""

    literal_offsets = literal_document_offsets.to(dtype=torch.int64)
    continuous_offsets = continuous_document_offsets.to(
        device=literal_offsets.device,
        dtype=torch.int64,
    )
    document_ids = torch.arange(
        literal_offsets.shape[0] - 1,
        dtype=torch.int64,
        device=literal_offsets.device,
    )
    literal_lengths = literal_offsets.diff()
    continuous_lengths = continuous_offsets.diff()
    literal_documents = torch.repeat_interleave(document_ids, literal_lengths)
    continuous_documents = torch.repeat_interleave(
        document_ids,
        continuous_lengths,
    )
    literal_positions = (
        torch.arange(literal_offsets[-1], device=literal_offsets.device)
        + continuous_offsets[literal_documents]
    )
    continuous_positions = (
        torch.arange(continuous_offsets[-1], device=literal_offsets.device)
        + literal_offsets[continuous_documents + 1]
    )
    document_offsets = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64, device=literal_offsets.device),
            torch.cumsum(literal_lengths + continuous_lengths, dim=0),
        )
    )
    physical_positions = torch.arange(
        document_offsets[-1],
        dtype=torch.int64,
        device=literal_offsets.device,
    )
    packed_documents = torch.bucketize(
        physical_positions,
        document_offsets[1:],
        right=True,
    )
    return PackedLiteralPrefixLayout(
        document_offsets=document_offsets,
        document_ids=packed_documents,
        local_ordinals=physical_positions - document_offsets[packed_documents],
        literal_positions=literal_positions,
        continuous_positions=continuous_positions,
    )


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
    "PackedLiteralPrefixLayout",
    "PackedLiteralPrefixSpanPositions",
    "packed_literal_prefix_span_positions",
    "prepare_packed_literal_prefix_layout",
]
