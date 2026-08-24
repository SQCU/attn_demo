"""Ragged literal-prefix and H-row interleave without semantic dispatch."""

from typing import NamedTuple

import torch
from torch import nn


class PackedLiteralPrefixInput(NamedTuple):
    literal_token_ids: torch.Tensor
    literal_document_offsets: torch.Tensor
    continuous_rows: torch.Tensor
    continuous_document_offsets: torch.Tensor


class PackedLiteralPrefixLayout(NamedTuple):
    document_offsets: torch.Tensor
    local_ordinals: torch.Tensor
    literal_positions: torch.Tensor
    continuous_positions: torch.Tensor


class PackedLiteralPrefixEmbeddingResult(NamedTuple):
    values: torch.Tensor
    document_offsets: torch.Tensor
    local_ordinals: torch.Tensor
    literal_positions: torch.Tensor
    continuous_positions: torch.Tensor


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
        local_ordinals=physical_positions - document_offsets[packed_documents],
        literal_positions=literal_positions,
        continuous_positions=continuous_positions,
    )


class PackedLiteralPrefixEmbedding(nn.Module):
    """Embed literal IDs and interleave them with already-H-rank rows."""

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

    def forward_prepared(
        self,
        literal_token_ids: torch.Tensor,
        continuous_rows: torch.Tensor,
        layout: PackedLiteralPrefixLayout,
    ) -> PackedLiteralPrefixEmbeddingResult:
        literal_rows = self.embedding(literal_token_ids)
        values = continuous_rows.new_empty(
            literal_token_ids.numel() + continuous_rows.shape[0],
            continuous_rows.shape[1],
        )
        values.index_copy_(
            0,
            layout.literal_positions,
            literal_rows.to(continuous_rows.dtype),
        )
        values.index_copy_(0, layout.continuous_positions, continuous_rows)
        return PackedLiteralPrefixEmbeddingResult(
            values=values,
            document_offsets=layout.document_offsets,
            local_ordinals=layout.local_ordinals,
            literal_positions=layout.literal_positions,
            continuous_positions=layout.continuous_positions,
        )

    def forward(
        self,
        packed: PackedLiteralPrefixInput,
    ) -> PackedLiteralPrefixEmbeddingResult:
        layout = prepare_packed_literal_prefix_layout(
            packed.literal_document_offsets,
            packed.continuous_document_offsets,
        )
        return self.forward_prepared(
            packed.literal_token_ids,
            packed.continuous_rows,
            layout,
        )


__all__ = [
    "PackedLiteralPrefixEmbedding",
    "PackedLiteralPrefixEmbeddingResult",
    "PackedLiteralPrefixInput",
    "PackedLiteralPrefixLayout",
    "prepare_packed_literal_prefix_layout",
]
