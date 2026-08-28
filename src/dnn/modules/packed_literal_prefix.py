"""Ragged literal-prefix and H-row interleave without semantic dispatch."""

from typing import NamedTuple

import torch
from torch import nn


class PackedLiteralPrefixLayout(NamedTuple):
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
    "prepare_packed_literal_prefix_layout",
]
