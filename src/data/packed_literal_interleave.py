"""Source-neutral ragged literal-prefix and continuous-row interleave."""

from typing import NamedTuple

import torch

from .source_sampling import exclusive_prefix_offsets, packed_owner_ids


class PackedLiteralPrefixLayout(NamedTuple):
    """Physical positions for ``[literal prefix][continuous rows]`` documents."""

    document_offsets: torch.Tensor
    document_ids: torch.Tensor
    local_ordinals: torch.Tensor
    literal_positions: torch.Tensor
    continuous_positions: torch.Tensor


def prepare_packed_literal_prefix_layout(
    literal_document_offsets: torch.Tensor,
    continuous_document_offsets: torch.Tensor,
    literal_row_count: int,
    continuous_row_count: int,
) -> PackedLiteralPrefixLayout:
    """Compile one packed interleave from the two caller-owned row layouts."""

    literal_offsets = literal_document_offsets.to(dtype=torch.int64)
    continuous_offsets = continuous_document_offsets.to(
        device=literal_offsets.device,
        dtype=torch.int64,
    )
    literal_lengths = literal_offsets.diff()
    continuous_lengths = continuous_offsets.diff()
    literal_documents = packed_owner_ids(literal_offsets, row_count=literal_row_count)
    continuous_documents = packed_owner_ids(continuous_offsets, row_count=continuous_row_count)
    literal_positions = (
        torch.arange(literal_row_count, device=literal_offsets.device)
        + continuous_offsets[literal_documents]
    )
    continuous_positions = (
        torch.arange(continuous_row_count, device=literal_offsets.device)
        + literal_offsets[continuous_documents + 1]
    )
    document_offsets = exclusive_prefix_offsets(
        literal_lengths + continuous_lengths
    )
    physical_positions = torch.arange(
        literal_row_count + continuous_row_count,
        dtype=torch.int64,
        device=literal_offsets.device,
    )
    document_ids = packed_owner_ids(document_offsets, row_count=literal_row_count + continuous_row_count)
    return PackedLiteralPrefixLayout(
        document_offsets=document_offsets,
        document_ids=document_ids,
        local_ordinals=(
            physical_positions - document_offsets[document_ids]
        ),
        literal_positions=literal_positions,
        continuous_positions=continuous_positions,
    )


__all__ = [
    "PackedLiteralPrefixLayout",
    "prepare_packed_literal_prefix_layout",
]
