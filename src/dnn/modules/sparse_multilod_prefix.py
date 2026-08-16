"""Causal prefix composition for sparse multi-LOD SIT sequences."""

from __future__ import annotations

import torch
from torch import nn
from de_fault_transformer.counted_terminal import counted_prefix_interleave
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixEmbeddingResult,
    PackedLiteralPrefixLayout,
)
from .sparse_encoder_layout_triton import compose_counted_positions

def pack_causal_route_prefix(
    route_rows: torch.Tensor,
    content_rows: torch.Tensor,
    layout: PackedLiteralPrefixLayout,
    literal_terminal: torch.Tensor,
    content_terminal: torch.Tensor,
) -> PackedLiteralPrefixEmbeddingResult:
    """Place public route-code rows before the coefficients they govern."""

    values = counted_prefix_interleave(
        route_rows.to(content_rows.dtype),
        content_rows,
        layout.literal_positions,
        layout.continuous_positions,
        literal_terminal,
        content_terminal,
    )
    return PackedLiteralPrefixEmbeddingResult(
        values=values,
        document_offsets=layout.document_offsets,
        local_ordinals=layout.local_ordinals,
        literal_positions=layout.literal_positions,
        continuous_positions=layout.continuous_positions,
    )


def prepend_metadata_prefix(
    metadata_embedding: nn.Module,
    metadata_token_ids: torch.Tensor,
    routed: PackedLiteralPrefixEmbeddingResult,
    layout: PackedLiteralPrefixLayout,
    composed_content_positions: torch.Tensor,
    literal_terminal: torch.Tensor,
    routed_terminal: torch.Tensor,
    content_terminal: torch.Tensor,
) -> PackedLiteralPrefixEmbeddingResult:
    """Compose ``metadata, route code, coefficients`` for every document."""

    packed = metadata_embedding.forward_prepared_counted(
        metadata_token_ids,
        routed.values,
        layout,
        literal_terminal,
        routed_terminal,
    )
    content_positions = compose_counted_positions(
        packed.continuous_positions,
        routed.continuous_positions,
        content_terminal,
        composed_content_positions,
    )
    return PackedLiteralPrefixEmbeddingResult(
        values=packed.values,
        document_offsets=packed.document_offsets,
        local_ordinals=packed.local_ordinals,
        literal_positions=packed.literal_positions,
        continuous_positions=content_positions,
    )



__all__ = ["pack_causal_route_prefix", "prepend_metadata_prefix"]
