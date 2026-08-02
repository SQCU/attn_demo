"""Causal token decoder with per-position coefficient unembedding."""

from typing import NamedTuple

import torch
from torch import nn

from de_fault_transformer.model import (
    TransformerModel,
    TransformerOutputRequest,
)
from src.data import (
    CoefficientBatch,
    CoefficientGeometry,
    PreparedDecoderInput,
)

from .causal_prefix_unembedding import (
    CausalPrefixCoefficientUnembedding,
    CausalPrefixUnembeddingOutput,
)
from .morton_embedding import (
    PackedFramedTokenEmbedding,
    PackedMortonFourierEmbedding,
)


class MPSAEDecoderOutput(NamedTuple):
    """Coefficient documents and the causal decoder states that produced them."""

    coefficients: CoefficientBatch
    token_states: torch.Tensor
    coefficient_states: torch.Tensor
    indexer_distillation: tuple


class MPSAEDecoder(nn.Module):
    """Ordinary causal token self-attention and shared output unembedding."""

    def __init__(
        self,
        token_embedding: PackedFramedTokenEmbedding,
        backbone: TransformerModel,
        coefficient_addresses: PackedMortonFourierEmbedding,
        coefficient_output: CausalPrefixCoefficientUnembedding,
    ) -> None:
        super().__init__()
        self.token_embedding = token_embedding
        self.backbone = backbone
        self.coefficient_addresses = coefficient_addresses
        self.coefficient_output = coefficient_output

    def _token_states(
        self,
        prepared: PreparedDecoderInput,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> tuple[torch.Tensor, tuple]:
        framed = self.token_embedding(prepared.tokens)
        backbone_output = self.backbone.forward_packed_capacity(
            framed.values,
            framed.attention.document_offsets,
            framed.attention.positions,
            framed.attention.active_lanes,
            causal=True,
            routed_interaction_fraction=routed_interaction_fraction,
            output_request=(
                TransformerOutputRequest(
                    capture_indexer_distillation=True,
                )
                if capture_indexer_distillation
                else None
            ),
        )
        framed_states = (
            backbone_output.hidden
            if capture_indexer_distillation
            else backbone_output
        )
        token_states = framed_states.index_select(
            0,
            framed.content_state_indices,
        )
        token_states = torch.where(
            framed.content_execution.active_lanes[:, None],
            token_states,
            torch.zeros_like(token_states),
        )
        return (
            token_states,
            (
                backbone_output.indexer_distillation
                if capture_indexer_distillation
                else ()
            ),
        )

    def _output(
        self,
        prepared: PreparedDecoderInput,
        geometry: CoefficientGeometry,
        unembedding: CausalPrefixUnembeddingOutput,
        token_states: torch.Tensor,
        destination_features: torch.Tensor,
        indexer_distillation: tuple,
    ) -> MPSAEDecoderOutput:
        return MPSAEDecoderOutput(
            coefficients=geometry.materialize(unembedding.values),
            token_states=token_states,
            coefficient_states=torch.cat(
                (
                    unembedding.values,
                    destination_features.index_select(
                        0,
                        unembedding.destination_indices,
                    ),
                ),
                dim=-1,
            ),
            indexer_distillation=indexer_distillation,
        )

    def coefficient_tensor(
        self,
        prepared: PreparedDecoderInput,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Return the final causal reconstruction of every document."""

        token_states, _ = self._token_states(
            prepared,
            routed_interaction_fraction,
        )
        destination_features = self.coefficient_addresses(
            prepared.destinations.embedding_rows,
        )
        return self.coefficient_output.terminal(
            token_states,
            prepared.tokens.content_offsets,
            destination_features,
            prepared.destinations.document_offsets,
        ).values

    def forward_prefixes(
        self,
        prepared: PreparedDecoderInput,
        prefix_geometry: CoefficientGeometry,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEDecoderOutput:
        """Unembed all causal content states after one backbone execution."""

        token_states, indexer_distillation = self._token_states(
            prepared,
            routed_interaction_fraction,
            capture_indexer_distillation,
        )
        destination_features = self.coefficient_addresses(
            prepared.destinations.embedding_rows,
        )
        unembedding = self.coefficient_output(
            token_states,
            prepared.tokens.content_offsets,
            destination_features,
            prepared.destinations.document_offsets,
        )
        return self._output(
            prepared,
            prefix_geometry,
            unembedding,
            token_states,
            destination_features,
            indexer_distillation,
        )

    def forward(
        self,
        prepared: PreparedDecoderInput,
        geometry: CoefficientGeometry,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEDecoderOutput:
        """Return the final causal reconstruction for serving or named rates."""

        token_states, indexer_distillation = self._token_states(
            prepared,
            routed_interaction_fraction,
            capture_indexer_distillation,
        )
        destination_features = self.coefficient_addresses(
            prepared.destinations.embedding_rows,
        )
        unembedding = self.coefficient_output.terminal(
            token_states,
            prepared.tokens.content_offsets,
            destination_features,
            prepared.destinations.document_offsets,
        )
        return self._output(
            prepared,
            geometry,
            unembedding,
            token_states,
            destination_features,
            indexer_distillation,
        )


__all__ = [
    "MPSAEDecoder",
    "MPSAEDecoderOutput",
]
