"""Causal packed token decoder and gated coefficient unembedding."""

from typing import NamedTuple

import torch
from torch import nn

from de_fault_transformer.attention_write import (
    PackedAttentionWriteLayer,
    PackedAttentionWriteOutput,
)
from de_fault_transformer.model import TransformerModel

from src.data import (
    CoefficientBatch,
    CoefficientExecutionCapacity,
    CoefficientGeometry,
)

from .morton_embedding import (
    PackedFramedTokenEmbedding,
    PackedMortonFourierEmbedding,
)


class MPSAEDecoderOutput(NamedTuple):
    """Coefficient documents and the attention write that produced them."""

    coefficients: CoefficientBatch
    token_states: torch.Tensor
    coefficient_states: torch.Tensor
    coefficient_writes: PackedAttentionWriteOutput


class MPSAEDecoder(nn.Module):
    """Categorical embedding, causal backbone, and coefficient attention."""

    def __init__(
        self,
        token_embedding: PackedFramedTokenEmbedding,
        backbone: TransformerModel,
        coefficient_addresses: PackedMortonFourierEmbedding,
        coefficient_write: PackedAttentionWriteLayer,
    ) -> None:
        super().__init__()
        self.token_embedding = token_embedding
        self.backbone = backbone
        self.coefficient_addresses = coefficient_addresses
        self.coefficient_write = coefficient_write

    def _token_states_and_coefficient_writes(
        self,
        token_vectors: torch.Tensor,
        token_offsets: torch.Tensor,
        header_token_ids: torch.Tensor,
        declared_content_counts: torch.Tensor,
        geometry: CoefficientGeometry,
        output_fraction: torch.Tensor,
        routed_interaction_fraction=None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        PackedAttentionWriteOutput,
    ]:
        framed = self.token_embedding.forward_execution_capacity(
            token_vectors,
            token_offsets,
            header_token_ids,
            declared_content_counts,
            geometry.layout_coordinates,
        )
        framed_states = self.backbone.forward_packed_capacity(
            framed.values,
            framed.framed_offsets,
            framed.positions,
            framed.valid,
            causal=True,
            routed_interaction_fraction=routed_interaction_fraction,
        )
        token_states = framed_states.index_select(
            0,
            framed.content_state_indices,
        )
        destination_features = self.coefficient_addresses(
            geometry.document_offsets,
            geometry.layout_coordinates,
            geometry.brick_count,
        )
        coefficient_writes = self.coefficient_write(
            token_states,
            token_offsets,
            destination_features,
            geometry.document_offsets,
            output_fraction,
        )
        return token_states, destination_features, coefficient_writes

    def coefficient_tensor(
        self,
        token_vectors: torch.Tensor,
        token_offsets: torch.Tensor,
        header_token_ids: torch.Tensor,
        declared_content_counts: torch.Tensor,
        geometry: CoefficientGeometry,
        output_fraction: torch.Tensor,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Return only packed reconstructed coefficient bricks for serving."""

        _, _, coefficient_writes = (
            self._token_states_and_coefficient_writes(
                token_vectors,
                token_offsets,
                header_token_ids,
                declared_content_counts,
                geometry,
                output_fraction,
                routed_interaction_fraction,
            )
        )
        return coefficient_writes.destination_writes

    def forward_capacity(
        self,
        token_vectors: torch.Tensor,
        token_offsets: torch.Tensor,
        token_valid: torch.Tensor,
        header_token_ids: torch.Tensor,
        declared_content_counts: torch.Tensor,
        geometry: CoefficientGeometry,
        coefficient_capacity: CoefficientExecutionCapacity,
        output_fraction: torch.Tensor,
        routed_interaction_fraction=None,
    ) -> MPSAEDecoderOutput:
        """Decode construction-sized token lanes through mask-defined attention."""

        framed = self.token_embedding.forward_execution_capacity(
            token_vectors,
            token_offsets,
            header_token_ids,
            declared_content_counts,
            geometry.layout_coordinates,
        )
        framed_states = self.backbone.forward_packed_capacity(
            framed.values,
            framed.framed_offsets,
            framed.positions,
            framed.valid,
            causal=True,
            routed_interaction_fraction=routed_interaction_fraction,
        )
        token_states = framed_states.index_select(
            0,
            framed.content_state_indices,
        )
        token_states = torch.where(
            token_valid[:, None],
            token_states,
            torch.zeros_like(token_states),
        )
        destination_features = self.coefficient_addresses(
            coefficient_capacity.document_offsets,
            geometry.layout_coordinates,
            coefficient_capacity.brick_capacity,
        )
        coefficient_writes = self.coefficient_write.forward_capacity(
            token_states,
            token_offsets,
            token_valid,
            destination_features,
            coefficient_capacity.document_offsets,
            coefficient_capacity.document_counts,
            output_fraction,
        )
        return MPSAEDecoderOutput(
            coefficients=geometry.materialize(
                coefficient_writes.destination_writes.index_select(
                    0,
                    coefficient_capacity.packed_indices,
                )
            ),
            token_states=token_states,
            coefficient_states=torch.cat(
                (
                    coefficient_writes.attention_output.index_select(
                        0,
                        coefficient_capacity.packed_indices,
                    ),
                    destination_features.index_select(
                        0,
                        coefficient_capacity.packed_indices,
                    ),
                ),
                dim=-1,
            ),
            coefficient_writes=coefficient_writes,
        )

    def forward(
        self,
        token_vectors: torch.Tensor,
        token_offsets: torch.Tensor,
        header_token_ids: torch.Tensor,
        declared_content_counts: torch.Tensor,
        geometry: CoefficientGeometry,
        output_fraction: torch.Tensor,
        routed_interaction_fraction=None,
    ) -> MPSAEDecoderOutput:
        token_states, destination_features, coefficient_writes = (
            self._token_states_and_coefficient_writes(
                token_vectors,
                token_offsets,
                header_token_ids,
                declared_content_counts,
                geometry,
                output_fraction,
                routed_interaction_fraction,
            )
        )
        return MPSAEDecoderOutput(
            coefficients=geometry.materialize(
                coefficient_writes.destination_writes
            ),
            token_states=token_states,
            coefficient_states=torch.cat(
                (
                    coefficient_writes.attention_output,
                    destination_features,
                ),
                dim=-1,
            ),
            coefficient_writes=coefficient_writes,
        )


__all__ = [
    "MPSAEDecoder",
    "MPSAEDecoderOutput",
]
