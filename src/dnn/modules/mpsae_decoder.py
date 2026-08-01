"""Causal packed token decoder and linear coefficient unembedding."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from de_fault_transformer.model import (
    TransformerModel,
    TransformerOutputRequest,
)
from src.data import (
    CoefficientBatch,
    CoefficientExecutionCapacity,
    CoefficientGeometry,
    PreparedDecoderInput,
)

from .morton_embedding import (
    PackedFramedTokenEmbedding,
    PackedMortonFourierEmbedding,
)


class MPSAEDecoderOutput(NamedTuple):
    """Coefficient documents and causal decoder states."""

    coefficients: CoefficientBatch
    token_states: torch.Tensor
    coefficient_states: torch.Tensor
    indexer_distillation: tuple


class MPSAEDecoder(nn.Module):
    """Ordinary causal self-attention over codes and coefficient queries."""

    def __init__(
        self,
        token_embedding: PackedFramedTokenEmbedding,
        backbone: TransformerModel,
        coefficient_addresses: PackedMortonFourierEmbedding,
        coefficient_output: nn.Linear,
    ) -> None:
        super().__init__()
        self.token_embedding = token_embedding
        self.backbone = backbone
        self.coefficient_addresses = coefficient_addresses
        self.coefficient_output = coefficient_output

    def _states_and_coefficients(
        self,
        prepared: PreparedDecoderInput,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple]:
        framed = self.token_embedding(prepared.tokens)
        destination_features = self.coefficient_addresses(
            prepared.destinations.embedding_rows,
        )
        destination_values = F.pad(
            destination_features,
            (
                0,
                self.coefficient_output.in_features
                - destination_features.shape[-1],
            ),
        )
        sequence = prepared.causal_sequence
        token_values = framed.values.index_select(
            0,
            sequence.token_source_indices,
        )
        coefficient_values = destination_values.index_select(
            0,
            sequence.destination_source_indices,
        )
        sequence_values = torch.where(
            sequence.token_rows[:, None],
            token_values,
            coefficient_values,
        )
        sequence_values = torch.where(
            sequence.attention.active_lanes[:, None],
            sequence_values,
            torch.zeros_like(sequence_values),
        )
        backbone_output = self.backbone.forward_packed_capacity(
            sequence_values,
            sequence.attention.document_offsets,
            sequence.attention.positions,
            sequence.attention.active_lanes,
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
        sequence_states = (
            backbone_output.hidden
            if capture_indexer_distillation
            else backbone_output
        )
        token_states = sequence_states.index_select(
            0,
            sequence.content_state_indices,
        )
        token_states = torch.where(
            prepared.tokens.content_execution.active_lanes[:, None],
            token_states,
            torch.zeros_like(token_states),
        )
        destination_states = sequence_states.index_select(
            0,
            sequence.destination_state_indices,
        )
        destination_states = torch.where(
            sequence.destination_active_lanes[:, None],
            destination_states,
            torch.zeros_like(destination_states),
        )
        coefficients = self.coefficient_output(destination_states)
        coefficients = torch.where(
            sequence.destination_active_lanes[:, None],
            coefficients,
            torch.zeros_like(coefficients),
        )
        return (
            token_states,
            destination_features,
            coefficients,
            (
                backbone_output.indexer_distillation
                if capture_indexer_distillation
                else ()
            ),
        )

    def coefficient_tensor(
        self,
        prepared: PreparedDecoderInput,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Return packed reconstructed coefficient bricks for serving."""

        return self._states_and_coefficients(
            prepared,
            routed_interaction_fraction,
        )[2]

    def forward_capacity(
        self,
        prepared: PreparedDecoderInput,
        geometry: CoefficientGeometry,
        coefficient_capacity: CoefficientExecutionCapacity,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEDecoderOutput:
        """Decode fixed-capacity causal rows and gather live coefficient rows."""

        (
            token_states,
            destination_features,
            coefficients,
            indexer_distillation,
        ) = self._states_and_coefficients(
            prepared,
            routed_interaction_fraction,
            capture_indexer_distillation,
        )
        packed_coefficients = coefficients.index_select(
            0,
            coefficient_capacity.packed_indices,
        )
        return MPSAEDecoderOutput(
            coefficients=geometry.materialize(packed_coefficients),
            token_states=token_states,
            coefficient_states=torch.cat(
                (
                    packed_coefficients,
                    destination_features.index_select(
                        0,
                        coefficient_capacity.packed_indices,
                    ),
                ),
                dim=-1,
            ),
            indexer_distillation=indexer_distillation,
        )

    def forward(
        self,
        prepared: PreparedDecoderInput,
        geometry: CoefficientGeometry,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEDecoderOutput:
        (
            token_states,
            destination_features,
            coefficients,
            indexer_distillation,
        ) = self._states_and_coefficients(
            prepared,
            routed_interaction_fraction,
            capture_indexer_distillation,
        )
        return MPSAEDecoderOutput(
            coefficients=geometry.materialize(coefficients),
            token_states=token_states,
            coefficient_states=torch.cat(
                (coefficients, destination_features),
                dim=-1,
            ),
            indexer_distillation=indexer_distillation,
        )


__all__ = [
    "MPSAEDecoder",
    "MPSAEDecoderOutput",
]
