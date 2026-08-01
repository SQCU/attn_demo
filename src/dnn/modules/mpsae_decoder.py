"""Causal packed token decoder and learned sparse coefficient unembedding."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from de_fault_transformer.model import (
    TransformerModel,
    TransformerOutputRequest,
)
from de_fault_transformer.sparse_cross import (
    CrossWriteOutput,
    DenseNormalizedCrossWriteLayer,
    SparseCrossWriteLayer,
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
    """Coefficient documents and their routed token-write relation."""

    coefficients: CoefficientBatch
    token_states: torch.Tensor
    coefficient_states: torch.Tensor
    coefficient_writes: CrossWriteOutput
    indexer_distillation: tuple


class MPSAEDecoder(nn.Module):
    """Categorical embedding, causal backbone, and sparse unembedding."""

    def __init__(
        self,
        token_embedding: PackedFramedTokenEmbedding,
        backbone: TransformerModel,
        coefficient_addresses: PackedMortonFourierEmbedding,
        coefficient_write: (
            SparseCrossWriteLayer | DenseNormalizedCrossWriteLayer
        ),
    ) -> None:
        super().__init__()
        self.token_embedding = token_embedding
        self.backbone = backbone
        self.coefficient_addresses = coefficient_addresses
        self.coefficient_write = coefficient_write

    def _token_states_and_sparse_writes(
        self,
        prepared: PreparedDecoderInput,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        CrossWriteOutput,
        tuple,
    ]:
        prepared_tokens = prepared.tokens
        destinations = prepared.destinations
        framed = self.token_embedding(prepared_tokens)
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
        destination_features = self.coefficient_addresses(
            destinations.embedding_rows,
        )
        sparse_writes = self.coefficient_write(
            token_states,
            prepared_tokens.content_offsets,
            destination_features,
            destinations.document_offsets,
            pair_count=pair_count,
        )
        return (
            token_states,
            destination_features,
            sparse_writes,
            (
                backbone_output.indexer_distillation
                if capture_indexer_distillation
                else ()
            ),
        )

    def coefficient_tensor(
        self,
        prepared: PreparedDecoderInput,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Return only packed reconstructed coefficient bricks for serving."""

        _, _, sparse_writes, _ = (
            self._token_states_and_sparse_writes(
                prepared,
                pair_count=pair_count,
                routed_interaction_fraction=routed_interaction_fraction,
            )
        )
        return sparse_writes.destination_writes

    def forward_capacity(
        self,
        prepared: PreparedDecoderInput,
        geometry: CoefficientGeometry,
        coefficient_capacity: CoefficientExecutionCapacity,
        *,
        pair_capacity: int,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEDecoderOutput:
        """Decode construction-sized token lanes through sparse writes."""

        prepared_tokens = prepared.tokens
        destinations = prepared.destinations
        framed = self.token_embedding(prepared_tokens)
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
        destination_features = self.coefficient_addresses(
            destinations.embedding_rows,
        )
        sparse_writes = self.coefficient_write.forward_capacity(
            token_states,
            prepared_tokens.content_offsets,
            framed.content_execution.active_lanes,
            destination_features,
            destinations.document_offsets,
            destinations.document_counts,
            pair_capacity=pair_capacity,
        )
        return MPSAEDecoderOutput(
            coefficients=geometry.materialize(
                sparse_writes.destination_writes.index_select(
                    0,
                    coefficient_capacity.packed_indices,
                )
            ),
            token_states=token_states,
            coefficient_states=torch.cat(
                (
                    sparse_writes.destination_writes.index_select(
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
            coefficient_writes=sparse_writes,
            indexer_distillation=(
                backbone_output.indexer_distillation
                if capture_indexer_distillation
                else ()
            ),
        )

    def forward(
        self,
        prepared: PreparedDecoderInput,
        geometry: CoefficientGeometry,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEDecoderOutput:
        (
            token_states,
            destination_features,
            sparse_writes,
            indexer_distillation,
        ) = (
            self._token_states_and_sparse_writes(
                prepared,
                pair_count=pair_count,
                routed_interaction_fraction=routed_interaction_fraction,
                capture_indexer_distillation=(
                    capture_indexer_distillation
                ),
            )
        )
        return MPSAEDecoderOutput(
            coefficients=geometry.materialize(
                sparse_writes.destination_writes
            ),
            token_states=token_states,
            coefficient_states=torch.cat(
                (
                    sparse_writes.destination_writes,
                    destination_features,
                ),
                dim=-1,
            ),
            coefficient_writes=sparse_writes,
            indexer_distillation=indexer_distillation,
        )


class MPSAECausalAttentionDecoder(nn.Module):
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

    def _states_and_writes(
        self,
        prepared: PreparedDecoderInput,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, CrossWriteOutput, tuple]:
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
        destination_writes = self.coefficient_output(destination_states)
        destination_writes = torch.where(
            sequence.destination_active_lanes[:, None],
            destination_writes,
            torch.zeros_like(destination_writes),
        )
        return (
            token_states,
            destination_features,
            CrossWriteOutput(None, None, destination_writes),
            (
                backbone_output.indexer_distillation
                if capture_indexer_distillation
                else ()
            ),
        )

    def coefficient_tensor(
        self,
        prepared: PreparedDecoderInput,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Return packed reconstructed coefficient bricks for serving."""

        return self._states_and_writes(
            prepared,
            routed_interaction_fraction,
        )[2].destination_writes

    def forward_capacity(
        self,
        prepared: PreparedDecoderInput,
        geometry: CoefficientGeometry,
        coefficient_capacity: CoefficientExecutionCapacity,
        *,
        pair_capacity: int,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEDecoderOutput:
        """Decode fixed-capacity causal rows and gather live coefficient rows."""

        (
            token_states,
            destination_features,
            writes,
            indexer_distillation,
        ) = self._states_and_writes(
            prepared,
            routed_interaction_fraction,
            capture_indexer_distillation,
        )
        packed_writes = writes.destination_writes.index_select(
            0,
            coefficient_capacity.packed_indices,
        )
        return MPSAEDecoderOutput(
            coefficients=geometry.materialize(packed_writes),
            token_states=token_states,
            coefficient_states=torch.cat(
                (
                    packed_writes,
                    destination_features.index_select(
                        0,
                        coefficient_capacity.packed_indices,
                    ),
                ),
                dim=-1,
            ),
            coefficient_writes=writes,
            indexer_distillation=indexer_distillation,
        )

    def forward(
        self,
        prepared: PreparedDecoderInput,
        geometry: CoefficientGeometry,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEDecoderOutput:
        (
            token_states,
            destination_features,
            writes,
            indexer_distillation,
        ) = self._states_and_writes(
            prepared,
            routed_interaction_fraction,
            capture_indexer_distillation,
        )
        return MPSAEDecoderOutput(
            coefficients=geometry.materialize(writes.destination_writes),
            token_states=token_states,
            coefficient_states=torch.cat(
                (writes.destination_writes, destination_features),
                dim=-1,
            ),
            coefficient_writes=writes,
            indexer_distillation=indexer_distillation,
        )


__all__ = [
    "MPSAEDecoder",
    "MPSAECausalAttentionDecoder",
    "MPSAEDecoderOutput",
]
