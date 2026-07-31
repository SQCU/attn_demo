"""Causal packed token decoder and learned sparse coefficient unembedding."""

from typing import NamedTuple

import torch
from torch import nn

from de_fault_transformer.model import TransformerModel
from de_fault_transformer.sparse_cross import (
    SparseCrossWriteLayer,
    SparseCrossWriteOutput,
)

from src.data import (
    CoefficientBatch,
    CoefficientExecutionCapacity,
    CoefficientGeometry,
    PreparedCoefficientDestinations,
    PreparedFramedTokenInput,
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
    sparse_writes: SparseCrossWriteOutput


class MPSAEDecoder(nn.Module):
    """Categorical embedding, causal backbone, and sparse unembedding."""

    def __init__(
        self,
        token_embedding: PackedFramedTokenEmbedding,
        backbone: TransformerModel,
        coefficient_addresses: PackedMortonFourierEmbedding,
        coefficient_write: SparseCrossWriteLayer,
    ) -> None:
        super().__init__()
        self.token_embedding = token_embedding
        self.backbone = backbone
        self.coefficient_addresses = coefficient_addresses
        self.coefficient_write = coefficient_write

    def _token_states_and_sparse_writes(
        self,
        prepared_tokens: PreparedFramedTokenInput,
        destinations: PreparedCoefficientDestinations,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        SparseCrossWriteOutput,
    ]:
        framed = self.token_embedding(prepared_tokens)
        framed_states = self.backbone.forward_packed_capacity(
            framed.values,
            framed.attention.document_offsets,
            framed.attention.positions,
            framed.attention.active_lanes,
            causal=True,
            routed_interaction_fraction=routed_interaction_fraction,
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
            routed_position_fraction=routed_interaction_fraction,
        )
        return token_states, destination_features, sparse_writes

    def coefficient_tensor(
        self,
        prepared_tokens: PreparedFramedTokenInput,
        destinations: PreparedCoefficientDestinations,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Return only packed reconstructed coefficient bricks for serving."""

        _, _, sparse_writes = (
            self._token_states_and_sparse_writes(
                prepared_tokens,
                destinations,
                pair_count=pair_count,
                routed_interaction_fraction=routed_interaction_fraction,
            )
        )
        return sparse_writes.destination_writes

    def forward_capacity(
        self,
        prepared_tokens: PreparedFramedTokenInput,
        destinations: PreparedCoefficientDestinations,
        geometry: CoefficientGeometry,
        coefficient_capacity: CoefficientExecutionCapacity,
        *,
        pair_capacity: int,
        routed_interaction_fraction=None,
    ) -> MPSAEDecoderOutput:
        """Decode construction-sized token lanes through sparse writes."""

        framed = self.token_embedding(prepared_tokens)
        framed_states = self.backbone.forward_packed_capacity(
            framed.values,
            framed.attention.document_offsets,
            framed.attention.positions,
            framed.attention.active_lanes,
            causal=True,
            routed_interaction_fraction=routed_interaction_fraction,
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
            routed_position_fraction=routed_interaction_fraction,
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
            sparse_writes=sparse_writes,
        )

    def forward(
        self,
        prepared_tokens: PreparedFramedTokenInput,
        destinations: PreparedCoefficientDestinations,
        geometry: CoefficientGeometry,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
    ) -> MPSAEDecoderOutput:
        token_states, destination_features, sparse_writes = (
            self._token_states_and_sparse_writes(
                prepared_tokens,
                destinations,
                pair_count=pair_count,
                routed_interaction_fraction=routed_interaction_fraction,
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
            sparse_writes=sparse_writes,
        )


__all__ = [
    "MPSAEDecoder",
    "MPSAEDecoderOutput",
]
