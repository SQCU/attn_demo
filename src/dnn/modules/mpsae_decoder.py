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
)

from .morton_embedding import (
    PackedMortonFourierEmbedding,
    PackedSplitEmbedding,
)


class MPSAEDecoderOutput(NamedTuple):
    """Complete Morton coefficient documents and their routed write relation."""

    coefficients: CoefficientBatch
    token_states: torch.Tensor
    sparse_writes: SparseCrossWriteOutput


class MPSAEDecoder(nn.Module):
    """Categorical-row embedding, causal backbone, and sparse unembedding."""

    def __init__(
        self,
        token_embedding: PackedSplitEmbedding,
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
        token_vectors: torch.Tensor,
        token_offsets: torch.Tensor,
        geometry: CoefficientGeometry,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
    ) -> tuple[torch.Tensor, SparseCrossWriteOutput]:
        embedded, positions, token_valid = (
            self.token_embedding.forward_execution_capacity(
                token_vectors,
                token_offsets,
                geometry.layout_coordinates,
            )
        )
        token_states = self.backbone.forward_packed_capacity(
            embedded,
            token_offsets,
            positions,
            token_valid,
            causal=True,
            routed_interaction_fraction=routed_interaction_fraction,
        )
        destination_features = self.coefficient_addresses(
            geometry.document_offsets,
            geometry.layout_coordinates,
            geometry.brick_count,
        )
        sparse_writes = self.coefficient_write(
            token_states,
            token_offsets,
            destination_features,
            geometry.document_offsets,
            pair_count=pair_count,
        )
        return token_states, sparse_writes

    def coefficient_tensor(
        self,
        token_vectors: torch.Tensor,
        token_offsets: torch.Tensor,
        geometry: CoefficientGeometry,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Return only packed reconstructed coefficient bricks for serving."""

        _, sparse_writes = self._token_states_and_sparse_writes(
            token_vectors,
            token_offsets,
            geometry,
            pair_count=pair_count,
            routed_interaction_fraction=routed_interaction_fraction,
        )
        return sparse_writes.destination_writes

    def forward_capacity(
        self,
        token_vectors: torch.Tensor,
        token_offsets: torch.Tensor,
        token_valid: torch.Tensor,
        geometry: CoefficientGeometry,
        coefficient_capacity: CoefficientExecutionCapacity,
        *,
        pair_capacity: int,
        routed_interaction_fraction=None,
    ) -> MPSAEDecoderOutput:
        """Decode construction-sized token lanes with masked sparse writes."""

        embedded, positions, _ = (
            self.token_embedding.forward_execution_capacity(
                token_vectors,
                token_offsets,
                geometry.layout_coordinates,
            )
        )
        embedded = torch.where(
            token_valid[:, None],
            embedded,
            torch.zeros_like(embedded),
        )
        token_states = self.backbone.forward_packed_capacity(
            embedded,
            token_offsets,
            positions,
            token_valid,
            causal=True,
            routed_interaction_fraction=routed_interaction_fraction,
        )
        destination_features = self.coefficient_addresses(
            coefficient_capacity.document_offsets,
            geometry.layout_coordinates,
            coefficient_capacity.brick_capacity,
        )
        sparse_writes = self.coefficient_write.forward_capacity(
            token_states,
            token_offsets,
            token_valid,
            destination_features,
            coefficient_capacity.document_offsets,
            coefficient_capacity.document_counts,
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
            sparse_writes=sparse_writes,
        )

    def forward(
        self,
        token_vectors: torch.Tensor,
        token_offsets: torch.Tensor,
        geometry: CoefficientGeometry,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
    ) -> MPSAEDecoderOutput:
        token_states, sparse_writes = self._token_states_and_sparse_writes(
            token_vectors,
            token_offsets,
            geometry,
            pair_count=pair_count,
            routed_interaction_fraction=routed_interaction_fraction,
        )
        return MPSAEDecoderOutput(
            coefficients=geometry.materialize(
                sparse_writes.destination_writes
            ),
            token_states=token_states,
            sparse_writes=sparse_writes,
        )


__all__ = [
    "MPSAEDecoder",
    "MPSAEDecoderOutput",
]
