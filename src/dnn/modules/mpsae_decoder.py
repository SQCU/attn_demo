"""Position-preserving causal token decoder and block unembedding."""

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
    PreparedFramedTokenInput,
)

from .morton_embedding import PackedFramedTokenEmbedding


class MPSAEDecoderOutput(NamedTuple):
    """One reconstructed coefficient block per causal content-token state."""

    coefficients: CoefficientBatch
    token_states: torch.Tensor
    coefficient_states: torch.Tensor
    indexer_distillation: tuple


class MPSAEDecoder(nn.Module):
    """Decode each Morton-position token into the block at that same position."""

    def __init__(
        self,
        token_embedding: PackedFramedTokenEmbedding,
        backbone: TransformerModel,
        coefficient_output: nn.Linear,
    ) -> None:
        super().__init__()
        self.token_embedding = token_embedding
        self.backbone = backbone
        self.coefficient_output = coefficient_output

    def _token_states(
        self,
        prepared: PreparedFramedTokenInput,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> tuple[torch.Tensor, tuple]:
        framed = self.token_embedding(prepared)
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

    def coefficient_tensor(
        self,
        prepared: PreparedFramedTokenInput,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Return one coefficient block for every supplied content token."""

        token_states, _ = self._token_states(
            prepared,
            routed_interaction_fraction,
        )
        return self.coefficient_output(token_states)

    def forward(
        self,
        prepared: PreparedFramedTokenInput,
        geometry: CoefficientGeometry,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEDecoderOutput:
        """Return the position-aligned reconstructed coefficient document."""

        token_states, indexer_distillation = self._token_states(
            prepared,
            routed_interaction_fraction,
            capture_indexer_distillation,
        )
        live_states = token_states[: geometry.brick_count]
        return MPSAEDecoderOutput(
            coefficients=geometry.materialize(
                self.coefficient_output(live_states)
            ),
            token_states=token_states,
            coefficient_states=live_states,
            indexer_distillation=indexer_distillation,
        )


__all__ = [
    "MPSAEDecoder",
    "MPSAEDecoderOutput",
]
