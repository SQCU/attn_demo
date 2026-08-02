"""Causal packed encoder functions for MPSAE."""

from typing import NamedTuple

import torch
from torch import nn

from de_fault_transformer.model import (
    TransformerModel,
    TransformerOutputRequest,
)

from src.data import (
    EmbeddingRows,
    PackedAttentionExecution,
    PreparedEncoderInput,
)

from .morton_embedding import (
    PackedMortonFourierEmbedding,
    PackedSplitEmbedding,
)
from .normalization import RMSPostNorm


class MPSAEEncoderOutput(NamedTuple):
    """Packed coefficient states and normalized token-opportunity latents."""

    coefficient_states: torch.Tensor
    code_latents: torch.Tensor
    token_offsets: torch.Tensor
    token_execution: PackedAttentionExecution
    indexer_distillation: tuple


class CausalTokenLatentReadout(nn.Module):
    """Project causally available prefix states into one VQ coordinate system."""

    def __init__(
        self,
        model_dim: int,
        code_dim: int,
        opportunity_addresses: PackedMortonFourierEmbedding,
        *,
        bias: bool,
        eps: float,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(
            model_dim,
            code_dim,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.opportunity_addresses = opportunity_addresses
        self.opportunity_projection = nn.Linear(
            opportunity_addresses.dimension,
            code_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.normalization = RMSPostNorm(
            code_dim,
            eps=eps,
            elementwise_affine=False,
        ).to(device=device, dtype=dtype)

    def forward(
        self,
        coefficient_states: torch.Tensor,
        opportunity_rows: EmbeddingRows,
    ) -> torch.Tensor:
        return self.normalization(
            self.projection(coefficient_states)
            + self.opportunity_projection(
                self.opportunity_addresses(opportunity_rows)
            )
        )


class MPSAEEncoder(nn.Module):
    """Explored-prefix embedding, causal backbone, and latent readout."""

    def __init__(
        self,
        embedding: PackedSplitEmbedding,
        backbone: TransformerModel,
        readout: CausalTokenLatentReadout,
    ) -> None:
        super().__init__()
        self.embedding = embedding
        self.backbone = backbone
        self.readout = readout

    def _states_and_latents(
        self,
        prepared: PreparedEncoderInput,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple]:
        embedded = self.embedding(
            prepared.coefficient_values,
            prepared.coefficient_rows,
        )
        backbone_output = self.backbone.forward_packed_capacity(
            embedded,
            prepared.coefficient_attention.document_offsets,
            prepared.coefficient_attention.positions,
            prepared.coefficient_attention.active_lanes,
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
        coefficient_states = (
            backbone_output.hidden
            if capture_indexer_distillation
            else backbone_output
        )
        code_latents = self.readout(
            coefficient_states,
            prepared.opportunity_rows,
        )
        code_latents = torch.where(
            prepared.token_execution.active_lanes[:, None],
            code_latents,
            torch.zeros_like(code_latents),
        )
        return (
            coefficient_states,
            code_latents,
            (
                backbone_output.indexer_distillation
                if capture_indexer_distillation
                else ()
            ),
        )

    def code_latents(
        self,
        prepared: PreparedEncoderInput,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Return only normalized token latents for inference quantization."""

        _, latents, _ = self._states_and_latents(
            prepared,
            routed_interaction_fraction,
        )
        return latents

    def forward(
        self,
        prepared: PreparedEncoderInput,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEEncoderOutput:
        coefficient_states, code_latents, indexer_distillation = (
            self._states_and_latents(
                prepared,
                routed_interaction_fraction,
                capture_indexer_distillation,
            )
        )
        return MPSAEEncoderOutput(
            coefficient_states=coefficient_states,
            code_latents=code_latents,
            token_offsets=prepared.token_offsets,
            token_execution=prepared.token_execution,
            indexer_distillation=indexer_distillation,
        )


__all__ = [
    "CausalTokenLatentReadout",
    "MPSAEEncoder",
    "MPSAEEncoderOutput",
]
