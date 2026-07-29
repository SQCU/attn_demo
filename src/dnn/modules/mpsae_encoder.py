"""Causal packed encoder functions for MPSAE."""

from typing import NamedTuple

import torch
from torch import nn

from de_fault_transformer.model import TransformerModel

from src.data import CoefficientBatch, PackedTokenSchedule

from .morton_embedding import PackedSplitEmbedding
from .normalization import RMSPostNorm


class MPSAEEncoderOutput(NamedTuple):
    """Packed coefficient states and normalized token-opportunity latents."""

    coefficient_states: torch.Tensor
    code_latents: torch.Tensor
    token_offsets: torch.Tensor


class CausalTokenLatentReadout(nn.Module):
    """Project causally available prefix states into one VQ coordinate system."""

    def __init__(
        self,
        model_dim: int,
        code_dim: int,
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
        self.normalization = RMSPostNorm(
            code_dim,
            eps=eps,
            elementwise_affine=False,
        ).to(device=device, dtype=dtype)

    def forward(
        self,
        coefficient_states: torch.Tensor,
        coefficient_indices: torch.Tensor,
    ) -> torch.Tensor:
        return self.normalization(
            self.projection(coefficient_states[coefficient_indices])
        )


class MPSAEEncoder(nn.Module):
    """Complete-coefficient embedding, causal backbone, and latent readout."""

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

    def forward(
        self,
        coefficients: CoefficientBatch,
        schedule: PackedTokenSchedule,
    ) -> MPSAEEncoderOutput:
        embedded = self.embedding(
            coefficients.bricks,
            coefficients.document_offsets,
            coefficients.layout_coordinates,
        )
        coefficient_states = self.backbone.forward_packed(
            embedded,
            coefficients.document_offsets,
            causal=True,
        )
        return MPSAEEncoderOutput(
            coefficient_states=coefficient_states,
            code_latents=self.readout(
                coefficient_states,
                schedule.coefficient_indices,
            ),
            token_offsets=schedule.token_offsets,
        )


__all__ = [
    "CausalTokenLatentReadout",
    "MPSAEEncoder",
    "MPSAEEncoderOutput",
]
