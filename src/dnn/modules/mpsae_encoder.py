"""Causal packed encoder functions for MPSAE."""

from typing import NamedTuple

import torch
from torch import nn

from de_fault_transformer.model import TransformerModel

from src.data import (
    EncoderCoefficientExecution,
    EncoderCoefficientStream,
    PackedTokenSchedule,
)
from src.data.frame_header import FRAME_HEADER_TOKEN_COUNT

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
    token_valid: torch.Tensor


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
        encoder_readout_indices: torch.Tensor,
        token_offsets: torch.Tensor,
        layout_coordinates: torch.Tensor,
    ) -> torch.Tensor:
        opportunity_layout = torch.cat(
            (
                layout_coordinates,
                token_offsets.diff().to(torch.float32).log2()[:, None],
            ),
            dim=-1,
        )
        opportunities, _, valid = (
            self.opportunity_addresses.forward_execution_capacity(
                token_offsets,
                opportunity_layout,
                encoder_readout_indices.shape[0],
                ordinal_offset=FRAME_HEADER_TOKEN_COUNT,
            )
        )
        latents = self.normalization(
            self.projection(
                coefficient_states[encoder_readout_indices]
            )
            + self.opportunity_projection(opportunities)
        )
        return torch.where(
            valid[:, None],
            latents,
            torch.zeros_like(latents),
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
        coefficients: EncoderCoefficientStream,
        schedule: PackedTokenSchedule,
        routed_interaction_fraction=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._capacity_states_and_latents(
            EncoderCoefficientExecution(
                bricks=coefficients.bricks,
                document_offsets=coefficients.document_offsets,
                layout_coordinates=coefficients.layout_coordinates,
            ),
            schedule,
            routed_interaction_fraction,
        )

    def _capacity_states_and_latents(
        self,
        coefficients: EncoderCoefficientExecution,
        schedule: PackedTokenSchedule,
        routed_interaction_fraction=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded, positions, valid = (
            self.embedding.forward_execution_capacity(
                coefficients.bricks,
                coefficients.document_offsets,
                coefficients.layout_coordinates,
            )
        )
        coefficient_states = self.backbone.forward_packed_capacity(
            embedded,
            coefficients.document_offsets,
            positions,
            valid,
            causal=True,
            routed_interaction_fraction=routed_interaction_fraction,
        )
        return (
            coefficient_states,
            self.readout(
                coefficient_states,
                schedule.encoder_readout_indices,
                schedule.token_offsets,
                coefficients.layout_coordinates,
            ),
        )

    def code_latents(
        self,
        coefficients: EncoderCoefficientStream,
        schedule: PackedTokenSchedule,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Return only normalized token latents for inference quantization."""

        _, latents = self._states_and_latents(
            coefficients,
            schedule,
            routed_interaction_fraction,
        )
        return latents

    def forward(
        self,
        coefficients: EncoderCoefficientStream,
        schedule: PackedTokenSchedule,
        routed_interaction_fraction=None,
    ) -> MPSAEEncoderOutput:
        coefficient_states, code_latents = self._states_and_latents(
            coefficients,
            schedule,
            routed_interaction_fraction,
        )
        return MPSAEEncoderOutput(
            coefficient_states=coefficient_states,
            code_latents=code_latents,
            token_offsets=schedule.token_offsets,
            token_valid=schedule.token_valid,
        )

    def forward_execution_capacity(
        self,
        coefficients: EncoderCoefficientExecution,
        schedule: PackedTokenSchedule,
        routed_interaction_fraction=None,
    ) -> MPSAEEncoderOutput:
        """Encode fixed storage with semantics defined by its packed mask."""

        coefficient_states, code_latents = (
            self._capacity_states_and_latents(
                coefficients,
                schedule,
                routed_interaction_fraction,
            )
        )
        return MPSAEEncoderOutput(
            coefficient_states=coefficient_states,
            code_latents=code_latents,
            token_offsets=schedule.token_offsets,
            token_valid=schedule.token_valid,
        )


__all__ = [
    "CausalTokenLatentReadout",
    "MPSAEEncoder",
    "MPSAEEncoderOutput",
]
