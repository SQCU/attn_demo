"""Continuous SIT decoder with scale-major, Morton-minor causality."""

from typing import NamedTuple

import torch
from torch import nn

from src.data import SpectralPatchFraming

from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_encoder import ContinuousSITEncoding
from .spectral_image_tokenizer_transformer import (
    ApproximationDetailsTransformer,
)


class ContinuousSITDecoding(NamedTuple):
    """Scale-separated reconstructed coefficient patches."""

    scale_values: tuple[torch.Tensor, ...]
    framing: SpectralPatchFraming
    states: torch.Tensor


class ContinuousSITDecoder(nn.Module):
    """Decode each continuous token to its corresponding spectral patch."""

    def __init__(
        self,
        config: ContinuousSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.latent_embedding = nn.Linear(
            config.latent_dim,
            config.hidden_dim,
            bias=config.projection_bias,
            **factory,
        )
        if config.zero_initialize_position_embeddings:
            self.position_embedding = nn.Embedding(
                config.sequence_length,
                config.hidden_dim,
                _weight=torch.zeros(
                    config.sequence_length,
                    config.hidden_dim,
                    **factory,
                ),
            )
        else:
            self.position_embedding = nn.Embedding(
                config.sequence_length,
                config.hidden_dim,
                **factory,
            )
        self.backbone = ApproximationDetailsTransformer(
            config.decoder_backbone,
            device=device,
            dtype=dtype,
        )
        self.patch_outputs = nn.ModuleList(
            tuple(
                nn.Linear(
                    config.hidden_dim,
                    patch_dimension,
                    bias=config.projection_bias,
                    **factory,
                )
                for patch_dimension in config.patch_dimensions
            )
        )
        self.config = config

    def prepare_compiled_execution_(
        self,
        *,
        maximum_documents: int | None,
    ) -> "ContinuousSITDecoder":
        backbone = self.config.decoder_backbone
        approximation_top_k = (
            0
            if backbone.approximation_ffn is None
            else backbone.approximation_ffn.top_k
        )
        detail_top_k = (
            0
            if backbone.detail_ffn is None
            else backbone.detail_ffn.top_k
        )
        maximum_routed_rows = (
            None
            if maximum_documents is None
            or approximation_top_k + detail_top_k == 0
            else maximum_documents
            * max(
                self.config.tokens_per_scale[0] * approximation_top_k,
                sum(self.config.tokens_per_scale[1:]) * detail_top_k,
            )
        )
        self.backbone.prepare_compiled_execution_(
            maximum_routed_rows=maximum_routed_rows,
        )
        return self

    def update_sparse_router_bias_(self) -> None:
        self.backbone.update_sparse_router_bias_()

    def refresh_low_precision_training_state_(self) -> None:
        self.backbone.refresh_low_precision_training_state_()

    def forward(
        self,
        encoding: ContinuousSITEncoding,
    ) -> ContinuousSITDecoding:
        framing = encoding.framing
        states = (
            self.latent_embedding(encoding.latents)
            + self.position_embedding(framing.positions)
        )
        approximation_indices = framing.scale_sequence_indices[0]
        detail_indices = torch.cat(framing.scale_sequence_indices[1:])
        hidden = self.backbone(
            states,
            framing.document_offsets,
            approximation_indices,
            detail_indices,
        )
        return ContinuousSITDecoding(
            scale_values=tuple(
                output(
                    hidden.index_select(0, sequence_indices)
                )
                for output, sequence_indices in zip(
                    self.patch_outputs,
                    framing.scale_sequence_indices,
                )
            ),
            framing=framing,
            states=hidden,
        )


__all__ = [
    "ContinuousSITDecoder",
    "ContinuousSITDecoding",
]
