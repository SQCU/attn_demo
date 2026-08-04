"""Continuous SIT encoder with scale-major, Morton-minor causality."""

from typing import NamedTuple

import torch
from torch import nn
from de_fault_transformer.factorized_projection import (
    FactorizedProjectionRegularization,
    IndependentInputProjectionBank,
    SharedBasisInputProjectionBank,
)

from src.data import PackedSpectralPatches, SpectralPatchFraming

from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_transformer import (
    ApproximationDetailsTransformer,
)


class ContinuousSITEncoding(NamedTuple):
    """One continuous latent vector for every scale/Morton patch position."""

    latents: torch.Tensor
    framing: SpectralPatchFraming


class ContinuousSITEncoder(nn.Module):
    """Encode spectral patches in scale-major, Morton-minor causal order."""

    def __init__(
        self,
        config: ContinuousSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.patch_embeddings = (
            nn.ModuleList(
                tuple(
                    nn.Linear(
                        patch_dimension,
                        config.hidden_dim,
                        bias=config.projection_bias,
                        **factory,
                    )
                    for patch_dimension in config.patch_dimensions
                )
            )
            if config.projection_factorization is None
            and config.independent_projection is None
            else None
        )
        self.factorized_patch_embeddings = (
            None
            if config.projection_factorization is None
            else SharedBasisInputProjectionBank(
                config.patch_dimensions,
                config.hidden_dim,
                config.projection_factorization,
                device=device,
                dtype=dtype,
            )
        )
        self.independent_patch_embeddings = (
            None
            if config.independent_projection is None
            else IndependentInputProjectionBank(
                config.patch_dimensions,
                config.hidden_dim,
                config.independent_projection,
                device=device,
                dtype=dtype,
            )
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
            config.encoder_backbone,
            device=device,
            dtype=dtype,
        )
        self.latent_projection = nn.Linear(
            config.hidden_dim,
            config.latent_dim,
            bias=config.projection_bias,
            **factory,
        )
        self.config = config

    def prepare_compiled_execution_(
        self,
        *,
        maximum_documents: int | None,
    ) -> "ContinuousSITEncoder":
        backbone = self.config.encoder_backbone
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
        if self.factorized_patch_embeddings is not None:
            self.factorized_patch_embeddings.preflight(tuple(
                maximum_documents * tokens
                for tokens in self.config.tokens_per_scale
            ))
        if self.independent_patch_embeddings is not None:
            self.independent_patch_embeddings.preflight(tuple(
                maximum_documents * tokens
                for tokens in self.config.tokens_per_scale
            ))
        return self

    def update_sparse_router_bias_(self) -> None:
        self.backbone.update_sparse_router_bias_()

    def refresh_low_precision_training_state_(self) -> None:
        self.backbone.refresh_low_precision_training_state_()
        if self.factorized_patch_embeddings is not None:
            self.factorized_patch_embeddings.refresh_low_precision_training_state_()
        if self.independent_patch_embeddings is not None:
            self.independent_patch_embeddings.refresh_low_precision_training_state_()

    def projection_regularization(
        self,
    ) -> FactorizedProjectionRegularization:
        if self.factorized_patch_embeddings is not None:
            return self.factorized_patch_embeddings.projection_regularization()
        if self.independent_patch_embeddings is not None:
            return self.independent_patch_embeddings.projection_regularization()
        zero = self.position_embedding.weight.new_zeros(
            (),
            dtype=torch.float32,
        )
        return FactorizedProjectionRegularization(
            total=zero,
            strips=zero,
            bases=zero,
        )

    def forward(
        self,
        patches: PackedSpectralPatches,
    ) -> ContinuousSITEncoding:
        framing = patches.framing
        states = self.position_embedding(framing.positions)
        projected = (
            tuple(
                projection(values)
                for projection, values in zip(
                    self.patch_embeddings,
                    patches.scale_values,
                )
            )
            if self.factorized_patch_embeddings is None
            and self.independent_patch_embeddings is None
            else (
                self.factorized_patch_embeddings(patches.scale_values)
                if self.factorized_patch_embeddings is not None
                else self.independent_patch_embeddings(patches.scale_values)
            )
        )
        for values, sequence_indices in zip(
            projected,
            framing.scale_sequence_indices,
        ):
            states = states.index_add(
                0,
                sequence_indices,
                values,
            )
        approximation_indices = framing.scale_sequence_indices[0]
        detail_indices = torch.cat(framing.scale_sequence_indices[1:])
        hidden = self.backbone(
            states,
            framing.document_offsets,
            approximation_indices,
            detail_indices,
        )
        return ContinuousSITEncoding(
            latents=self.latent_projection(hidden),
            framing=framing,
        )


__all__ = [
    "ContinuousSITEncoder",
    "ContinuousSITEncoding",
]
