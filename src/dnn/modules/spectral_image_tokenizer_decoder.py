"""Continuous SIT decoder with scale-major, Morton-minor causality."""

from typing import NamedTuple

import torch
from torch import nn
from de_fault_transformer.factorized_projection import (
    FactorizedProjectionRegularization,
    IndependentOutputProjectionBank,
    Scalar2Of4OptimizerParameter,
    SharedBasisOutputProjectionBank,
    TiedOutputProjectionBank,
)
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingConfig,
    PackedLiteralPrefixEmbeddingResult,
    PackedLiteralPrefixInput,
)
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQTokenLayout,
)

from src.data import DecoderExecutionTensorPacket

from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_encoder import ContinuousSITEncoding
from .spectral_image_tokenizer_transformer import (
    ApproximationDetailsTransformer,
)


class ContinuousSITDecoding(NamedTuple):
    """Scale-separated reconstructed coefficient patches."""

    scale_values: tuple[torch.Tensor, ...]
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
        metadata_layout = IntegerMetadataRVQTokenLayout.from_config(
            config.metadata_rvq
        )
        self.metadata_embedding = PackedLiteralPrefixEmbedding(
            PackedLiteralPrefixEmbeddingConfig(
                vocabulary_size=metadata_layout.vocabulary_limit,
                hidden_dim=config.hidden_dim,
            ),
            device=device,
            dtype=dtype,
        )
        self.backbone = ApproximationDetailsTransformer(
            config.decoder_backbone,
            device=device,
            dtype=dtype,
        )
        self.patch_outputs = (
            nn.ModuleList(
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
            if config.projection_factorization is None
            and config.independent_projection is None
            and config.tied_projection is None
            else None
        )
        self.factorized_patch_outputs = (
            None
            if config.projection_factorization is None
            else SharedBasisOutputProjectionBank(
                config.hidden_dim,
                config.patch_dimensions,
                config.projection_factorization,
                device=device,
                dtype=dtype,
            )
        )
        self.independent_patch_outputs = (
            None
            if config.independent_projection is None
            else IndependentOutputProjectionBank(
                config.hidden_dim,
                config.patch_dimensions,
                config.independent_projection,
                device=device,
                dtype=dtype,
            )
        )
        self.tied_patch_outputs = (
            None
            if config.tied_projection is None
            else TiedOutputProjectionBank(
                config.hidden_dim,
                config.patch_dimensions,
                config.tied_projection,
                device=device,
                dtype=dtype,
            )
        )
        self.config = config

    def prepare_compiled_execution_(
        self,
        *,
        maximum_documents: int | None,
        maximum_content_events: int | None = None,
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
        dense_detail_rows = (
            None
            if maximum_documents is None
            else maximum_documents * sum(self.config.tokens_per_scale[1:])
        )
        detail_rows = (
            dense_detail_rows
            if maximum_content_events is None
            else maximum_content_events
        )
        maximum_routed_rows = (
            None
            if maximum_documents is None
            or approximation_top_k + detail_top_k == 0
            else max(
                maximum_documents
                * self.config.tokens_per_scale[0]
                * approximation_top_k,
                detail_rows * detail_top_k,
            )
        )
        self.backbone.prepare_compiled_execution_(
            maximum_routed_rows=maximum_routed_rows,
        )
        if self.factorized_patch_outputs is not None:
            self.factorized_patch_outputs.preflight(tuple(
                min(maximum_documents * tokens, maximum_content_events)
                if maximum_content_events is not None
                else maximum_documents * tokens
                for tokens in self.config.tokens_per_scale
            ))
        if self.independent_patch_outputs is not None:
            self.independent_patch_outputs.preflight(tuple(
                min(maximum_documents * tokens, maximum_content_events)
                if maximum_content_events is not None
                else maximum_documents * tokens
                for tokens in self.config.tokens_per_scale
            ))
        if self.tied_patch_outputs is not None:
            self.tied_patch_outputs.preflight(tuple(
                min(maximum_documents * tokens, maximum_content_events)
                if maximum_content_events is not None
                else maximum_documents * tokens
                for tokens in self.config.tokens_per_scale
            ))
        return self

    def update_sparse_router_bias_(self) -> None:
        self.backbone.update_sparse_router_bias_()

    def refresh_low_precision_training_state_(self) -> None:
        self.backbone.refresh_low_precision_training_state_()
        if self.factorized_patch_outputs is not None:
            self.factorized_patch_outputs.refresh_low_precision_training_state_()
        if self.independent_patch_outputs is not None:
            self.independent_patch_outputs.refresh_low_precision_training_state_()
        if self.tied_patch_outputs is not None:
            self.tied_patch_outputs.refresh_low_precision_training_state_()

    def projection_regularization(
        self,
    ) -> FactorizedProjectionRegularization:
        if self.factorized_patch_outputs is not None:
            return self.factorized_patch_outputs.projection_regularization()
        if self.independent_patch_outputs is not None:
            return self.independent_patch_outputs.projection_regularization()
        if self.tied_patch_outputs is not None:
            return self.tied_patch_outputs.projection_regularization()
        zero = self.latent_embedding.weight.new_zeros(
            (),
            dtype=torch.float32,
        )
        return FactorizedProjectionRegularization(
            total=zero,
            strips=zero,
            bases=zero,
        )

    def scalar_2of4_optimizer_parameters(
        self,
    ) -> tuple[Scalar2Of4OptimizerParameter, ...]:
        if self.factorized_patch_outputs is not None:
            return (
                self.factorized_patch_outputs
                .scalar_2of4_optimizer_parameters()
            )
        if self.independent_patch_outputs is not None:
            return (
                self.independent_patch_outputs
                .scalar_2of4_optimizer_parameters()
            )
        if self.tied_patch_outputs is not None:
            return self.tied_patch_outputs.scalar_2of4_optimizer_parameters()
        return ()

    def forward(
        self,
        encoding: ContinuousSITEncoding,
        decoder_tensors: DecoderExecutionTensorPacket,
    ) -> ContinuousSITDecoding:
        (
            _document_offsets,
            _positions,
            _content_state_indices,
            scale_sequence_indices,
        ) = decoder_tensors
        content_states = self.latent_embedding(encoding.content_latents)
        packed = self.metadata_embedding(
            PackedLiteralPrefixInput(
                literal_token_ids=encoding.metadata_token_ids,
                literal_document_offsets=(
                    encoding.metadata_document_offsets
                ),
                continuous_rows=content_states,
                continuous_document_offsets=(
                    encoding.content_document_offsets
                ),
            )
        )
        return self.forward_packed_content(
            packed,
            scale_sequence_indices,
        )

    def forward_packed_content(
        self,
        packed: PackedLiteralPrefixEmbeddingResult,
        scale_sequence_indices: tuple[torch.Tensor, ...],
    ) -> ContinuousSITDecoding:
        """Run the accepted decoder from an explicit in-channel prefix."""

        content_state_indices = packed.continuous_positions
        approximation_indices = torch.cat(
            (
                packed.literal_positions,
                content_state_indices.index_select(
                    0,
                    scale_sequence_indices[0],
                ),
            )
        )
        detail_indices = content_state_indices.index_select(
            0,
            torch.cat(scale_sequence_indices[1:]),
        )
        hidden = self.backbone(
            packed.values,
            packed.document_offsets,
            approximation_indices,
            detail_indices,
            packed.local_ordinals,
            packed.literal_positions,
            (
                tuple(
                    content_state_indices.index_select(
                        0,
                        sequence_indices,
                    )
                    for sequence_indices in scale_sequence_indices
                )
                if self.config.stop_gradient_across_scale_boundaries
                else None
            ),
        )
        content_hidden = hidden.index_select(
            0,
            content_state_indices,
        )
        scale_values = (
            tuple(
                output(
                    content_hidden.index_select(0, sequence_indices)
                )
                for output, sequence_indices in zip(
                    self.patch_outputs,
                    scale_sequence_indices,
                )
            )
            if self.factorized_patch_outputs is None
            and self.independent_patch_outputs is None
            and self.tied_patch_outputs is None
            else (
                self.factorized_patch_outputs(
                    content_hidden,
                    scale_sequence_indices,
                )
                if self.factorized_patch_outputs is not None
                else (
                    self.independent_patch_outputs(
                        content_hidden,
                        scale_sequence_indices,
                    )
                    if self.independent_patch_outputs is not None
                    else self.tied_patch_outputs(
                        content_hidden,
                        scale_sequence_indices,
                    )
                )
            )
        )
        return ContinuousSITDecoding(
            scale_values=scale_values,
            states=hidden,
        )


__all__ = [
    "ContinuousSITDecoder",
    "ContinuousSITDecoding",
]
