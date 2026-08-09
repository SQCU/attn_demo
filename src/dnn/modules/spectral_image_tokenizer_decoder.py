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
from de_fault_transformer.human_sand_execution import (
    HumanSandExecutionWorkspace,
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
from .configured_projection import ConfiguredLatentEmbedding
from .spectral_image_tokenizer_encoder import ContinuousSITEncoding
from .spectral_image_tokenizer_transformer import (
    PackedCausalTransformer,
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
        self.latent_embedding = ConfiguredLatentEmbedding(
            config.latent_dim,
            config.hidden_dim,
            config.decoder_backbone.projection,
            seed_offset=10000,
            device=device,
            dtype=dtype,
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
        self.backbone = PackedCausalTransformer(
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
        maximum_sequence_rows: int | None = None,
        prepare_expert_providers: bool = True,
        human_sand_workspace: HumanSandExecutionWorkspace | None = None,
    ) -> "ContinuousSITDecoder":
        backbone = self.config.decoder_backbone
        top_k = backbone.ffn.top_k
        if maximum_sequence_rows is not None and maximum_sequence_rows <= 0:
            raise ValueError("maximum_sequence_rows must be positive")
        if maximum_sequence_rows is None:
            if maximum_documents is None or self.config.tokens_per_scale is None:
                raise ValueError(
                    "decoder execution preparation requires a sequence-row capacity"
                )
            maximum_sequence_rows = (
                maximum_documents
                * (
                    sum(self.config.tokens_per_scale)
                    + self.config.metadata_rvq_stage_count
                    + 5
                )
            )
        maximum_routed_rows = (
            maximum_sequence_rows * top_k
        )
        self.backbone.prepare_compiled_execution_(
            maximum_routed_rows=maximum_routed_rows,
            maximum_sequence_rows=maximum_sequence_rows,
            prepare_expert_providers=prepare_expert_providers,
            human_sand_workspace=human_sand_workspace,
        )
        self.latent_embedding.preflight(
            maximum_sequence_rows,
            human_sand_workspace=human_sand_workspace,
        )
        if (
            self.factorized_patch_outputs is not None
            and self.config.tokens_per_scale is not None
        ):
            self.factorized_patch_outputs.preflight(tuple(
                maximum_documents * tokens
                for tokens in self.config.tokens_per_scale
            ))
        if (
            self.independent_patch_outputs is not None
            and self.config.tokens_per_scale is not None
        ):
            self.independent_patch_outputs.preflight(tuple(
                maximum_documents * tokens
                for tokens in self.config.tokens_per_scale
            ))
        if (
            self.tied_patch_outputs is not None
            and self.config.tokens_per_scale is not None
        ):
            self.tied_patch_outputs.preflight(tuple(
                maximum_documents * tokens
                for tokens in self.config.tokens_per_scale
            ))
        return self

    def update_sparse_router_bias_(self) -> None:
        self.backbone.update_sparse_router_bias_()

    def refresh_low_precision_training_state_(self) -> None:
        self.backbone.refresh_low_precision_training_state_()
        self.latent_embedding.refresh_low_precision_training_state_()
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
        hidden = self.backbone(
            packed.values,
            packed.document_offsets,
            packed.local_ordinals,
        )
        scale_values = self.project_content_rows(
            hidden.index_select(0, content_state_indices),
            scale_sequence_indices,
        )
        return ContinuousSITDecoding(
            scale_values=scale_values,
            states=hidden,
        )

    def project_content_rows(
        self,
        content_hidden: torch.Tensor,
        type_sequence_indices: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        """Apply the configured unembedding bank by coefficient type."""

        if len(type_sequence_indices) != len(self.config.patch_dimensions):
            raise ValueError(
                "coefficient unembedding received "
                f"{len(type_sequence_indices)} types for "
                f"{len(self.config.patch_dimensions)} configured projections"
            )
        return (
            tuple(
                output(content_hidden.index_select(0, indices))
                for output, indices in zip(
                    self.patch_outputs,
                    type_sequence_indices,
                    strict=True,
                )
            )
            if self.factorized_patch_outputs is None
            and self.independent_patch_outputs is None
            and self.tied_patch_outputs is None
            else (
                self.factorized_patch_outputs(
                    content_hidden,
                    type_sequence_indices,
                )
                if self.factorized_patch_outputs is not None
                else (
                    self.independent_patch_outputs(
                        content_hidden,
                        type_sequence_indices,
                    )
                    if self.independent_patch_outputs is not None
                    else self.tied_patch_outputs(
                        content_hidden,
                        type_sequence_indices,
                    )
                )
            )
        )


__all__ = [
    "ContinuousSITDecoder",
    "ContinuousSITDecoding",
]
