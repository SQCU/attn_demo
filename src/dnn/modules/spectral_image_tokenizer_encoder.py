"""Continuous SIT encoder with scale-major, Morton-minor causality."""

from typing import NamedTuple

import torch
from torch import nn
from de_fault_transformer.factorized_projection import (
    FactorizedProjectionRegularization,
    IndependentInputProjectionBank,
    Scalar2Of4OptimizerParameter,
    SharedBasisInputProjectionBank,
    TiedInputProjectionBank,
)
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQ,
    PackedIntegerDescriptorRows,
    PackedIntegerMetadataTokens,
)
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingConfig,
    PackedLiteralPrefixEmbeddingResult,
    PackedLiteralPrefixLayout,
    prepare_packed_literal_prefix_layout,
)

from src.data import EncoderTensorPacket

from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_transformer import (
    ApproximationDetailsExecutionLayout,
    ApproximationDetailsTransformer,
)


class ContinuousSITEncoding(NamedTuple):
    """Literal metadata tokens followed by continuous content latents."""

    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    content_latents: torch.Tensor
    content_document_offsets: torch.Tensor
    metadata_rvq_fit_loss: torch.Tensor


class ContinuousSITEncoderAuxiliaryStates(NamedTuple):
    """Early and final packed states exposed to optional generic heads."""

    embedding_states: torch.Tensor
    final_states: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    content_indices: torch.Tensor


class ContinuousSITEncoderForward(NamedTuple):
    """Transport encoding plus non-transport states used during training."""

    encoding: ContinuousSITEncoding
    auxiliary_states: ContinuousSITEncoderAuxiliaryStates


class ContinuousSITEncoderExecutionLayout(NamedTuple):
    """Static packing and attention geometry for one ragged encoder packet."""

    metadata: PackedLiteralPrefixLayout
    projected_positions: torch.Tensor
    approximation_indices: torch.Tensor
    detail_indices: torch.Tensor
    scale_frame_indices: tuple[torch.Tensor, ...] | None
    backbone: ApproximationDetailsExecutionLayout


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
            and config.tied_projection is None
            else None
        )
        self.metadata_rvq = IntegerMetadataRVQ(
            config.metadata_rvq,
            device=device,
            dtype=torch.float32,
        )
        self.metadata_embedding = PackedLiteralPrefixEmbedding(
            PackedLiteralPrefixEmbeddingConfig(
                vocabulary_size=(
                    self.metadata_rvq.token_layout.vocabulary_limit
                ),
                hidden_dim=config.hidden_dim,
            ),
            device=device,
            dtype=dtype,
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
        self.tied_patch_embeddings = (
            None
            if config.tied_projection is None
            else TiedInputProjectionBank(
                config.patch_dimensions,
                config.hidden_dim,
                config.tied_projection,
                device=device,
                dtype=dtype,
            )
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
        maximum_content_events: int | None = None,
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
        if self.factorized_patch_embeddings is not None:
            self.factorized_patch_embeddings.preflight(tuple(
                min(maximum_documents * tokens, maximum_content_events)
                if maximum_content_events is not None
                else maximum_documents * tokens
                for tokens in self.config.tokens_per_scale
            ))
        if self.independent_patch_embeddings is not None:
            self.independent_patch_embeddings.preflight(tuple(
                min(maximum_documents * tokens, maximum_content_events)
                if maximum_content_events is not None
                else maximum_documents * tokens
                for tokens in self.config.tokens_per_scale
            ))
        if self.tied_patch_embeddings is not None:
            self.tied_patch_embeddings.preflight(tuple(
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
        if self.factorized_patch_embeddings is not None:
            self.factorized_patch_embeddings.refresh_low_precision_training_state_()
        if self.independent_patch_embeddings is not None:
            self.independent_patch_embeddings.refresh_low_precision_training_state_()
        if self.tied_patch_embeddings is not None:
            self.tied_patch_embeddings.refresh_low_precision_training_state_()

    def projection_regularization(
        self,
    ) -> FactorizedProjectionRegularization:
        if self.factorized_patch_embeddings is not None:
            return self.factorized_patch_embeddings.projection_regularization()
        if self.independent_patch_embeddings is not None:
            return self.independent_patch_embeddings.projection_regularization()
        if self.tied_patch_embeddings is not None:
            return self.tied_patch_embeddings.projection_regularization()
        zero = self.latent_projection.weight.new_zeros(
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
        if self.factorized_patch_embeddings is not None:
            return (
                self.factorized_patch_embeddings
                .scalar_2of4_optimizer_parameters()
            )
        if self.independent_patch_embeddings is not None:
            return (
                self.independent_patch_embeddings
                .scalar_2of4_optimizer_parameters()
            )
        if self.tied_patch_embeddings is not None:
            return self.tied_patch_embeddings.scalar_2of4_optimizer_parameters()
        return ()

    def forward(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> ContinuousSITEncoding:
        return self.forward_with_auxiliary(encoder_tensors).encoding

    def forward_with_auxiliary(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> ContinuousSITEncoderForward:
        return self.forward_with_tokenized_metadata(
            encoder_tensors,
            self.tokenize_metadata(encoder_tensors),
        )

    def tokenize_metadata(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> PackedIntegerMetadataTokens:
        """Encode the short literal frame outside repeated trunk execution."""

        (
            _scale_values,
            _content_document_offsets,
            _scale_sequence_indices,
            metadata_rvq_values,
            metadata_rvq_document_row_offsets,
        ) = encoder_tensors
        metadata_rows = PackedIntegerDescriptorRows(
            values=metadata_rvq_values,
            document_row_offsets=metadata_rvq_document_row_offsets,
        )
        return self.tokenize_metadata_rows(metadata_rows)

    def tokenize_metadata_rows(
        self,
        metadata_rows: PackedIntegerDescriptorRows,
    ) -> PackedIntegerMetadataTokens:
        """Encode an already packed descriptor with the configured rate law."""

        metadata_stage_counts = (
            self._rate_adaptive_metadata_stage_counts(metadata_rows)
            if self.config.metadata_rvq_rate_adaptive_stages
            else torch.full(
                (metadata_rows.values.shape[0],),
                self.config.metadata_rvq_stage_count,
                dtype=torch.int64,
                device=metadata_rows.values.device,
            )
        )
        return self.metadata_rvq(
            metadata_rows,
            metadata_stage_counts,
        )

    def _rate_adaptive_metadata_stage_counts(
        self,
        metadata_rows: PackedIntegerDescriptorRows,
    ) -> torch.Tensor:
        """Use a learned stage only when it shortens the exact row stream."""

        row_lengths = []
        with torch.no_grad():
            for stage_count in range(
                self.config.metadata_rvq_stage_count + 1
            ):
                candidate = self.metadata_rvq(
                    metadata_rows,
                    torch.full(
                        (metadata_rows.values.shape[0],),
                        stage_count,
                        dtype=torch.int64,
                        device=metadata_rows.values.device,
                    ),
                )
                row_lengths.append(
                    candidate.row_token_ends
                    - candidate.row_token_starts
                )
        return torch.stack(tuple(row_lengths), dim=-1).argmin(dim=-1)

    def initialize_metadata_rvq_from_rows_(
        self,
        metadata_rvq_values: torch.Tensor,
    ) -> None:
        """Seed exact row atoms so random padding never becomes metadata."""

        if not self.config.metadata_rvq_data_supported_initialization:
            return
        codebooks = self.metadata_rvq.codebooks
        unique_rows = torch.unique(
            metadata_rvq_values,
            dim=0,
        ).to(
                device=codebooks[0].device,
                dtype=codebooks[0].dtype,
        )
        with torch.no_grad():
            for codebook in codebooks:
                codebook.zero_()
            copied = min(unique_rows.shape[0], codebooks[0].shape[0])
            codebooks[0][:copied].copy_(unique_rows[:copied])

    def forward_with_tokenized_metadata(
        self,
        encoder_tensors: EncoderTensorPacket,
        metadata_tokens: PackedIntegerMetadataTokens,
    ) -> ContinuousSITEncoderForward:
        """Run the coefficient encoder from an exact literal metadata frame."""

        return self.forward_with_prepared_metadata(
            encoder_tensors,
            metadata_tokens,
            self.prepare_tokenized_metadata_layout(
                encoder_tensors,
                metadata_tokens,
            ),
        )

    def prepare_tokenized_metadata_layout(
        self,
        encoder_tensors: EncoderTensorPacket,
        metadata_tokens: PackedIntegerMetadataTokens,
    ) -> PackedLiteralPrefixLayout:
        """Prepare dynamic literal/content interleave geometry once."""

        return prepare_packed_literal_prefix_layout(
            metadata_tokens.document_token_offsets,
            encoder_tensors[1],
        )

    def forward_with_prepared_metadata(
        self,
        encoder_tensors: EncoderTensorPacket,
        metadata_tokens: PackedIntegerMetadataTokens,
        metadata_layout: PackedLiteralPrefixLayout,
    ) -> ContinuousSITEncoderForward:
        """Run only learned coefficient operations on prepared packing."""

        return self.forward_with_prepared_execution(
            encoder_tensors,
            metadata_tokens,
            self.prepare_execution_layout(
                encoder_tensors,
                metadata_layout,
            ),
        )

    def prepare_execution_layout(
        self,
        encoder_tensors: EncoderTensorPacket,
        metadata_layout: PackedLiteralPrefixLayout,
    ) -> ContinuousSITEncoderExecutionLayout:
        """Prepare all packet-dependent packing and causal geometry once."""

        return self.prepare_content_execution_layout(
            encoder_tensors[2],
            metadata_layout,
        )

    def prepare_content_execution_layout(
        self,
        scale_sequence_indices: tuple[torch.Tensor, ...],
        metadata_layout: PackedLiteralPrefixLayout,
    ) -> ContinuousSITEncoderExecutionLayout:
        """Prepare causal geometry for an already selected content stream."""

        approximation_indices = torch.cat(
            (
                metadata_layout.literal_positions,
                metadata_layout.continuous_positions.index_select(
                    0,
                    scale_sequence_indices[0],
                ),
            )
        )
        detail_indices = metadata_layout.continuous_positions.index_select(
            0,
            torch.cat(scale_sequence_indices[1:]),
        )
        scale_frame_indices = (
            tuple(
                metadata_layout.continuous_positions.index_select(
                    0,
                    sequence_indices,
                )
                for sequence_indices in scale_sequence_indices
            )
            if self.config.stop_gradient_across_scale_boundaries
            else None
        )
        backbone = self.backbone.prepare_execution_layout(
            document_offsets=metadata_layout.document_offsets,
            positions=metadata_layout.local_ordinals,
            persistent_indices=metadata_layout.literal_positions,
            scale_frame_indices=scale_frame_indices,
        )
        return ContinuousSITEncoderExecutionLayout(
            metadata=metadata_layout,
            projected_positions=torch.cat(scale_sequence_indices, dim=0),
            approximation_indices=approximation_indices,
            detail_indices=detail_indices,
            scale_frame_indices=scale_frame_indices,
            backbone=backbone,
        )

    def project_content_rows(
        self,
        scale_values: tuple[torch.Tensor, ...],
        scale_sequence_indices: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """Embed every authoritative coefficient row before optional routing."""

        projected = (
            tuple(
                projection(values)
                for projection, values in zip(
                    self.patch_embeddings,
                    scale_values,
                )
            )
            if self.factorized_patch_embeddings is None
            and self.independent_patch_embeddings is None
            and self.tied_patch_embeddings is None
            else (
                self.factorized_patch_embeddings(scale_values)
                if self.factorized_patch_embeddings is not None
                else (
                    self.independent_patch_embeddings(scale_values)
                    if self.independent_patch_embeddings is not None
                    else self.tied_patch_embeddings(scale_values)
                )
            )
        )
        projected_rows = torch.cat(projected, dim=0)
        return projected_rows.new_empty(
            projected_rows.shape[0],
            self.config.hidden_dim,
        ).index_copy(
            0,
            torch.cat(scale_sequence_indices, dim=0),
            projected_rows,
        )

    def forward_projected_content(
        self,
        content_states: torch.Tensor,
        content_document_offsets: torch.Tensor,
        scale_sequence_indices: tuple[torch.Tensor, ...],
        metadata_tokens: PackedIntegerMetadataTokens,
    ) -> ContinuousSITEncoderForward:
        """Run the encoder trunk on a selected packed content subsequence."""

        metadata_layout = prepare_packed_literal_prefix_layout(
            metadata_tokens.document_token_offsets,
            content_document_offsets,
        )
        return self.forward_projected_content_prepared(
            content_states,
            content_document_offsets,
            metadata_tokens,
            self.prepare_content_execution_layout(
                scale_sequence_indices,
                metadata_layout,
            ),
        )

    def forward_projected_content_prepared(
        self,
        content_states: torch.Tensor,
        content_document_offsets: torch.Tensor,
        metadata_tokens: PackedIntegerMetadataTokens,
        execution_layout: ContinuousSITEncoderExecutionLayout,
    ) -> ContinuousSITEncoderForward:
        """Run learned trunk operations on already embedded content rows."""

        packed = self.metadata_embedding.forward_prepared(
            metadata_tokens.token_ids,
            content_states,
            execution_layout.metadata,
        )
        return self.forward_packed_content_prepared(
            packed,
            content_document_offsets,
            metadata_tokens,
            execution_layout,
        )

    def forward_packed_content_prepared(
        self,
        packed: PackedLiteralPrefixEmbeddingResult,
        content_document_offsets: torch.Tensor,
        metadata_tokens: PackedIntegerMetadataTokens,
        execution_layout: ContinuousSITEncoderExecutionLayout,
    ) -> ContinuousSITEncoderForward:
        """Run the accepted trunk on an explicitly in-channel prefix."""

        hidden = self.backbone.forward_prepared(
            packed.values,
            execution_layout.approximation_indices,
            execution_layout.detail_indices,
            packed.local_ordinals,
            execution_layout.backbone,
        )
        encoding = ContinuousSITEncoding(
            metadata_token_ids=metadata_tokens.token_ids,
            metadata_document_offsets=(
                metadata_tokens.document_token_offsets
            ),
            content_latents=self.latent_projection(
                hidden.index_select(0, packed.continuous_positions)
            ),
            content_document_offsets=content_document_offsets,
            metadata_rvq_fit_loss=metadata_tokens.codebook_fit_loss,
        )
        return ContinuousSITEncoderForward(
            encoding=encoding,
            auxiliary_states=ContinuousSITEncoderAuxiliaryStates(
                embedding_states=packed.values,
                final_states=hidden,
                document_offsets=packed.document_offsets,
                positions=packed.local_ordinals,
                content_indices=packed.continuous_positions,
            ),
        )

    def forward_with_prepared_execution(
        self,
        encoder_tensors: EncoderTensorPacket,
        metadata_tokens: PackedIntegerMetadataTokens,
        execution_layout: ContinuousSITEncoderExecutionLayout,
    ) -> ContinuousSITEncoderForward:
        """Run learned coefficient operations against prepared packet geometry."""

        (
            scale_values,
            content_document_offsets,
            scale_sequence_indices,
            _metadata_rvq_values,
            _metadata_rvq_document_row_offsets,
        ) = encoder_tensors
        return self.forward_projected_content_prepared(
            self.project_content_rows(
                scale_values,
                scale_sequence_indices,
            ),
            content_document_offsets,
            metadata_tokens,
            execution_layout,
        )


__all__ = [
    "ContinuousSITEncoder",
    "ContinuousSITEncoderAuxiliaryStates",
    "ContinuousSITEncoderExecutionLayout",
    "ContinuousSITEncoderForward",
    "ContinuousSITEncoding",
]
