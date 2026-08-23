"""Continuous SIT encoder with scale-major, Morton-minor causality."""

from typing import NamedTuple

import torch

from src.dnn.modules.counted_document_ids import counted_document_ids
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.factorized_projection import (
    ConfiguredProjection,
    IndependentInputProjectionBank,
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

from src.data.model_tensor_packets import EncoderTensorPacket

from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_transformer import PackedCausalTransformer
from .counted_coefficient_operands_triton import (
    CountedCoefficientProjectionWorkspace,
    allocate_counted_coefficient_projection_workspace,
    channel_lane_capacity_from_detail_width,
    prepare_counted_coefficient_channel_lanes,
    reduce_counted_coefficient_channel_lanes,
    scatter_counted_projected_rows,
)
from .learned_channel_sequence import LearnedChannelSequence
from .sparse_packed_attention import build_sparse_packed_local_causal_block_mask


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
    block_mask: BlockMask


class ContinuousSITEncoderForward(NamedTuple):
    """Transport encoding plus non-transport states used during training."""

    encoding: ContinuousSITEncoding
    auxiliary_states: ContinuousSITEncoderAuxiliaryStates


class ContinuousSITEncoderExecutionLayout(NamedTuple):
    """Static packing and attention geometry for one ragged encoder packet."""

    metadata: PackedLiteralPrefixLayout
    projected_positions: torch.Tensor
    backbone: BlockMask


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
                        bias=False,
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
            dtype=config.metadata_rvq_dtype,
        )
        self.metadata_embedding = PackedLiteralPrefixEmbedding(
            PackedLiteralPrefixEmbeddingConfig(
                vocabulary_size=self.metadata_rvq.token_layout.vocabulary_limit,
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
        self.channel_sequence = LearnedChannelSequence(
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.channel_row_bias = (
            nn.Parameter(torch.zeros(2, config.hidden_dim, **factory))
            if config.projection_bias
            else None
        )
        self.backbone = PackedCausalTransformer(
            config.encoder_backbone,
            device=device,
            dtype=dtype,
        )
        self.dense_backbone_workspace = None
        self.latent_projection = ConfiguredProjection(
            config.hidden_dim,
            config.latent_dim,
            config.encoder_backbone.projection,
            seed_offset=10000,
            device=device,
            dtype=dtype,
        )
        self.config = config

    def allocate_dense_execution_workspace_(
        self,
        row_capacity: int,
        device: torch.device | str,
    ) -> None:
        """Bind reference-only dense storage after complete model binding."""

        self.dense_backbone_workspace = self.backbone.allocate_execution_workspace(
            row_capacity=row_capacity,
            device=device,
        )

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

        metadata_rvq_values = encoder_tensors.metadata_rvq_values
        metadata_rvq_document_row_offsets = (
            encoder_tensors.metadata_rvq_document_row_offsets
        )
        metadata_rows = PackedIntegerDescriptorRows(
            values=metadata_rvq_values,
            document_row_offsets=metadata_rvq_document_row_offsets,
        )
        return self.tokenize_metadata_rows(metadata_rows)

    def tokenize_metadata_rows(
        self,
        metadata_rows: PackedIntegerDescriptorRows,
        residual_emission: torch.Tensor | None = None,
        document_stage_counts: torch.Tensor | None = None,
    ) -> PackedIntegerMetadataTokens:
        """Encode an already packed descriptor with the configured rate law.

        Every row uses the one learned RVQ grammar.  When present,
        ``document_stage_counts`` is expanded through the ragged document
        rows so prefix dropout has the same rate for every row in that
        document.  ``residual_emission`` retains the exact sparse residual
        for parser-critical rows after their active learned-stage prefix; it
        never substitutes a separate literal carrier or demotes those rows
        to zero learned stages.
        """

        values = metadata_rows.values
        stage_counts = (
            torch.full(
                (values.shape[0],),
                self.config.metadata_rvq_stage_count,
                dtype=torch.int64,
                device=values.device,
            )
            if document_stage_counts is None
            else torch.repeat_interleave(
                document_stage_counts.to(
                    device=values.device,
                    dtype=torch.int64,
                ),
                metadata_rows.document_row_offsets.diff(),
            )
        )
        exact_rows = (
            torch.full(
                (values.shape[0],),
                self.config.metadata_rvq_emit_exact_residual,
                dtype=torch.bool,
                device=values.device,
            )
            if residual_emission is None
            else residual_emission.to(device=values.device, dtype=torch.bool)
        )
        return self.metadata_rvq(
            metadata_rows,
            stage_counts,
            exact_rows,
        )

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
            encoder_tensors.content_document_offsets,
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
            encoder_tensors.source_to_sequence,
            metadata_layout,
        )

    def prepare_content_execution_layout(
        self,
        projected_positions: torch.Tensor,
        metadata_layout: PackedLiteralPrefixLayout,
    ) -> ContinuousSITEncoderExecutionLayout:
        """Prepare causal geometry for an already selected content stream."""

        document_ids = counted_document_ids(
            metadata_layout.document_offsets,
            metadata_layout.local_ordinals.shape[0],
        )
        backbone = build_sparse_packed_local_causal_block_mask(
            document_offsets=metadata_layout.document_offsets,
            document_ids=document_ids,
            positions=metadata_layout.local_ordinals,
            local_window=self.backbone.config.context_length,
        )
        return ContinuousSITEncoderExecutionLayout(
            metadata=metadata_layout,
            projected_positions=projected_positions,
            backbone=backbone,
        )

    def project_content_rows(
        self,
        scale_values: tuple[torch.Tensor, ...],
        scale_sequence_indices: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """Embed every authoritative coefficient row before optional routing."""

        projected = self.project_scale_values(scale_values)
        projected_rows = torch.cat(projected, dim=0)
        return projected_rows.new_empty(
            projected_rows.shape[0],
            self.config.hidden_dim,
        ).index_copy(
            0,
            torch.cat(scale_sequence_indices, dim=0),
            projected_rows,
        )

    def project_scale_values(
        self,
        scale_values: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        """Apply the configured coefficient embedding bank by semantic type.

        Sparse/open-depth callers use this boundary too.  They must not reach
        into one concrete bank representation: dense, factorized, independent
        2:4, and tied banks all implement the same coefficient-row operation.
        """

        if len(scale_values) != len(self.config.patch_dimensions):
            raise ValueError(
                "coefficient embedding received "
                f"{len(scale_values)} types for "
                f"{len(self.config.patch_dimensions)} configured projections"
            )
        return (
            tuple(
                projection(values)
                for projection, values in zip(
                    self.patch_embeddings,
                    scale_values,
                    strict=True,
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

    @property
    def coefficient_projection_dtype(self) -> torch.dtype:
        """Public operand dtype of the configured coefficient embedding bank."""

        return self.metadata_embedding.embedding.weight.dtype

    @property
    def maximum_single_row_metadata_token_count(self) -> int:
        """Return the configured metadata carrier width for one document."""

        if self.config.metadata_rvq_emit_exact_residual:
            return self.metadata_rvq.maximum_single_row_document_token_count
        return 4 + self.config.metadata_rvq_stage_count

    def project_counted_sparse_rows(
        self,
        workspace: CountedCoefficientProjectionWorkspace,
        *,
        values: torch.Tensor,
        value_source_positions: torch.Tensor | None = None,
        value_source_present: torch.Tensor | None = None,
        valid_counts: torch.Tensor,
        document_ids: torch.Tensor,
        scale_ids: torch.Tensor,
        coefficient_layout_geometry: torch.Tensor,
        document_scale_input_scales: torch.Tensor | None,
        source_to_sequence: torch.Tensor,
        scale_offsets: torch.Tensor,
        logical_row_count: torch.Tensor,
        source_index_base: int = 0,
    ) -> torch.Tensor:
        """Project runtime channel lanes and reduce them to brick tokens."""

        lanes = prepare_counted_coefficient_channel_lanes(
            workspace,
            values=values,
            value_source_positions=value_source_positions,
            value_source_present=value_source_present,
            valid_counts=valid_counts,
            document_ids=document_ids,
            scale_ids=scale_ids,
            coefficient_layout_geometry=coefficient_layout_geometry,
            document_scale_input_scales=document_scale_input_scales,
            scale_offsets=scale_offsets,
            logical_row_count=logical_row_count,
        )
        lane_values = (lanes.coarse_values, lanes.detail_values)
        lane_terminals = (lanes.coarse_terminal, lanes.detail_terminal)
        if self.independent_patch_embeddings is not None:
            coarse, detail = (
                self.independent_patch_embeddings.forward_with_terminal_offsets(
                    lane_values,
                    lane_terminals,
                )
            )
        elif self.factorized_patch_embeddings is not None:
            coarse, detail = self.factorized_patch_embeddings(lane_values)
        elif self.tied_patch_embeddings is not None:
            coarse, detail = self.tied_patch_embeddings(lane_values)
        else:
            coarse, detail = tuple(
                projection(values)
                for projection, values in zip(
                    self.patch_embeddings,
                    lane_values,
                    strict=True,
                )
            )
        channel_codes = self.channel_sequence(
            workspace.channel_lane_capacity // workspace.row_capacity
        )
        coarse = self.channel_sequence.interact(
            coarse,
            channel_codes[0].index_select(0, lanes.coarse_ordinals),
        )
        detail = self.channel_sequence.interact(
            detail,
            channel_codes[1].index_select(0, lanes.detail_ordinals),
        )
        coarse, detail = reduce_counted_coefficient_channel_lanes(
            workspace,
            coarse=coarse,
            detail=detail,
            coarse_rows=lanes.coarse_rows,
            detail_rows=lanes.detail_rows,
            coarse_terminal=lanes.coarse_terminal,
            detail_terminal=lanes.detail_terminal,
            row_channel_counts=lanes.row_channel_counts,
            coarse_row_terminal=scale_offsets[1],
        )
        if self.channel_row_bias is not None:
            coarse = coarse + self.channel_row_bias[0]
            detail = detail + self.channel_row_bias[1]
        return scatter_counted_projected_rows(
            workspace,
            coarse,
            detail,
            source_to_sequence=source_to_sequence,
            scale_offsets=scale_offsets,
            detail_count=lanes.detail_row_terminal,
            logical_row_count=logical_row_count,
            source_index_base=source_index_base,
        )

    def project_fixed_packet_rows(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> torch.Tensor:
        """Project one fixed-depth packed row table through runtime lanes."""

        values = encoder_tensors.values
        workspace = allocate_counted_coefficient_projection_workspace(
            values,
            row_capacity=values.shape[0],
            channel_lane_capacity=channel_lane_capacity_from_detail_width(
                values.shape[0],
                values.shape[1],
                self.config.patch_dimensions[1],
            ),
            coarse_width=self.config.patch_dimensions[0],
            detail_width=self.config.patch_dimensions[1],
            projected_width=self.config.hidden_dim,
            dtype=self.coefficient_projection_dtype,
        )
        return self.project_counted_sparse_rows(
            workspace,
            values=values,
            value_source_positions=None,
            value_source_present=None,
            valid_counts=encoder_tensors.valid_counts,
            document_ids=encoder_tensors.document_ids,
            scale_ids=encoder_tensors.scale_ids,
            coefficient_layout_geometry=(
                encoder_tensors.coefficient_layout_geometry
            ),
            document_scale_input_scales=None,
            source_to_sequence=encoder_tensors.source_to_sequence,
            scale_offsets=encoder_tensors.scale_offsets,
            logical_row_count=encoder_tensors.logical_row_count,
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
                torch.cat(scale_sequence_indices, dim=0),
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

        metadata_token_count = execution_layout.metadata.literal_positions.shape[0]
        packed = self.metadata_embedding.forward_prepared(
            metadata_tokens.token_ids[:metadata_token_count],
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

        hidden = self.backbone(
            packed.values,
            packed.local_ordinals,
            execution_layout.backbone,
            packed.document_offsets[-1].to(torch.int32),
            self.dense_backbone_workspace,
        )
        encoding = ContinuousSITEncoding(
            metadata_token_ids=metadata_tokens.token_ids[
                : packed.literal_positions.shape[0]
            ],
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
                block_mask=execution_layout.backbone,
            ),
        )

    def forward_with_prepared_execution(
        self,
        encoder_tensors: EncoderTensorPacket,
        metadata_tokens: PackedIntegerMetadataTokens,
        execution_layout: ContinuousSITEncoderExecutionLayout,
    ) -> ContinuousSITEncoderForward:
        """Run learned coefficient operations against prepared packet geometry."""

        return self.forward_projected_content_prepared(
            self.project_fixed_packet_rows(encoder_tensors),
            encoder_tensors.content_document_offsets,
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
