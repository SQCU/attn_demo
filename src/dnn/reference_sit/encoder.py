"""Continuous SIT encoder with scale-major, Morton-minor causality."""

from typing import NamedTuple

import torch
from torch import nn
from de_fault_transformer.factorized_projection import (
    FactorizedProjectionRegularization,
    IndependentInputProjectionBank,
    Scalar2Of4OptimizerParameter,
    SharedBasisInputProjectionBank,
)
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQ,
    PackedIntegerDescriptorRows,
)
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingConfig,
    prepare_packed_literal_prefix_layout,
)

from src.data import EncoderTensorPacket

from .config import ReferenceSITConfig
from .transformer import ApproximationDetailsTransformer
from src.dnn.modules.counted_coefficient_operands_triton import (
    allocate_counted_coefficient_projection_workspace,
    channel_lane_capacity_from_detail_width,
    prepare_counted_coefficient_channel_lanes,
    reduce_counted_coefficient_channel_lanes,
    scatter_counted_projected_rows,
)
from src.dnn.modules.learned_channel_sequence import LearnedChannelSequence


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


class ContinuousSITEncoder(nn.Module):
    """Encode spectral patches in scale-major, Morton-minor causal order."""

    def __init__(
        self,
        config: ReferenceSITConfig,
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
        values = encoder_tensors.values
        valid_counts = encoder_tensors.valid_counts
        document_ids = encoder_tensors.document_ids
        scale_ids = encoder_tensors.scale_ids
        coefficient_layout_geometry = (
            encoder_tensors.coefficient_layout_geometry
        )
        source_to_sequence = encoder_tensors.source_to_sequence
        scale_offsets = encoder_tensors.scale_offsets
        logical_row_count = encoder_tensors.logical_row_count
        content_document_offsets = encoder_tensors.content_document_offsets
        metadata_rvq_values = encoder_tensors.metadata_rvq_values
        metadata_rvq_document_row_offsets = (
            encoder_tensors.metadata_rvq_document_row_offsets
        )
        metadata_rows = PackedIntegerDescriptorRows(
            values=metadata_rvq_values,
            document_row_offsets=metadata_rvq_document_row_offsets,
        )
        metadata_stage_counts = torch.full(
            (metadata_rows.values.shape[0],),
            self.config.metadata_rvq_stage_count,
            dtype=torch.int64,
            device=metadata_rows.values.device,
        )
        metadata_tokens = self.metadata_rvq(
            metadata_rows,
            metadata_stage_counts,
            torch.ones_like(metadata_stage_counts, dtype=torch.bool),
        )
        channel_lane_capacity = channel_lane_capacity_from_detail_width(
            values.shape[0],
            values.shape[1],
            self.config.patch_dimensions[1],
        )
        workspace = allocate_counted_coefficient_projection_workspace(
            values,
            row_capacity=values.shape[0],
            channel_lane_capacity=channel_lane_capacity,
            coarse_width=self.config.patch_dimensions[0],
            detail_width=self.config.patch_dimensions[1],
            projected_width=self.config.hidden_dim,
            dtype=values.dtype,
        )
        lanes = prepare_counted_coefficient_channel_lanes(
            workspace,
            values=values,
            value_source_positions=None,
            value_source_present=None,
            valid_counts=valid_counts,
            document_ids=document_ids,
            scale_ids=scale_ids,
            coefficient_layout_geometry=coefficient_layout_geometry,
            document_scale_input_scales=torch.ones(
                coefficient_layout_geometry.shape[0],
                self.config.scale_count,
                dtype=values.dtype,
                device=values.device,
            ),
            scale_offsets=scale_offsets,
            logical_row_count=logical_row_count,
        )
        projected = (
            (self.patch_embeddings[0](lanes.coarse_values), self.patch_embeddings[1](lanes.detail_values))
            if self.factorized_patch_embeddings is None
            and self.independent_patch_embeddings is None
            else (
                self.factorized_patch_embeddings(
                    (lanes.coarse_values, lanes.detail_values)
                )
                if self.factorized_patch_embeddings is not None
                else self.independent_patch_embeddings.forward_with_terminal_offsets(
                    (lanes.coarse_values, lanes.detail_values),
                    (lanes.coarse_terminal, lanes.detail_terminal),
                )
            )
        )
        channel_codes = self.channel_sequence(
            channel_lane_capacity // values.shape[0]
        )
        coarse = self.channel_sequence.interact(
            projected[0],
            channel_codes[0].index_select(0, lanes.coarse_ordinals),
        )
        detail = self.channel_sequence.interact(
            projected[1],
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
        content_states = scatter_counted_projected_rows(
            workspace,
            coarse,
            detail,
            source_to_sequence=source_to_sequence,
            scale_offsets=scale_offsets,
            detail_count=lanes.detail_row_terminal,
            logical_row_count=logical_row_count,
        )
        row_indices = torch.arange(values.shape[0], device=values.device)
        scale_sequence_indices = tuple(
            source_to_sequence[
                (row_indices >= scale_offsets[scale])
                & (row_indices < scale_offsets[scale + 1])
                & (row_indices < logical_row_count)
            ]
            for scale in range(self.config.scale_count)
        )
        metadata_layout = prepare_packed_literal_prefix_layout(
            metadata_tokens.document_token_offsets,
            content_document_offsets,
        )
        packed = self.metadata_embedding.forward_prepared(
            metadata_tokens.token_ids[
                : metadata_layout.literal_positions.shape[0]
            ],
            content_states,
            metadata_layout,
        )
        approximation_indices = torch.cat(
            (
                packed.literal_positions,
                packed.continuous_positions.index_select(
                    0,
                    scale_sequence_indices[0],
                ),
            )
        )
        detail_indices = packed.continuous_positions.index_select(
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
                    packed.continuous_positions.index_select(0, sequence_indices)
                    for sequence_indices in scale_sequence_indices
                )
                if self.config.stop_gradient_across_scale_boundaries
                else None
            ),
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
            ),
        )


__all__ = [
    "ContinuousSITEncoder",
    "ContinuousSITEncoderAuxiliaryStates",
    "ContinuousSITEncoderForward",
    "ContinuousSITEncoding",
]
