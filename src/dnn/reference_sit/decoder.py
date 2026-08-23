"""Continuous SIT decoder with scale-major, Morton-minor causality."""

from typing import NamedTuple

import torch
from torch import nn
from de_fault_transformer.factorized_projection import (
    FactorizedProjectionRegularization,
    IndependentOutputProjectionBank,
    Scalar2Of4OptimizerParameter,
    SharedBasisOutputProjectionBank,
)
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingConfig,
    PackedLiteralPrefixInput,
)
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQTokenLayout,
)

from src.data import DecoderExecutionTensorPacket

from .config import ReferenceSITConfig
from .encoder import ContinuousSITEncoding
from .transformer import ApproximationDetailsTransformer
from src.dnn.modules.counted_coefficient_outputs_triton import (
    allocate_counted_coefficient_output_workspace,
    prepare_counted_decoder_channel_lanes,
    scatter_counted_decoder_channel_lanes,
)
from src.dnn.modules.learned_channel_sequence import LearnedChannelSequence
from src.dnn.modules.counted_coefficient_operands_triton import (
    channel_lane_capacity_from_detail_width,
)


class ContinuousSITDecoding(NamedTuple):
    """Scale-separated reconstructed coefficient patches."""

    scale_values: tuple[torch.Tensor, ...]
    states: torch.Tensor


class ContinuousSITDecoder(nn.Module):
    """Decode each continuous token to its corresponding spectral patch."""

    def __init__(
        self,
        config: ReferenceSITConfig,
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
        self.channel_sequence = LearnedChannelSequence(
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.channel_output_bias = (
            nn.ParameterList(
                tuple(
                    nn.Parameter(torch.zeros(width, **factory))
                    for width in config.patch_dimensions
                )
            )
            if config.projection_bias
            else None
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
        if self.factorized_patch_outputs is not None:
            self.factorized_patch_outputs.preflight(tuple(
                maximum_documents * tokens
                for tokens in self.config.tokens_per_scale
            ))
        if self.independent_patch_outputs is not None:
            self.independent_patch_outputs.preflight(tuple(
                maximum_documents * tokens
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

    def projection_regularization(
        self,
    ) -> FactorizedProjectionRegularization:
        if self.factorized_patch_outputs is not None:
            return self.factorized_patch_outputs.projection_regularization()
        if self.independent_patch_outputs is not None:
            return self.independent_patch_outputs.projection_regularization()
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
        return ()

    def forward(
        self,
        encoding: ContinuousSITEncoding,
        decoder_tensors: DecoderExecutionTensorPacket,
    ) -> ContinuousSITDecoding:
        document_offsets = decoder_tensors.document_offsets
        positions = decoder_tensors.positions
        content_state_indices = decoder_tensors.content_state_indices
        scale_sequence_indices = decoder_tensors.scale_sequence_indices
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
            document_offsets,
            approximation_indices,
            detail_indices,
            positions,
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
        channel_lane_capacity = channel_lane_capacity_from_detail_width(
            decoder_tensors.source_to_sequence.shape[0],
            decoder_tensors.physical_row_width,
            self.config.patch_dimensions[1],
        )
        workspace = allocate_counted_coefficient_output_workspace(
            content_hidden,
            row_capacity=decoder_tensors.source_to_sequence.shape[0],
            channel_lane_capacity=channel_lane_capacity,
            hidden_dim=self.config.hidden_dim,
            coarse_width=self.config.patch_dimensions[0],
            detail_width=self.config.patch_dimensions[1],
            output_width=decoder_tensors.physical_row_width,
            dtype=content_hidden.dtype,
        )
        lanes = prepare_counted_decoder_channel_lanes(
            workspace,
            hidden=content_hidden,
            source_to_sequence=decoder_tensors.source_to_sequence,
            scale_offsets=decoder_tensors.scale_offsets,
            logical_row_count=decoder_tensors.logical_row_count,
            document_ids=decoder_tensors.document_ids,
            coefficient_layout_geometry=(
                decoder_tensors.coefficient_layout_geometry
            ),
        )
        channel_codes = self.channel_sequence(
            channel_lane_capacity // decoder_tensors.source_to_sequence.shape[0]
        )
        lane_hidden = (
            self.channel_sequence.interact(
                lanes.coarse_hidden,
                channel_codes[0].index_select(0, lanes.coarse_ordinals),
            ),
            self.channel_sequence.interact(
                lanes.detail_hidden,
                channel_codes[1].index_select(0, lanes.detail_ordinals),
            ),
        )
        lane_values = (
            (self.patch_outputs[0](lane_hidden[0]), self.patch_outputs[1](lane_hidden[1]))
            if self.factorized_patch_outputs is None
            and self.independent_patch_outputs is None
            else (
                self.factorized_patch_outputs(
                    torch.cat(lane_hidden),
                    (
                        torch.arange(
                            channel_lane_capacity,
                            device=content_hidden.device,
                        ),
                        torch.arange(
                            channel_lane_capacity,
                            2 * channel_lane_capacity,
                            device=content_hidden.device,
                        ),
                    ),
                )
                if self.factorized_patch_outputs is not None
                else self.independent_patch_outputs.forward_with_terminal_offsets(
                    lane_hidden,
                    (lanes.coarse_terminal, lanes.detail_terminal),
                )
            )
        )
        if self.channel_output_bias is not None:
            lane_values = (
                lane_values[0] + self.channel_output_bias[0],
                lane_values[1] + self.channel_output_bias[1],
            )
        values = scatter_counted_decoder_channel_lanes(
            workspace,
            coarse=lane_values[0],
            detail=lane_values[1],
            lanes=lanes,
        )
        row_indices = torch.arange(values.shape[0], device=values.device)
        scale_values = tuple(
            values[
                (row_indices >= decoder_tensors.scale_offsets[scale])
                & (row_indices < decoder_tensors.scale_offsets[scale + 1])
                & (row_indices < decoder_tensors.logical_row_count),
                : decoder_tensors.scale_storage_widths[scale],
            ]
            for scale in range(self.config.scale_count)
        )
        return ContinuousSITDecoding(
            scale_values=scale_values,
            states=hidden,
        )


__all__ = [
    "ContinuousSITDecoder",
    "ContinuousSITDecoding",
]
