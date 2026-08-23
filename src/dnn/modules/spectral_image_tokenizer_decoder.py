"""Continuous SIT decoder with scale-major, Morton-minor causality."""

from typing import NamedTuple

import torch

from src.dnn.modules.counted_document_ids import counted_document_ids
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.factorized_projection import (
    ConfiguredLatentEmbedding,
    IndependentOutputProjectionBank,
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

from src.data.model_tensor_packets import DecoderExecutionTensorPacket

from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_encoder import ContinuousSITEncoding
from .spectral_image_tokenizer_transformer import (
    PackedCausalTransformer,
)
from .sparse_packed_attention import build_sparse_packed_local_causal_block_mask
from .counted_coefficient_outputs_triton import (
    CountedCoefficientOutputWorkspace,
    allocate_counted_coefficient_output_workspace,
    prepare_counted_decoder_channel_lanes,
    scatter_counted_decoder_channel_lanes,
)
from .counted_coefficient_operands_triton import (
    channel_lane_capacity_from_detail_width,
)
from .learned_channel_sequence import LearnedChannelSequence


class ContinuousSITDecoding(NamedTuple):
    """Scale-separated reconstructed coefficient patches."""

    scale_values: tuple[torch.Tensor, ...]
    states: torch.Tensor
    block_mask: BlockMask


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
        self.dense_backbone_workspace = None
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

    def allocate_dense_execution_workspace_(
        self, device: torch.device | str
    ) -> None:
        """Bind reference-only dense storage after complete model binding."""

        self.dense_backbone_workspace = self.backbone.allocate_execution_workspace(
            row_capacity=self.config.decoder_backbone.context_length,
            device=device,
        )

    @property
    def coefficient_projection_dtype(self) -> torch.dtype:
        """Return the configured coefficient projection operand dtype."""

        return self.metadata_embedding.embedding.weight.dtype

    def forward(
        self,
        encoding: ContinuousSITEncoding,
        decoder_tensors: DecoderExecutionTensorPacket,
    ) -> ContinuousSITDecoding:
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
            decoder_tensors,
        )

    def forward_packed_content(
        self,
        packed: PackedLiteralPrefixEmbeddingResult,
        decoder_tensors: DecoderExecutionTensorPacket,
    ) -> ContinuousSITDecoding:
        """Run the accepted decoder from an explicit in-channel prefix."""

        content_state_indices = packed.continuous_positions
        document_ids = counted_document_ids(
            packed.document_offsets,
            packed.values.shape[0],
        )
        block_mask = build_sparse_packed_local_causal_block_mask(
            document_offsets=packed.document_offsets,
            document_ids=document_ids,
            positions=packed.local_ordinals,
            local_window=self.backbone.config.context_length,
        )
        hidden = self.backbone(
            packed.values,
            packed.local_ordinals,
            block_mask,
            packed.document_offsets[-1].to(torch.int32),
            self.dense_backbone_workspace,
        )
        values = self.project_fixed_packet_rows(
            hidden.index_select(0, content_state_indices),
            decoder_tensors,
        )
        return ContinuousSITDecoding(
            scale_values=tuple(
                values[
                    decoder_tensors.scale_offsets[scale] : decoder_tensors.scale_offsets[
                        scale + 1
                    ],
                    : decoder_tensors.scale_storage_widths[scale],
                ]
                for scale in range(len(decoder_tensors.scale_sequence_indices))
            ),
            states=hidden,
            block_mask=block_mask,
        )

    def project_fixed_packet_rows(
        self,
        content_hidden: torch.Tensor,
        decoder_tensors: DecoderExecutionTensorPacket,
    ) -> torch.Tensor:
        """Recover compact cell-major rows from the learned metadata layout."""

        workspace = allocate_counted_coefficient_output_workspace(
            content_hidden,
            row_capacity=content_hidden.shape[0],
            channel_lane_capacity=channel_lane_capacity_from_detail_width(
                content_hidden.shape[0],
                decoder_tensors.physical_row_width,
                self.config.patch_dimensions[1],
            ),
            hidden_dim=self.config.hidden_dim,
            coarse_width=self.config.patch_dimensions[0],
            detail_width=self.config.patch_dimensions[1],
            output_width=decoder_tensors.physical_row_width,
            dtype=self.coefficient_projection_dtype,
        )
        return self.project_counted_sparse_rows(
            workspace,
            content_hidden,
            source_to_sequence=decoder_tensors.source_to_sequence,
            scale_offsets=decoder_tensors.scale_offsets,
            logical_row_count=decoder_tensors.logical_row_count,
            document_ids=decoder_tensors.document_ids,
            coefficient_layout_geometry=(
                decoder_tensors.coefficient_layout_geometry
            ),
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

    def project_counted_sparse_rows(
        self,
        workspace: CountedCoefficientOutputWorkspace,
        hidden: torch.Tensor,
        *,
        source_to_sequence: torch.Tensor,
        scale_offsets: torch.Tensor,
        logical_row_count: torch.Tensor,
        document_ids: torch.Tensor,
        coefficient_layout_geometry: torch.Tensor,
    ) -> torch.Tensor:
        """Expand brick states over runtime channels and scatter compact rows."""

        lanes = prepare_counted_decoder_channel_lanes(
            workspace,
            hidden=hidden,
            source_to_sequence=source_to_sequence,
            scale_offsets=scale_offsets,
            logical_row_count=logical_row_count,
            document_ids=document_ids,
            coefficient_layout_geometry=coefficient_layout_geometry,
        )
        channel_codes = self.channel_sequence(
            workspace.channel_lane_capacity // workspace.row_capacity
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
        if self.independent_patch_outputs is not None:
            coarse, detail = self.independent_patch_outputs.forward_with_terminal_offsets(
                lane_hidden,
                (lanes.coarse_terminal, lanes.detail_terminal),
            )
        elif self.patch_outputs is not None:
            coarse, detail = tuple(
                projection(values)
                for projection, values in zip(
                    self.patch_outputs,
                    lane_hidden,
                    strict=True,
                )
            )
        else:
            output_bank = (
                self.factorized_patch_outputs
                if self.factorized_patch_outputs is not None
                else self.tied_patch_outputs
            )
            coarse, detail = output_bank(
                torch.cat(lane_hidden, dim=0),
                (
                    torch.arange(
                        workspace.channel_lane_capacity,
                        device=hidden.device,
                    ),
                    torch.arange(
                        workspace.channel_lane_capacity,
                        device=hidden.device,
                    )
                    + workspace.channel_lane_capacity,
                ),
            )
        if self.channel_output_bias is not None:
            coarse = coarse + self.channel_output_bias[0]
            detail = detail + self.channel_output_bias[1]
        return scatter_counted_decoder_channel_lanes(
            workspace,
            coarse=coarse,
            detail=detail,
            lanes=lanes,
        )


__all__ = [
    "ContinuousSITDecoder",
    "ContinuousSITDecoding",
]
