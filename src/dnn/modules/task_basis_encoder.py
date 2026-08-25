"""Literal task-basis encoder for the shared H-rank SiT."""

from typing import NamedTuple

import torch
from de_fault_transformer.factorized_projection import ConfiguredProjection
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQ,
    PackedIntegerDescriptorRows,
    PackedIntegerMetadataTokens,
)
from torch import nn
from torch.nn.attention.flex_attention import BlockMask

from src.data.model_tensor_packets import BasisEncoderTensorPacket

from .counted_document_ids import counted_document_ids
from .sparse_packed_attention import build_sparse_packed_local_causal_block_mask
from .packed_causal_transformer import (
    PackedCausalTransformer,
    PackedCausalTransformerWorkspace,
)
from .packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingResult,
    prepare_packed_literal_prefix_layout,
)
from .task_basis_tokenizer_config import TaskBasisSITConfig


class TaskBasisEncoding(NamedTuple):
    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    content_latents: torch.Tensor
    content_document_offsets: torch.Tensor
    metadata_rvq_fit_loss: torch.Tensor


class PreparedTaskBasisEncoding(NamedTuple):
    metadata_tokens: PackedIntegerMetadataTokens
    packed: PackedLiteralPrefixEmbeddingResult
    content_document_offsets: torch.Tensor
    block_mask: BlockMask


class TaskBasisEncoderOutput(NamedTuple):
    encoding: TaskBasisEncoding
    states: torch.Tensor
    block_mask: BlockMask


class TaskBasisEncoder(nn.Module):
    """Map literal metadata and compact basis rows into one H-rank sequence."""

    def __init__(
        self,
        config: TaskBasisSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.metadata_rvq = IntegerMetadataRVQ(
            config.metadata_rvq,
            device=device,
            dtype=config.metadata_rvq_dtype,
        )
        self.metadata_embedding = PackedLiteralPrefixEmbedding(
            self.metadata_rvq.token_layout.vocabulary_limit,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.basis_row_embedding = ConfiguredProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_embedding,
            seed_offset=0,
            device=device,
            dtype=dtype,
        )
        self.backbone = PackedCausalTransformer(
            config.encoder_backbone,
            device=device,
            dtype=dtype,
        )
        self.latent_projection = ConfiguredProjection(
            config.hidden_dim,
            config.latent_dim,
            config.encoder_backbone.projection,
            seed_offset=10000,
            device=device,
            dtype=dtype,
        )
        self.config = config

    def embed_rows(self, packet: BasisEncoderTensorPacket) -> torch.Tensor:
        """Apply the sole H-to-H coefficient embedding without type dispatch."""

        return self.embed_row_values(packet.values)

    def embed_row_values(self, values: torch.Tensor) -> torch.Tensor:
        """Zero-extend compact coefficients exactly at the model boundary."""

        return self.basis_row_embedding(
            torch.nn.functional.pad(
                values.to(dtype=self.basis_row_embedding.weight.dtype),
                (0, self.config.hidden_dim - values.shape[1]),
            )
        )

    def tokenize_metadata_img(
        self,
        packet: BasisEncoderTensorPacket,
    ) -> PackedIntegerMetadataTokens:
        rows = PackedIntegerDescriptorRows(
            values=packet.metadata_img_values,
            document_row_offsets=packet.metadata_img_document_row_offsets,
        )
        row_count = rows.values.shape[0]
        return self.metadata_rvq(
            rows,
            torch.full(
                (row_count,),
                self.config.metadata_rvq_stage_count,
                dtype=torch.int64,
                device=rows.values.device,
            ),
            torch.full(
                (row_count,),
                self.config.metadata_rvq_emit_exact_residual,
                dtype=torch.bool,
                device=rows.values.device,
            ),
        )

    def prepare(
        self,
        packet: BasisEncoderTensorPacket,
    ) -> PreparedTaskBasisEncoding:
        """Compile literal prefix and attention operands before trunk execution."""

        metadata = self.tokenize_metadata_img(packet)
        layout = prepare_packed_literal_prefix_layout(
            metadata.document_token_offsets,
            packet.content_document_offsets,
        )
        packed = self.metadata_embedding.forward_prepared(
            metadata.token_ids[: layout.literal_positions.shape[0]],
            self.embed_rows(packet),
            layout,
        )
        document_ids = counted_document_ids(
            packed.document_offsets,
            packed.values.shape[0],
        )
        return PreparedTaskBasisEncoding(
            metadata_tokens=metadata,
            packed=packed,
            content_document_offsets=packet.content_document_offsets,
            block_mask=build_sparse_packed_local_causal_block_mask(
                document_offsets=packed.document_offsets,
                document_ids=document_ids,
                positions=packed.local_ordinals,
                local_window=self.backbone.config.context_length,
            ),
        )

    def forward_prepared(
        self,
        prepared: PreparedTaskBasisEncoding,
        workspace: PackedCausalTransformerWorkspace,
    ) -> TaskBasisEncoderOutput:
        hidden = self.backbone(
            prepared.packed.values,
            prepared.packed.local_ordinals,
            prepared.block_mask,
            prepared.packed.document_offsets[-1].to(torch.int32),
            workspace,
        )
        content_states = hidden.index_select(
            0,
            prepared.packed.continuous_positions,
        )
        return TaskBasisEncoderOutput(
            encoding=TaskBasisEncoding(
                metadata_token_ids=prepared.metadata_tokens.token_ids[
                    : prepared.packed.literal_positions.shape[0]
                ],
                metadata_document_offsets=(
                    prepared.metadata_tokens.document_token_offsets
                ),
                content_latents=self.latent_projection(content_states),
                content_document_offsets=prepared.content_document_offsets,
                metadata_rvq_fit_loss=(
                    prepared.metadata_tokens.codebook_fit_loss
                ),
            ),
            states=hidden,
            block_mask=prepared.block_mask,
        )

    def decode_metadata_img(
        self,
        encoding: TaskBasisEncoding,
    ) -> PackedIntegerDescriptorRows:
        return self.metadata_rvq.decode(
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
        )


__all__ = [
    "PreparedTaskBasisEncoding",
    "TaskBasisEncoder",
    "TaskBasisEncoderOutput",
    "TaskBasisEncoding",
]
