"""Literal H-rank task-basis decoder for the shared SiT."""

from typing import NamedTuple

import torch
from de_fault_transformer.factorized_projection import (
    ConfiguredLatentEmbedding,
    ConfiguredProjection,
)
from de_fault_transformer.integer_metadata_rvq import IntegerMetadataRVQTokenLayout
from torch import nn
from torch.nn.attention.flex_attention import BlockMask

from src.data.model_tensor_packets import BasisDecoderTensorPacket

from .counted_document_ids import counted_document_ids
from .sparse_packed_attention import build_sparse_packed_local_causal_block_mask
from .packed_causal_transformer import (
    PackedCausalTransformer,
    PackedCausalTransformerWorkspace,
)
from .packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingResult,
    PackedLiteralPrefixInput,
)
from .task_basis_encoder import TaskBasisEncoding
from .task_basis_tokenizer_config import TaskBasisSITConfig


class PreparedTaskBasisDecoding(NamedTuple):
    packet: BasisDecoderTensorPacket
    packed: PackedLiteralPrefixEmbeddingResult
    block_mask: BlockMask


class TaskBasisDecoding(NamedTuple):
    values: torch.Tensor
    addresses: torch.Tensor
    valid_counts: torch.Tensor
    document_offsets: torch.Tensor
    states: torch.Tensor
    block_mask: BlockMask


class TaskBasisDecoder(nn.Module):
    """Recover H-rank coefficient rows from the same literal sequence."""

    def __init__(
        self,
        config: TaskBasisSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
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
            metadata_layout.vocabulary_limit,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.backbone = PackedCausalTransformer(
            config.decoder_backbone,
            device=device,
            dtype=dtype,
        )
        self.basis_row_unembedding = ConfiguredProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_unembedding,
            seed_offset=0,
            device=device,
            dtype=dtype,
        )

    def unembed_rows(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply the sole H-to-H coefficient unembedding."""

        return self.basis_row_unembedding(hidden)

    def prepare(
        self,
        encoding: TaskBasisEncoding,
        packet: BasisDecoderTensorPacket,
    ) -> PreparedTaskBasisDecoding:
        packed = self.metadata_embedding(
            PackedLiteralPrefixInput(
                literal_token_ids=encoding.metadata_token_ids,
                literal_document_offsets=encoding.metadata_document_offsets,
                continuous_rows=self.latent_embedding(encoding.content_latents),
                continuous_document_offsets=packet.content_document_offsets,
            )
        )
        document_ids = counted_document_ids(
            packed.document_offsets,
            packed.values.shape[0],
        )
        return PreparedTaskBasisDecoding(
            packet=packet,
            packed=packed,
            block_mask=build_sparse_packed_local_causal_block_mask(
                document_offsets=packed.document_offsets,
                document_ids=document_ids,
                positions=packed.local_ordinals,
                local_window=self.backbone.config.context_length,
            ),
        )

    def forward_prepared(
        self,
        prepared: PreparedTaskBasisDecoding,
        workspace: PackedCausalTransformerWorkspace,
    ) -> TaskBasisDecoding:
        hidden = self.backbone(
            prepared.packed.values,
            prepared.packed.local_ordinals,
            prepared.block_mask,
            prepared.packed.document_offsets[-1].to(torch.int32),
            workspace,
        )
        values = self.unembed_rows(
            hidden.index_select(0, prepared.packed.continuous_positions)
        )
        return TaskBasisDecoding(
            values=values,
            addresses=prepared.packet.addresses,
            valid_counts=prepared.packet.valid_counts,
            document_offsets=prepared.packet.content_document_offsets,
            states=hidden,
            block_mask=prepared.block_mask,
        )


__all__ = [
    "PreparedTaskBasisDecoding",
    "TaskBasisDecoder",
    "TaskBasisDecoding",
]
