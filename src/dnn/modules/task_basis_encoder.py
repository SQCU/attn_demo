"""Literal task-basis encoder for the shared H-rank SiT."""

from typing import NamedTuple

import torch
from de_fault_transformer.factorized_projection import ConfiguredProjection
from de_fault_transformer.integer_metadata_rvq import IntegerMetadataRVQ
from torch import nn
from torch.nn.attention.flex_attention import BlockMask

from .packed_causal_transformer import PackedCausalTransformer
from .packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingResult,
)
from .task_basis_tokenizer_config import TaskBasisSITConfig
from .task_basis_graph_field_rvq import GraphFieldResidualVQ
from .task_basis_metadata_types import PackedTaskBasisMetadataTokens


class TaskBasisEncoding(NamedTuple):
    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    content_latents: torch.Tensor
    geometry_rvq_fit_loss: torch.Tensor
    sparsity_rvq_fit_loss: torch.Tensor
    intrinsic_sparsity_field_loss: torch.Tensor
    realized_support_loss: torch.Tensor


class PreparedTaskBasisEncoding(NamedTuple):
    metadata_tokens: PackedTaskBasisMetadataTokens
    packed: PackedLiteralPrefixEmbeddingResult
    content_document_offsets: torch.Tensor
    geometry_rvq_fit_loss: torch.Tensor
    sparsity_rvq_fit_loss: torch.Tensor
    intrinsic_sparsity_field_loss: torch.Tensor
    realized_support_loss: torch.Tensor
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
        self.intrinsic_sparsity_rvq = GraphFieldResidualVQ(
            config.intrinsic_sparsity_rvq,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.realized_sparsity_rvq = GraphFieldResidualVQ(
            config.realized_sparsity_rvq,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.metadata_embedding = PackedLiteralPrefixEmbedding(
            self.metadata_rvq.token_layout.vocabulary_limit
            + self.intrinsic_sparsity_rvq.vocabulary_size
            + self.realized_sparsity_rvq.vocabulary_size,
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


__all__ = [
    "PreparedTaskBasisEncoding",
    "TaskBasisEncoder",
    "TaskBasisEncoderOutput",
    "TaskBasisEncoding",
]
