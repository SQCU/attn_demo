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

from src.data.basis_rows import PackedBasisLayout, PackedBasisRows

from .packed_causal_transformer import PackedCausalTransformer
from .packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingResult,
)
from .task_basis_tokenizer_config import TaskBasisSITConfig
from .task_basis_metadata_types import DecodedTaskBasisMetadata


class PreparedTaskBasisDecoding(NamedTuple):
    metadata: DecodedTaskBasisMetadata
    layout: PackedBasisLayout
    packed: PackedLiteralPrefixEmbeddingResult
    target_continuous_positions: torch.Tensor
    block_mask: BlockMask


class TaskBasisDecoding(NamedTuple):
    """Decoder rows before and after the explicit population ``c_out``."""

    normalized_rows: PackedBasisRows
    rows: PackedBasisRows
    metadata: DecodedTaskBasisMetadata
    states: torch.Tensor
    block_mask: BlockMask


class TaskBasisDecoder(nn.Module):
    """Recover every source-declared row from selected H-rank conditioning."""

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
            metadata_layout.vocabulary_limit
            + config.intrinsic_sparsity_rvq.stage_count
            * config.intrinsic_sparsity_rvq.codebook_size
            + config.realized_sparsity_rvq.stage_count
            * config.realized_sparsity_rvq.codebook_size,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.backbone = PackedCausalTransformer(
            config.decoder_backbone,
            device=device,
            dtype=dtype,
        )
        self.coarsest_basis_row_unembedding = ConfiguredProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_unembedding,
            seed_offset=0,
            device=device,
            dtype=dtype,
        )
        self.refined_basis_row_unembedding = ConfiguredProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_unembedding,
            seed_offset=1,
            device=device,
            dtype=dtype,
        )


__all__ = [
    "PreparedTaskBasisDecoding",
    "TaskBasisDecoder",
    "TaskBasisDecoding",
]
