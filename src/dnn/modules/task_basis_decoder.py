"""Literal H-rank task-basis decoder for the shared SiT."""

from typing import NamedTuple

import torch

from de_fault_transformer.factorized_projection import (
    ConfiguredLatentEmbedding,
    ConfiguredProjection,
)
from de_fault_transformer.integer_metadata_rvq import IntegerMetadataRVQTokenLayout
from torch import nn
from src.data.header import PackedBasisLayout

from .packed_causal_transformer import PackedCausalTransformer
from .projection_initialization import initialize_identity_projection_
from .packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixLayout,
)
from .task_basis_tokenizer_config import TaskBasisSITConfig
from .task_basis_metadata_types import (
    DecodedTaskBasisMetadata,
    PackedTaskBasisMetadataTokens,
)


class TaskBasisDocumentDecoding(NamedTuple):
    """One decoded header and the two row relations of its decoder stream.

    Complete coefficient rows acquire decoder inputs only when a bounded
    logical span requests the corresponding selected encoder dependencies.
    This product owns neither a selected nor a complete ``N x H`` carrier.
    """

    metadata: DecodedTaskBasisMetadata
    metadata_tokens: PackedTaskBasisMetadataTokens
    sequence_layout: PackedLiteralPrefixLayout
    selected_content_layout: PackedBasisLayout
    selected_encoder_body_positions: torch.Tensor


class TaskBasisDecoderSpanOutput(NamedTuple):
    """Newly owned coefficient rows from one exact continuation span."""

    layout: PackedBasisLayout
    normalized_values: torch.Tensor
    values: torch.Tensor
    owned_hidden_rows: torch.Tensor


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
        initialize_identity_projection_(self.coarsest_basis_row_unembedding)
        initialize_identity_projection_(self.refined_basis_row_unembedding)


__all__ = [
    "TaskBasisDecoder",
]
