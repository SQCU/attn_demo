"""Literal H-rank task-basis decoder for the shared SiT."""

from typing import NamedTuple

import torch

from de_fault_transformer.factorized_projection import (
    ConfiguredLatentEmbedding,
)
from torch import nn
from src.data.header import (
    CausalLayout,
    CausalSchedule,
    PackedBasisLayout,
    PackedCoefficientPatches,
    PackedBasisCompleteRowRoute,
    PackedLiteralPrefixLayout,
)

from .coefficient_projection import CoefficientPatchProjection, initialize_coefficient_projection_biases_
from .packed_causal_transformer import PackedCausalTransformer
from .packed_literal_prefix import PackedLiteralPrefixSpanPositions
from .task_basis_tokenizer_config import TaskBasisSITConfig
from .task_basis_metadata_types import PackedTaskBasisMetadataTokens


class TaskBasisDocumentDecoding(NamedTuple):
    """One encoded header and the complete row relation of its decoder stream.

    Complete coefficient rows acquire decoder inputs only when a bounded
    logical span requests the corresponding selected encoder dependencies.
    This product owns neither a selected nor a complete ``N x H`` carrier.
    """

    complete_layout: PackedBasisLayout
    patches: PackedCoefficientPatches
    metadata_tokens: PackedTaskBasisMetadataTokens
    sequence_layout: PackedLiteralPrefixLayout
    causal_layout: CausalLayout
    causal_schedule: CausalSchedule
    complete_row_route: PackedBasisCompleteRowRoute
    value_scalar_capacity: int


class TaskBasisEncoderDependency(NamedTuple):
    """The active encoder schedule and its decoder-body destinations."""

    causal_schedule: CausalSchedule
    decoder_body_positions: torch.Tensor
    decoder_input_positions: PackedLiteralPrefixSpanPositions


class TaskBasisDecoderSpanOutput(NamedTuple):
    """Normalized coefficient rows from one exact continuation span."""

    layout: PackedBasisLayout
    normalized_values: torch.Tensor
    patch_owners: torch.Tensor
    patch_positions: torch.Tensor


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
        self.metadata_embedding = nn.Embedding(
            config.metadata_vocabulary_size,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.backbone = PackedCausalTransformer(
            config.decoder_backbone,
            device=device,
            dtype=dtype,
        )
        self.coarsest_basis_row_unembedding = CoefficientPatchProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_unembedding,
            seed_offset=0,
            device=device,
            dtype=dtype,
        )
        self.refined_basis_row_unembedding = CoefficientPatchProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_unembedding,
            seed_offset=1,
            device=device,
            dtype=dtype,
        )
        initialize_coefficient_projection_biases_(
            self.coarsest_basis_row_unembedding,
            self.refined_basis_row_unembedding,
        )


__all__ = [
    "TaskBasisDecoder",
]
