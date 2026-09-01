"""Literal task-basis encoder for the shared H-rank SiT."""

from typing import NamedTuple

import torch
from de_fault_transformer.factorized_projection import ConfiguredProjection
from de_fault_transformer.integer_metadata_rvq import IntegerMetadataRVQ
from torch import nn

from src.data.header import (
    PackedBasisRows,
    PackedLiteralPrefixLayout,
    PreparedEpsilonZTCRelation,
)

from .packed_causal_transformer import PackedCausalTransformer
from .epsilon_ztc_estimator import EpsilonZTCEstimator, EpsilonZTCEstimatorPair
from .projection_initialization import initialize_identity_projection_
from .packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
)
from .task_basis_graph_field_rvq import GraphFieldResidualVQ
from .task_basis_tokenizer_config import TaskBasisSITConfig
from .task_basis_metadata_types import (
    DecodedTaskBasisMetadata,
    PackedTaskBasisMetadataTokens,
)


class PreparedTaskBasisEncoding(NamedTuple):
    """Once-prepared literal IDs and C-lane source-authored body relations."""

    metadata_tokens: PackedTaskBasisMetadataTokens
    decoded_metadata: DecodedTaskBasisMetadata
    aligned_rows: PackedBasisRows
    sequence_layout: PackedLiteralPrefixLayout
    epsilon_ztc: "PreparedEpsilonZTCEncoding"


class PreparedEpsilonZTCEncoding(NamedTuple):
    """Compact label-censored relation and its literal geometry IDs."""

    relation: PreparedEpsilonZTCRelation
    geometry_token_ids: torch.Tensor


class TaskBasisEncoderOutput(NamedTuple):
    metadata_tokens: PackedTaskBasisMetadataTokens
    decoded_metadata: DecodedTaskBasisMetadata
    epsilon_ztc: EpsilonZTCEstimatorPair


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
            device=device,
        )
        self.realized_sparsity_rvq = GraphFieldResidualVQ(
            config.realized_sparsity_rvq,
            device=device,
        )
        self.metadata_embedding = PackedLiteralPrefixEmbedding(
            self.metadata_rvq.token_layout.vocabulary_limit
            + self.intrinsic_sparsity_rvq.vocabulary_size
            + self.realized_sparsity_rvq.vocabulary_size,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.coarsest_basis_row_embedding = ConfiguredProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_embedding,
            seed_offset=0,
            device=device,
            dtype=dtype,
        )
        self.refined_basis_row_embedding = ConfiguredProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_embedding,
            seed_offset=1,
            device=device,
            dtype=dtype,
        )
        # The production affine pair starts at the exact identity round
        # trip (partial isometry; bias zero): step 0 is lossless and
        # training explores from there. A random init leaves the pair's
        # constant component stamped per basis block — a lattice no
        # amount of doctrine survives.
        initialize_identity_projection_(self.coarsest_basis_row_embedding)
        initialize_identity_projection_(self.refined_basis_row_embedding)
        self.backbone = PackedCausalTransformer(
            config.encoder_backbone,
            device=device,
            dtype=dtype,
        )
        self.epsilon_ztc_shallow = EpsilonZTCEstimator(
            config.epsilon_ztc_estimator,
            hidden_dim=config.hidden_dim,
            seed_offset=30000,
            device=device,
            dtype=dtype,
        )
        self.epsilon_ztc_deep = EpsilonZTCEstimator(
            config.epsilon_ztc_estimator,
            hidden_dim=config.hidden_dim,
            seed_offset=40000,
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
    "TaskBasisEncoder",
]
