"""Literal task-basis encoder for the shared H-rank SiT."""

from typing import NamedTuple

import torch
from de_fault_transformer.factorized_projection import ConfiguredProjection
from de_fault_transformer.integer_metadata_rvq import IntegerMetadataRVQ
from torch import nn

from src.data.basis_rows import PackedBasisLayout, PackedBasisRows
from src.data.epsilon_ztc_estimator_relation import PreparedEpsilonZTCRelation

from .packed_causal_transformer import PackedCausalTransformer
from .epsilon_ztc_estimator import EpsilonZTCEstimator, EpsilonZTCEstimatorPair
from .packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixLayout,
)
from .task_basis_graph_field_rvq import GraphFieldResidualVQ
from .task_basis_tokenizer_config import TaskBasisSITConfig
from .task_basis_metadata_types import (
    DecodedTaskBasisMetadata,
    PackedTaskBasisMetadataTokens,
)


class TaskBasisEncoding(NamedTuple):
    """Compact logical sequence identity, never a whole latent body."""

    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    content_layout: PackedBasisLayout
    complete_layout: PackedBasisLayout
    latent_scalar_width: int


class PreparedTaskBasisEncoding(NamedTuple):
    """Once-prepared literal IDs and C-lane source-authored body relations."""

    metadata_tokens: PackedTaskBasisMetadataTokens
    decoded_metadata: DecodedTaskBasisMetadata
    aligned_rows: PackedBasisRows
    sequence_layout: PackedLiteralPrefixLayout
    content_layout: PackedBasisLayout
    complete_layout: PackedBasisLayout
    epsilon_ztc: "PreparedEpsilonZTCEncoding"


class PreparedEpsilonZTCEncoding(NamedTuple):
    """Compact label-censored relation and its literal geometry IDs."""

    relation: PreparedEpsilonZTCRelation
    geometry_token_ids: torch.Tensor


class TaskBasisEncoderOutput(NamedTuple):
    encoding: TaskBasisEncoding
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
    "PreparedEpsilonZTCEncoding",
    "PreparedTaskBasisEncoding",
    "TaskBasisEncoder",
    "TaskBasisEncoderOutput",
    "TaskBasisEncoding",
]
