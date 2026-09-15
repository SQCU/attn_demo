"""Configuration products for the literal task-basis SiT."""

from typing import NamedTuple

import torch
from de_fault_transformer.config import FFNConfig
from de_fault_transformer.factorized_projection import IndependentProjectionConfig
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQConfig,
    IntegerMetadataRVQTokenLayout,
)

from .epsilon_ztc_estimator import EpsilonZTCEstimatorConfig
from .projected_attention_config import ProjectedAttentionConfig
from .task_basis_graph_field_rvq import GraphFieldRVQConfig


class TaskBasisTransformerConfig(NamedTuple):
    num_layers: int
    hidden_dim: int
    normalization_eps: float
    ffn_native_kernel_target: str | None
    projection: IndependentProjectionConfig
    ffn: FFNConfig
    attention: ProjectedAttentionConfig


class TaskBasisSITConfig(NamedTuple):
    hidden_dim: int
    latent_dim: int
    coefficients_per_patch: int
    coefficient_projection_gain_exponent: float
    basis_row_embedding: IndependentProjectionConfig
    basis_row_unembedding: IndependentProjectionConfig
    metadata_rvq: IntegerMetadataRVQConfig
    metadata_rvq_dtype: torch.dtype
    metadata_rvq_stage_count: int
    intrinsic_sparsity_rvq: GraphFieldRVQConfig
    realized_sparsity_rvq: GraphFieldRVQConfig
    epsilon_ztc_estimator: EpsilonZTCEstimatorConfig
    encoder_backbone: TaskBasisTransformerConfig
    decoder_backbone: TaskBasisTransformerConfig

    @property
    def metadata_vocabulary_size(self) -> int:
        return (
            IntegerMetadataRVQTokenLayout.from_config(
                self.metadata_rvq
            ).vocabulary_limit
            + self.intrinsic_sparsity_rvq.vocabulary_size
            + self.realized_sparsity_rvq.vocabulary_size
        )


__all__ = ["TaskBasisSITConfig", "TaskBasisTransformerConfig"]
