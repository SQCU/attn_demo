"""Configuration products, tensor relations, and modules for the task-basis SiT."""

from typing import NamedTuple

import torch
from de_fault_transformer.config import FFNConfig
from de_fault_transformer.factorized_projection import (
    ConfiguredLatentEmbedding,
    ConfiguredProjection,
    IndependentProjectionConfig,
)
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQ,
    IntegerMetadataRVQConfig,
    IntegerMetadataRVQTokenLayout,
)
from de_fault_transformer.model_execution import bind_model_execution_
from torch import nn

from src.data.header import (
    PackedBasisLayout,
    PackedBasisRows,
    PackedCoefficientPatches,
    PackedLiteralPrefixLayout,
    PreparedEpsilonZTCRelation,
)

from .coefficient_projection import (
    CoefficientPatchProjection,
    initialize_coefficient_projection_biases_,
)
from .epsilon_ztc_estimator import EpsilonZTCEstimator, EpsilonZTCEstimatorConfig
from .packed_causal_transformer import PackedCausalTransformer
from .sparse_packed_attention import ProjectedAttentionConfig
from .task_basis_graph_field_rvq import GraphFieldRVQConfig, GraphFieldResidualVQ


class PackedTaskBasisMetadataTokens(NamedTuple):
    token_ids: torch.Tensor
    document_token_offsets: torch.Tensor
    geometry_token_counts: torch.Tensor
    geometry_rvq_fit_contribution: torch.Tensor
    graph_field_rvq_fit_contribution: torch.Tensor
    intrinsic_sparsity_fit_contribution: torch.Tensor
    realized_sparsity_fit_contribution: torch.Tensor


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


class PreparedTaskBasisEncoding(NamedTuple):
    """Once-prepared literal IDs and C-lane source-authored body relations."""

    metadata_tokens: PackedTaskBasisMetadataTokens
    layout: PackedBasisLayout
    rows: PackedBasisRows
    patches: PackedCoefficientPatches
    value_scalar_capacity: int
    sequence_layout: PackedLiteralPrefixLayout


class PreparedEpsilonZTCEncoding(NamedTuple):
    """Compact label-censored relation and its literal geometry IDs."""

    relation: PreparedEpsilonZTCRelation
    geometry_token_ids: torch.Tensor


class TaskBasisEncoding(NamedTuple):
    """Prepared document encoding and its independently releasable edge relation."""

    document: PreparedTaskBasisEncoding
    epsilon_ztc: PreparedEpsilonZTCEncoding


class TaskBasisDecoderSpanOutput(NamedTuple):
    """Normalized coefficient rows from one exact continuation span."""

    layout: PackedBasisLayout
    normalized_values: torch.Tensor
    patch_owners: torch.Tensor
    patch_positions: torch.Tensor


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
        self.metadata_embedding = nn.Embedding(
            config.metadata_vocabulary_size,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.coarsest_basis_row_embedding = CoefficientPatchProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_embedding,
            seed_offset=0,
            device=device,
            dtype=dtype,
        )
        self.refined_basis_row_embedding = CoefficientPatchProjection(
            config.hidden_dim,
            config.hidden_dim,
            config.basis_row_embedding,
            seed_offset=1,
            device=device,
            dtype=dtype,
        )
        initialize_coefficient_projection_biases_(
            self.coarsest_basis_row_embedding,
            self.refined_basis_row_embedding,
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


class TaskBasisDecoder(nn.Module):
    """Recover the constructed coefficient rows from their H-rank latents."""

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


class TaskBasisSpectralTokenizer(nn.Module):
    """Own one standard H-rank embedding/unembedding and one SiT trunk pair.

    Source selection remains outside the model. The model consumes only the
    declared geometry records and packed coefficient rows.
    """

    def __init__(
        self,
        config: TaskBasisSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = TaskBasisEncoder(config, device=device, dtype=dtype)
        self.decoder = TaskBasisDecoder(config, device=device, dtype=dtype)
        self._encoder_workspace_by_device = {}
        self._epsilon_ztc_encoder_workspace_by_device = {}
        self._decoder_workspace_by_device = {}
        self.config = config
        bind_model_execution_(self)


__all__ = [
    "PackedTaskBasisMetadataTokens",
    "PreparedEpsilonZTCEncoding",
    "PreparedTaskBasisEncoding",
    "TaskBasisDecoder",
    "TaskBasisDecoderSpanOutput",
    "TaskBasisEncoder",
    "TaskBasisEncoding",
    "TaskBasisSITConfig",
    "TaskBasisSpectralTokenizer",
    "TaskBasisTransformerConfig",
]
