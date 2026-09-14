"""Literal task-basis encoder for the shared H-rank SiT."""

from typing import NamedTuple

import torch
from de_fault_transformer.factorized_projection import ConfiguredProjection
from de_fault_transformer.integer_metadata_rvq import IntegerMetadataRVQ
from torch import nn

from src.data.header import (
    CausalLayout,
    CausalSchedule,
    PackedBasisLayout,
    PackedBasisCompleteRowRoute,
    PackedBasisRows,
    PackedCoefficientPatches,
    PackedLiteralPrefixLayout,
    PreparedEpsilonZTCRelation,
)

from .coefficient_projection import CoefficientPatchProjection, initialize_coefficient_projection_biases_
from .packed_causal_transformer import PackedCausalTransformer
from .epsilon_ztc_estimator import EpsilonZTCEstimator
from .task_basis_decoder import TaskBasisDocumentDecoding
from .task_basis_graph_field_rvq import GraphFieldResidualVQ
from .task_basis_tokenizer_config import TaskBasisSITConfig
from .task_basis_metadata_types import (
    PackedTaskBasisMetadataTokens,
)


class PreparedTaskBasisEncoding(NamedTuple):
    """Once-prepared literal IDs and C-lane source-authored body relations."""

    metadata_tokens: PackedTaskBasisMetadataTokens
    layout: PackedBasisLayout
    complete_layout: PackedBasisLayout
    rows: PackedBasisRows
    patches: PackedCoefficientPatches
    complete_patches: PackedCoefficientPatches
    selected_complete_patch_positions: torch.Tensor
    complete_row_route: PackedBasisCompleteRowRoute
    value_scalar_capacity: int
    sequence_layout: PackedLiteralPrefixLayout
    causal_layout: CausalLayout


class PreparedEpsilonZTCEncoding(NamedTuple):
    """Compact label-censored relation and its literal geometry IDs."""

    relation: PreparedEpsilonZTCRelation
    geometry_token_ids: torch.Tensor
    causal_layout: CausalLayout
    causal_schedule: CausalSchedule


class TaskBasisEncoding(NamedTuple):
    """Prepared document encoding and its independently releasable edge relation."""

    document: PreparedTaskBasisEncoding
    epsilon_ztc: PreparedEpsilonZTCEncoding
    decoding: TaskBasisDocumentDecoding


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


__all__ = [
    "TaskBasisEncoder",
]
