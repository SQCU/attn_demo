"""Configuration products for the literal task-basis SiT."""

from typing import NamedTuple

import torch
from de_fault_transformer.config import FFNConfig
from de_fault_transformer.factorized_projection import IndependentProjectionConfig
from de_fault_transformer.integer_metadata_rvq import IntegerMetadataRVQConfig

from .task_basis_header_rvq import HeaderRVQConfig


class TaskBasisTransformerConfig(NamedTuple):
    num_layers: int
    num_heads: int
    hidden_dim: int
    normalization_eps: float
    context_length: int
    attention_backend: str
    attention_native_kernel_target: str | None
    rope_native_kernel_target: str | None
    ffn_native_kernel_target: str | None
    rope_dims: tuple[int, ...]
    rope_kind: str
    rope_theta: float
    rotary_dims: int
    projection: IndependentProjectionConfig
    ffn: FFNConfig


class TaskBasisSITConfig(NamedTuple):
    hidden_dim: int
    latent_dim: int
    basis_row_embedding: IndependentProjectionConfig
    basis_row_unembedding: IndependentProjectionConfig
    metadata_rvq: IntegerMetadataRVQConfig
    metadata_rvq_dtype: torch.dtype
    metadata_rvq_stage_count: int
    metadata_rvq_emit_exact_residual: bool
    metadata_rvq_data_supported_initialization: bool
    basis_coordinates_rvq: HeaderRVQConfig
    intrinsic_sparsity_rvq: HeaderRVQConfig
    realized_sparsity_rvq: HeaderRVQConfig
    encoder_backbone: TaskBasisTransformerConfig
    decoder_backbone: TaskBasisTransformerConfig


__all__ = ["TaskBasisSITConfig", "TaskBasisTransformerConfig"]
