"""Configuration for the continuous Morton-causal spectral tokenizer."""

from dataclasses import dataclass

from de_fault_transformer.config import FFNConfig
from de_fault_transformer.factorized_projection import (
    FactorizedProjectionConfig,
    IndependentProjectionConfig,
    TiedProjectionConfig,
)
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQConfig,
)
from src.data.image_serialization import ImageCoefficientSerialization

from .epsilon_successor import EpsilonSuccessorConfig


@dataclass(frozen=True, slots=True)
class ContinuousSITTransformerConfig:
    """ViT-VQGAN small transformer dimensions used by SIT."""

    num_layers: int
    num_heads: int
    hidden_dim: int
    intermediate_dim: int
    approximation_intermediate_dim: int
    detail_intermediate_dim: int
    normalization_eps: float
    projection_bias: bool
    typed_attention_output: bool
    context_length: int
    attention_backend: str
    rope_dims: tuple[int, ...]
    rope_kind: str
    rope_theta: float
    rotary_dims: int
    approximation_ffn: FFNConfig | None
    detail_ffn: FFNConfig | None
    router_bias_update_rate: float
    quack_dynamic_scheduler: bool


@dataclass(frozen=True, slots=True)
class ContinuousSITConfig:
    """Paper-scale patch capacity with a continuous center sequence."""

    scale_count: int | None
    coefficient_serialization: ImageCoefficientSerialization
    tokens_per_scale: tuple[int, ...] | None
    patch_dimensions: tuple[int, ...]
    hidden_dim: int
    latent_dim: int
    projection_bias: bool
    stop_gradient_across_scale_boundaries: bool
    projection_factorization: FactorizedProjectionConfig | None
    independent_projection: IndependentProjectionConfig | None
    tied_projection: TiedProjectionConfig | None
    metadata_rvq: IntegerMetadataRVQConfig
    metadata_rvq_stage_count: int
    metadata_rvq_rate_adaptive_stages: bool
    metadata_rvq_data_supported_initialization: bool
    metadata_rvq_fit_loss_weight: float
    encoder_backbone: ContinuousSITTransformerConfig
    decoder_backbone: ContinuousSITTransformerConfig
    epsilon_successor: EpsilonSuccessorConfig | None

    @property
    def sequence_length(self) -> int:
        return sum(self.tokens_per_scale or ())

    @property
    def maximum_coefficient_type_positions(self) -> int:
        return max(
            (self.tokens_per_scale or (0,))[0],
            sum((self.tokens_per_scale or (0,))[1:]),
        )


__all__ = [
    "ContinuousSITConfig",
    "ContinuousSITTransformerConfig",
]
