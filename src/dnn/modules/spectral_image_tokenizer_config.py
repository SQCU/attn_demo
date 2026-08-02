"""Configuration for the continuous Morton-causal spectral tokenizer."""

from dataclasses import dataclass



@dataclass(frozen=True, slots=True)
class ContinuousSITTransformerConfig:
    """ViT-VQGAN small transformer dimensions used by SIT."""

    num_layers: int
    num_heads: int
    hidden_dim: int
    intermediate_dim: int
    normalization_eps: float
    projection_bias: bool
    context_length: int
    attention_backend: str


@dataclass(frozen=True, slots=True)
class ContinuousSITConfig:
    """Paper-scale patch capacity with a continuous center sequence."""

    scale_count: int
    tokens_per_scale: int
    patch_dimensions: tuple[int, ...]
    hidden_dim: int
    latent_dim: int
    projection_bias: bool
    encoder_backbone: ContinuousSITTransformerConfig
    decoder_backbone: ContinuousSITTransformerConfig

    @property
    def sequence_length(self) -> int:
        return self.scale_count * self.tokens_per_scale


__all__ = [
    "ContinuousSITConfig",
    "ContinuousSITTransformerConfig",
]
