"""Configuration mapping for the continuous spectral tokenizer."""

from collections.abc import Mapping

from src.dnn.modules import (
    ContinuousSITConfig,
    ContinuousSITTransformerConfig,
)


def _transformer_config_from_mapping(
    config: Mapping[str, object],
) -> ContinuousSITTransformerConfig:
    return ContinuousSITTransformerConfig(
        num_layers=int(config["num_layers"]),
        num_heads=int(config["num_heads"]),
        hidden_dim=int(config["hidden_dim"]),
        intermediate_dim=int(config["intermediate_dim"]),
        normalization_eps=float(config["normalization_eps"]),
        projection_bias=bool(config["projection_bias"]),
        context_length=int(config["context_length"]),
        attention_backend=str(config["attention_backend"]),
    )


def continuous_sit_config_from_mapping(
    config: Mapping[str, object],
    patch_dimensions: tuple[int, ...],
) -> ContinuousSITConfig:
    """Construct the paper-scale continuous tokenizer configuration."""

    return ContinuousSITConfig(
        scale_count=int(config["scale_count"]),
        tokens_per_scale=int(config["tokens_per_scale"]),
        patch_dimensions=patch_dimensions,
        hidden_dim=int(config["hidden_dim"]),
        latent_dim=int(config["latent_dim"]),
        projection_bias=bool(config["projection_bias"]),
        encoder_backbone=_transformer_config_from_mapping(
            config["encoder_backbone"]
        ),
        decoder_backbone=_transformer_config_from_mapping(
            config["decoder_backbone"]
        ),
    )


__all__ = ["continuous_sit_config_from_mapping"]
