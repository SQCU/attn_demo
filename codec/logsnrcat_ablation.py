"""Composition names and configuration mapping for logsnrcat ablations."""

from collections.abc import Mapping

import torch

from src.dnn.modules import (
    LogSNRCatAblationConfig,
    LogSNRCatIndependentMortonCausalAutoencoder,
    LogSNRCatIndependentPatchAutoencoder,
    LogSNRCatMortonCausalAutoencoder,
    LogSNRCatPatchAutoencoder,
)

from .transformer_configuration import transformer_config_from_mapping


def logsnrcat_ablation_config_from_mapping(
    config: Mapping[str, object],
) -> LogSNRCatAblationConfig:
    """Construct the shared frequency/amplitude patch-codec capacity."""

    return LogSNRCatAblationConfig(
        patch_side=int(config["patch_side"]),
        channels=int(config["channels"]),
        hidden_dim=int(config["hidden_dim"]),
        code_dim=int(config["code_dim"]),
        frequency_dimensions=int(config["frequency_dimensions"]),
        residual_levels=int(config["residual_levels"]),
        active_dimensions=int(config["active_dimensions"]),
        residual_scale=float(config["residual_scale"]),
        projection_bias=bool(config["projection_bias"]),
        encoder_backbone=transformer_config_from_mapping(
            config["encoder_backbone"]
        ),
        decoder_backbone=transformer_config_from_mapping(
            config["decoder_backbone"]
        ),
    )


def build_logsnrcat_ablation(
    config: Mapping[str, object],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> (
    LogSNRCatPatchAutoencoder
    | LogSNRCatMortonCausalAutoencoder
):
    """Build the explicitly named reference or Morton-causal ablation."""

    model_config = logsnrcat_ablation_config_from_mapping(config)
    builders = {
        "plane_noncausal": LogSNRCatPatchAutoencoder,
        "morton_causal": LogSNRCatMortonCausalAutoencoder,
        "plane_noncausal_independent": (
            LogSNRCatIndependentPatchAutoencoder
        ),
        "morton_causal_independent": (
            LogSNRCatIndependentMortonCausalAutoencoder
        ),
    }
    return builders[str(config["center_serialization"])](
        model_config,
        device=device,
        dtype=dtype,
    )


__all__ = [
    "build_logsnrcat_ablation",
    "logsnrcat_ablation_config_from_mapping",
]
