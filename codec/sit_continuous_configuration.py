"""Configuration mapping for the continuous spectral tokenizer."""

from collections.abc import Mapping

from de_fault_transformer.config import FFNConfig

from src.dnn.modules import (
    ContinuousSITConfig,
    ContinuousSITTransformerConfig,
)


def scale_token_counts(config: Mapping[str, object]) -> tuple[int, ...]:
    """Resolve a scalar or scale-local token allocation."""
    scale_count = int(config["scale_count"])
    configured = config["tokens_per_scale"]
    return (
        (int(configured),) * scale_count
        if isinstance(configured, int)
        else tuple(int(value) for value in configured)
    )


def _transformer_config_from_mapping(
    config: Mapping[str, object],
) -> ContinuousSITTransformerConfig:
    ffn_values = config.get("ffn")
    ffn = (
        None
        if ffn_values is None
        else FFNConfig(
            hidden_dim=int(config["hidden_dim"]),
            ffn_dim=int(ffn_values["intermediate_dim"]),
            activation=str(ffn_values["activation"]),
            num_experts=int(ffn_values["num_experts"]),
            top_k=int(ffn_values["top_k"]),
            num_shared_experts=int(
                ffn_values.get("num_shared_experts", 0)
            ),
            moe_intermediate_size=int(
                ffn_values["expert_intermediate_dim"]
            ),
            scoring_func=str(ffn_values["scoring_func"]),
            norm_topk_prob=bool(ffn_values["normalize_top_k"]),
            router_compute_dtype=str(
                ffn_values["router_compute_dtype"]
            ),
            moe_activation=str(ffn_values["moe_activation"]),
            parallel_dense_moe=bool(
                ffn_values.get("parallel_dense_moe", False)
            ),
            residual_dense_gelu=bool(
                ffn_values.get("residual_dense_gelu", False)
            ),
            model_execution_mode=str(ffn_values["execution_mode"]),
            portable_expert_kernel=str(
                ffn_values["portable_expert_kernel"]
            ),
            portable_expert_precision=str(
                ffn_values["portable_expert_precision"]
            ),
            sm120_weight_gradient_policy=str(
                ffn_values["sm120_weight_gradient_policy"]
            ),
            sm120_weight_gradient_row_tiles_per_split=int(
                ffn_values["sm120_weight_gradient_row_tiles_per_split"]
            ),
            sm120_weight_gradient_max_splits=int(
                ffn_values["sm120_weight_gradient_max_splits"]
            ),
            sm120_weight_gradient_workspace_bytes=int(
                ffn_values["sm120_weight_gradient_workspace_bytes"]
            ),
            sm120_static_fp8_weight_shadows=bool(
                ffn_values["sm120_static_fp8_weight_shadows"]
            ),
        )
    )
    return ContinuousSITTransformerConfig(
        num_layers=int(config["num_layers"]),
        num_heads=int(config["num_heads"]),
        hidden_dim=int(config["hidden_dim"]),
        intermediate_dim=int(config["intermediate_dim"]),
        normalization_eps=float(config["normalization_eps"]),
        projection_bias=bool(config["projection_bias"]),
        context_length=int(config["context_length"]),
        attention_backend=str(config["attention_backend"]),
        ffn=ffn,
        router_bias_update_rate=(
            0.0
            if ffn_values is None
            else float(ffn_values["router_bias_update_rate"])
        ),
        quack_dynamic_scheduler=(
            True
            if ffn_values is None
            else bool(ffn_values["quack_dynamic_scheduler"])
        ),
    )


def continuous_sit_config_from_mapping(
    config: Mapping[str, object],
    patch_dimensions: tuple[int, ...],
) -> ContinuousSITConfig:
    """Construct the paper-scale continuous tokenizer configuration."""

    scale_count = int(config["scale_count"])
    tokens_per_scale = scale_token_counts(config)
    return ContinuousSITConfig(
        scale_count=scale_count,
        tokens_per_scale=tokens_per_scale,
        patch_dimensions=patch_dimensions,
        hidden_dim=int(config["hidden_dim"]),
        latent_dim=int(config["latent_dim"]),
        projection_bias=bool(config["projection_bias"]),
        zero_initialize_position_embeddings=bool(
            config.get("zero_initialize_position_embeddings", False)
        ),
        encoder_backbone=_transformer_config_from_mapping(
            config["encoder_backbone"]
        ),
        decoder_backbone=_transformer_config_from_mapping(
            config["decoder_backbone"]
        ),
    )


__all__ = ["continuous_sit_config_from_mapping", "scale_token_counts"]
