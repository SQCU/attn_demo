"""Shared construction of explicitly configured DFT backbones."""

from collections.abc import Mapping

from de_fault_transformer.config import (
    FFNConfig,
    LayerAttentionConfig,
    TransformerConfig,
)


def transformer_config_from_mapping(
    config: Mapping[str, object],
) -> TransformerConfig:
    """Construct one explicitly configured packed causal DFT backbone."""

    attention = config["attention"]
    ffn = config["ffn"]
    layer_count = int(config["num_layers"])
    layer_attention = attention.get("layers")
    attention_layers = (
        tuple(attention for _ in range(layer_count))
        if layer_attention is None
        else tuple(layer_attention)
    )
    indexer_full_layers = config.get("indexer_full_layers")
    sm120_options = {}
    for name, cast in (
        ("sm120_weight_gradient_policy", str),
        ("sm120_weight_gradient_row_tiles_per_split", int),
        ("sm120_weight_gradient_max_splits", int),
        ("sm120_weight_gradient_workspace_bytes", int),
        ("sm120_static_fp8_weight_shadows", bool),
    ):
        if name in ffn:
            sm120_options[name] = cast(ffn[name])
    return TransformerConfig(
        hidden_dim=int(config["hidden_dim"]),
        num_layers=layer_count,
        num_heads=int(config["num_heads"]),
        num_kv_heads=int(config["num_kv_heads"]),
        head_dim=int(config["head_dim"]),
        window_size=int(config["window_size"]),
        ctx_len=int(config["context_length"]),
        ffn=FFNConfig(
            hidden_dim=int(config["hidden_dim"]),
            ffn_dim=int(ffn["intermediate_dim"]),
            activation=str(ffn["activation"]),
            num_experts=int(ffn["num_experts"]),
            top_k=int(ffn["top_k"]),
            moe_intermediate_size=int(ffn["moe_intermediate_size"]),
            num_shared_experts=int(ffn["num_shared_experts"]),
            scoring_func=str(ffn["scoring_func"]),
            norm_topk_prob=bool(ffn["normalize_top_k"]),
            router_compute_dtype=str(ffn["router_compute_dtype"]),
            model_execution_mode=str(ffn["model_execution_mode"]),
            portable_expert_kernel=(
                None
                if ffn["portable_expert_kernel"] is None
                else str(ffn["portable_expert_kernel"])
            ),
            portable_expert_precision=(
                None
                if ffn["portable_expert_precision"] is None
                else str(ffn["portable_expert_precision"])
            ),
            **sm120_options,
        ),
        attention=[
            LayerAttentionConfig(
                flex=bool(layer.get("flex", attention["flex"])),
                linear=bool(layer.get("linear", attention["linear"])),
                gated=bool(layer.get("gated", attention["gated"])),
                head_dim=int(layer.get("head_dim", config["head_dim"])),
                num_kv_heads=int(
                    layer.get("num_kv_heads", config["num_kv_heads"])
                ),
                window_size=(
                    int(config["context_length"])
                    if layer.get("window_size") == "global"
                    else int(
                        layer.get("window_size", config["window_size"])
                    )
                ),
                use_qk_norm=bool(
                    layer.get(
                        "use_qk_norm",
                        attention["use_qk_norm"],
                    )
                ),
                use_v_norm=bool(
                    layer.get(
                        "use_v_norm",
                        attention["use_v_norm"],
                    )
                ),
                rope_kind=str(
                    layer.get("rope_kind", config["rope_kind"])
                ),
                rope_theta=float(
                    layer.get(
                        "rope_theta",
                        config.get("rope_theta", 10000.0),
                    )
                ),
                attention_type=str(
                    layer.get(
                        "attention_type",
                        config["attention_type"],
                    )
                ),
                attention_layer_variant=str(
                    layer.get("variant", "configured")
                ),
            )
            for layer in attention_layers
        ],
        norm_type=str(config["normalization"]),
        norm_eps=float(config["normalization_eps"]),
        gated_attention=bool(attention["gated"]),
        use_output_proj=False,
        activation_checkpointing=str(
            config["activation_checkpointing"]
        ),
        attention_backend=str(config["attention_backend"]),
        attention_type=str(config["attention_type"]),
        rope_kind=str(config["rope_kind"]),
        rope_theta=float(config.get("rope_theta", 10000.0)),
        use_qk_norm=bool(attention["use_qk_norm"]),
        use_v_norm=bool(attention["use_v_norm"]),
        index_topk=int(attention["index_topk"]),
        index_topk_freq=int(attention["index_topk_frequency"]),
        index_skip_topk_offset=int(
            attention["index_skip_topk_offset"]
        ),
        index_n_heads=int(attention["index_heads"]),
        index_head_dim=int(attention["index_head_dim"]),
        indexer_full_layers=(
            None
            if indexer_full_layers is None
            else frozenset(int(index) for index in indexer_full_layers)
        ),
        first_k_dense_replace=int(
            ffn["first_dense_layers"]
        ),
    )


__all__ = ["transformer_config_from_mapping"]
