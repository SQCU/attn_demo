"""Configuration mapping for the composition-only MPSAE codec."""

from collections.abc import Mapping

from de_fault_transformer.config import (
    FFNConfig,
    LayerAttentionConfig,
    TransformerConfig,
)

from src.dnn.modules import (
    MPSAEConfig,
    MPSAECausalAttentionWriteConfig,
    MPSAEDenseWriteConfig,
    MPSAEFiniteScalarConfig,
    MPSAEFrameConfig,
    MPSAERoutingConfig,
    MPSAESupportHeadConfig,
    MortonFourierConfig,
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
            moe_intermediate_size=int(
                ffn.get("moe_intermediate_size", 0)
            ),
            num_shared_experts=int(ffn.get("num_shared_experts", 0)),
            scoring_func=str(ffn.get("scoring_func", "sigmoid")),
            norm_topk_prob=bool(ffn.get("normalize_top_k", True)),
            router_compute_dtype=str(
                ffn.get("router_compute_dtype", "fp32")
            ),
            model_execution_mode=str(
                ffn.get("execution_mode", "native")
            ),
            portable_expert_kernel=(
                None
                if ffn.get("portable_expert_kernel") is None
                else str(ffn["portable_expert_kernel"])
            ),
            portable_expert_precision=(
                None
                if ffn.get("portable_expert_precision") is None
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
                        attention.get("use_qk_norm", False),
                    )
                ),
                use_v_norm=bool(
                    layer.get(
                        "use_v_norm",
                        attention.get("use_v_norm", False),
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
        use_qk_norm=bool(attention.get("use_qk_norm", False)),
        use_v_norm=bool(attention.get("use_v_norm", False)),
        index_topk=int(attention.get("index_topk", 0)),
        index_topk_freq=int(attention.get("index_topk_frequency", 0)),
        index_skip_topk_offset=int(
            attention.get("index_skip_topk_offset", 0)
        ),
        index_n_heads=int(attention.get("index_heads", 0)),
        index_head_dim=int(attention.get("index_head_dim", 0)),
        indexer_full_layers=(
            None
            if indexer_full_layers is None
            else frozenset(int(index) for index in indexer_full_layers)
        ),
        first_k_dense_replace=int(
            ffn.get("first_dense_layers", 0)
        ),
    )


def mpsae_config_from_mapping(
    config: Mapping[str, object],
    coefficient_dim: int,
) -> MPSAEConfig:
    """Construct MPSAE capacity while deriving only its source vector width."""

    coefficient_address = config["coefficient_address"]
    token_address = config["token_address"]
    finite_scalar = config["finite_scalar"]
    routing = config.get("routing")
    support_head = config.get("support_head")
    dense_write = config.get("dense_write")
    causal_attention_write = config.get("causal_attention_write")
    frame = config["frame"]
    return MPSAEConfig(
        coefficient_dim=coefficient_dim,
        encoder_context_maximum_blocks=int(
            config["encoder_context_maximum_blocks"]
        ),
        encoder_context_fraction=float(
            config.get("encoder_context_fraction", 1.0)
        ),
        frame=MPSAEFrameConfig(
            maximum_width=int(frame["maximum_width"]),
            maximum_height=int(frame["maximum_height"]),
            channels=int(frame["channels"]),
            levels=int(frame["levels"]),
            cells_per_brick=int(frame["cells_per_brick"]),
        ),
        coefficient_address=MortonFourierConfig(
            dimension=int(coefficient_address["dimension"]),
            layout_dimensions=int(
                coefficient_address["layout_dimensions"]
            ),
            radix=float(coefficient_address["radix"]),
        ),
        token_address=MortonFourierConfig(
            dimension=int(token_address["dimension"]),
            layout_dimensions=int(token_address["layout_dimensions"]),
            radix=float(token_address["radix"]),
        ),
        encoder_backbone=transformer_config_from_mapping(
            config["encoder_backbone"]
        ),
        decoder_backbone=transformer_config_from_mapping(
            config["decoder_backbone"]
        ),
        finite_scalar=MPSAEFiniteScalarConfig(
            factors=int(finite_scalar["factors"]),
            levels=int(finite_scalar["levels"]),
            initial_scale=float(finite_scalar["initial_scale"]),
        ),
        routing=(
            None
            if routing is None
            else MPSAERoutingConfig(
                index_heads=int(routing["index_heads"]),
                index_head_dim=int(routing["index_head_dim"]),
                route_capacity=int(routing["route_capacity"]),
                maximum_relaxed_support=int(
                    routing.get(
                        "maximum_relaxed_support",
                        config["encoder_context_maximum_blocks"],
                    )
                ),
                write_hidden_dim=int(routing["write_hidden_dim"]),
                selection_mode=str(routing["selection_mode"]),
                top_p=float(routing["top_p"]),
                temperature=float(routing["temperature"]),
                bias=bool(routing["bias"]),
                tile_launch_policy=str(
                    routing.get("tile_launch_policy", "capacity_grid")
                ),
                tile_program_capacity=(
                    None
                    if routing.get("tile_program_capacity") is None
                    else int(routing["tile_program_capacity"])
                ),
                streamed_write_edge_chunk_size=(
                    None
                    if routing.get("streamed_write_edge_chunk_size")
                    is None
                    else int(routing["streamed_write_edge_chunk_size"])
                ),
            )
        ),
        dense_write=(
            None
            if dense_write is None
            else MPSAEDenseWriteConfig(
                write_hidden_dim=int(dense_write["write_hidden_dim"]),
                edge_chunk_size=int(dense_write["edge_chunk_size"]),
                interaction=str(
                    dense_write.get("interaction", "additive_silu")
                ),
                bias=bool(dense_write["bias"]),
            )
        ),
        causal_attention_write=(
            None
            if causal_attention_write is None
            else MPSAECausalAttentionWriteConfig(
                bias=bool(causal_attention_write["bias"]),
            )
        ),
        support_head=(
            None
            if support_head is None
            else MPSAESupportHeadConfig(
                hidden_dim=int(support_head["hidden_dim"]),
                epsilon_values=tuple(
                    float(value)
                    for value in support_head["epsilon_values"]
                ),
                minimum_precision=float(
                    support_head["minimum_precision"]
                ),
                bias=bool(support_head["bias"]),
            )
        ),
        projection_bias=bool(config["projection_bias"]),
        vq_normalization_eps=float(config["vq_normalization_eps"]),
    )


__all__ = [
    "mpsae_config_from_mapping",
    "transformer_config_from_mapping",
]
