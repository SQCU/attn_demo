"""Configuration mapping for the continuous spectral tokenizer."""

from collections.abc import Mapping

from de_fault_transformer.config import FFNConfig
from de_fault_transformer.factorized_projection import (
    FactorizedProjectionConfig,
    IndependentProjectionConfig,
    TiedProjectionConfig,
)
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQConfig,
)
from de_fault_transformer.causal_auxiliary_head import (
    CausalAuxiliaryHeadConfig,
)
from src.dnn.modules import (
    ContinuousSITConfig,
    ContinuousSITTransformerConfig,
    EpsilonSuccessorConfig,
    StochasticCoefficientSupportConfig,
    StochasticLatentEmissionConfig,
    StochasticSITRoutingConfig,
    SharedCausalSupportRouteConfig,
    SparseMultiLODSITConfig,
    SparseTreeRouteCodecConfig,
    ZTPMaskOperandRVQConfig,
    ZTPSITSparsityConfig,
)
from src.data import ImageCoefficientSerialization


def scale_token_counts(config: Mapping[str, object]) -> tuple[int, ...]:
    """Resolve a scalar or scale-local token allocation."""
    scale_count = int(config["scale_count"])
    configured = config["tokens_per_scale"]
    return (
        (int(configured),) * scale_count
        if isinstance(configured, int)
        else tuple(int(value) for value in configured)
    )


def _ffn_config_from_mapping(
    config: Mapping[str, object],
    ffn_values: Mapping[str, object] | None,
) -> FFNConfig | None:
    return (
        None
        if ffn_values is None
        else FFNConfig(
            hidden_dim=int(config["hidden_dim"]),
            ffn_dim=int(ffn_values["intermediate_dim"]),
            activation=str(ffn_values["activation"]),
            num_experts=int(ffn_values["num_experts"]),
            top_k=int(ffn_values["top_k"]),
            num_shared_experts=int(
                ffn_values["num_shared_experts"]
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
                ffn_values["parallel_dense_moe"]
            ),
            residual_dense_gelu=bool(
                ffn_values["residual_dense_gelu"]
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


def _transformer_config_from_mapping(
    config: Mapping[str, object],
) -> ContinuousSITTransformerConfig:
    shared_ffn_values = config["ffn"]
    approximation_ffn_values = (
        shared_ffn_values
        if config["approximation_ffn"] is None
        else config["approximation_ffn"]
    )
    detail_ffn_values = (
        shared_ffn_values
        if config["detail_ffn"] is None
        else config["detail_ffn"]
    )
    approximation_ffn = _ffn_config_from_mapping(
        config,
        approximation_ffn_values,
    )
    detail_ffn = _ffn_config_from_mapping(config, detail_ffn_values)
    return ContinuousSITTransformerConfig(
        num_layers=int(config["num_layers"]),
        num_heads=int(config["num_heads"]),
        hidden_dim=int(config["hidden_dim"]),
        intermediate_dim=int(config["intermediate_dim"]),
        approximation_intermediate_dim=int(
            config["approximation_intermediate_dim"]
        ),
        detail_intermediate_dim=int(config["detail_intermediate_dim"]),
        normalization_eps=float(config["normalization_eps"]),
        projection_bias=bool(config["projection_bias"]),
        typed_attention_output=bool(config["typed_attention_output"]),
        context_length=int(config["context_length"]),
        attention_backend=str(config["attention_backend"]),
        rope_dims=tuple(int(value) for value in config["rope_dims"]),
        rope_kind=str(config["rope_kind"]),
        rope_theta=float(config["rope_theta"]),
        rotary_dims=int(config["rotary_dims"]),
        approximation_ffn=approximation_ffn,
        detail_ffn=detail_ffn,
        router_bias_update_rate=(
            0.0
            if approximation_ffn_values is None
            and detail_ffn_values is None
            else float(
                (
                    detail_ffn_values
                    if detail_ffn_values is not None
                    else approximation_ffn_values
                )["router_bias_update_rate"]
            )
        ),
        quack_dynamic_scheduler=(
            True
            if approximation_ffn_values is None
            and detail_ffn_values is None
            else bool(
                (
                    detail_ffn_values
                    if detail_ffn_values is not None
                    else approximation_ffn_values
                )["quack_dynamic_scheduler"]
            )
        ),
    )


def _causal_auxiliary_head_config_from_mapping(
    config: Mapping[str, object],
) -> CausalAuxiliaryHeadConfig:
    return CausalAuxiliaryHeadConfig(
        hidden_dim=int(config["hidden_dim"]),
        conditioning_dim=int(config["conditioning_dim"]),
        output_dim=int(config["output_dim"]),
        num_heads=int(config["num_heads"]),
        normalization_eps=float(config["normalization_eps"]),
        projection_bias=bool(config["projection_bias"]),
        context_length=int(config["context_length"]),
        attention_backend=str(config["attention_backend"]),
        rope_dims=tuple(int(value) for value in config["rope_dims"]),
        rope_kind=str(config["rope_kind"]),
        rope_theta=float(config["rope_theta"]),
        rotary_dims=int(config["rotary_dims"]),
    )


def continuous_sit_config_from_mapping(
    config: Mapping[str, object],
    patch_dimensions: tuple[int, ...],
) -> ContinuousSITConfig:
    """Construct the paper-scale continuous tokenizer configuration."""

    scale_count = int(config["scale_count"])
    tokens_per_scale = scale_token_counts(config)
    factorization_values = config["projection_factorization"]
    projection_factorization = (
        None
        if factorization_values is None
        else FactorizedProjectionConfig(
            rank=int(factorization_values["rank"]),
            group_indices=tuple(
                int(value)
                for value in factorization_values["group_indices"]
            ),
            strip_backend=str(factorization_values["strip_backend"]),
            basis_backend=str(factorization_values["basis_backend"]),
            bias=bool(config["projection_bias"]),
            seed=int(factorization_values["seed"]),
            rht_seed=int(factorization_values["rht_seed"]),
            strip_regularization_weight=float(
                factorization_values["strip_regularization_weight"]
            ),
            basis_regularization_weight=float(
                factorization_values["basis_regularization_weight"]
            ),
            row_plan_growth_factor=float(
                factorization_values["row_plan_growth_factor"]
            ),
        )
    )
    independent_values = config["independent_projection"]
    independent_projection = (
        None
        if independent_values is None
        else IndependentProjectionConfig(
            backend=str(independent_values["backend"]),
            bias=bool(config["projection_bias"]),
            seed=int(independent_values["seed"]),
            rht_seed=int(independent_values["rht_seed"]),
            regularization_weight=float(
                independent_values["regularization_weight"]
            ),
            row_plan_growth_factor=float(
                independent_values["row_plan_growth_factor"]
            ),
        )
    )
    tied_values = config["tied_projection"]
    tied_projection = (
        None
        if tied_values is None
        else TiedProjectionConfig(
            group_indices=tuple(
                int(value) for value in tied_values["group_indices"]
            ),
            backend=str(tied_values["backend"]),
            bias=bool(config["projection_bias"]),
            seed=int(tied_values["seed"]),
            rht_seed=int(tied_values["rht_seed"]),
            regularization_weight=float(
                tied_values["regularization_weight"]
            ),
            row_plan_growth_factor=float(
                tied_values["row_plan_growth_factor"]
            ),
        )
    )
    metadata_values = config["metadata_rvq"]
    metadata_rvq = IntegerMetadataRVQConfig(
        descriptor_width=int(metadata_values["descriptor_width"]),
        codebook_sizes=tuple(
            int(value) for value in metadata_values["codebook_sizes"]
        ),
        exact_residual_radix=int(
            metadata_values["exact_residual_radix"]
        ),
        token_id_base=int(metadata_values["token_id_base"]),
        codebook_initial_span=float(
            metadata_values["codebook_initial_span"]
        ),
    )
    epsilon_successor_values = config["epsilon_successor"]
    epsilon_successor = (
        None
        if epsilon_successor_values is None
        else EpsilonSuccessorConfig(
            teacher=_causal_auxiliary_head_config_from_mapping(
                epsilon_successor_values["teacher"]
            ),
            student=(
                None
                if epsilon_successor_values["student"] is None
                else _causal_auxiliary_head_config_from_mapping(
                    epsilon_successor_values["student"]
                )
            ),
            decoder=_causal_auxiliary_head_config_from_mapping(
                epsilon_successor_values["decoder"]
            ),
            probe_only=bool(epsilon_successor_values["probe_only"]),
        )
    )
    return ContinuousSITConfig(
        scale_count=scale_count,
        coefficient_serialization=ImageCoefficientSerialization.from_mapping(
            config["coefficient_serialization"]
        ),
        tokens_per_scale=tokens_per_scale,
        patch_dimensions=patch_dimensions,
        hidden_dim=int(config["hidden_dim"]),
        latent_dim=int(config["latent_dim"]),
        projection_bias=bool(config["projection_bias"]),
        stop_gradient_across_scale_boundaries=bool(
            config["stop_gradient_across_scale_boundaries"]
        ),
        projection_factorization=projection_factorization,
        independent_projection=independent_projection,
        tied_projection=tied_projection,
        metadata_rvq=metadata_rvq,
        metadata_rvq_stage_count=int(
            metadata_values["active_stage_count"]
        ),
        metadata_rvq_rate_adaptive_stages=bool(
            metadata_values["rate_adaptive_stages"]
        ),
        metadata_rvq_data_supported_initialization=bool(
            metadata_values["data_supported_initialization"]
        ),
        metadata_rvq_fit_loss_weight=float(
            metadata_values["fit_loss_weight"]
        ),
        encoder_backbone=_transformer_config_from_mapping(
            config["encoder_backbone"]
        ),
        decoder_backbone=_transformer_config_from_mapping(
            config["decoder_backbone"]
        ),
        epsilon_successor=epsilon_successor,
    )


def sparse_multilod_sit_config_from_mapping(
    config: Mapping[str, object],
) -> SparseMultiLODSITConfig:
    """Construct the explicit open-depth route and address configuration."""

    values = config["sparse_multilod"]
    route = values["route_codec"]
    return SparseMultiLODSITConfig(
        ordinal_bits=int(values["ordinal_bits"]),
        scale_bits=int(values["scale_bits"]),
        frontier_hidden_dim=int(values["frontier_hidden_dim"]),
        frontier_prior_pseudocount=float(
            values["frontier_prior_pseudocount"]
        ),
        route_codec=SparseTreeRouteCodecConfig(
            token_count=int(route["token_count"]),
            codebook_size=int(route["codebook_size"]),
            hidden_dim=int(route["hidden_dim"]),
            maximum_scale_count=int(route["maximum_scale_count"]),
            ordinal_bits=int(values["ordinal_bits"]),
            scale_bits=int(values["scale_bits"]),
        ),
    )


def stochastic_sit_routing_config_from_mapping(
    config: Mapping[str, object],
) -> StochasticSITRoutingConfig:
    """Construct the opt-in routing attachments for a successor codec."""

    routing_values = config["stochastic_routing"]
    coefficient_values = routing_values["coefficient_support"]
    latent_values = routing_values["latent_emission"]
    epsilon_successor_values = config["epsilon_successor"]
    coefficient_support = (
        None
        if coefficient_values is None
        else StochasticCoefficientSupportConfig(
            head=_causal_auxiliary_head_config_from_mapping(
                epsilon_successor_values["student"]
            ),
            relative_epsilon=float(
                coefficient_values["relative_epsilon"]
            ),
            target_epsilon_index=int(
                coefficient_values["target_epsilon_index"]
            ),
            temperature=float(coefficient_values["temperature"]),
            initial_full_mask_probability=float(
                coefficient_values["initial_full_mask_probability"]
            ),
            scale_cells_per_patch=tuple(
                int(value) for value in config["cells_per_patch"]
            ),
        )
    )
    latent_emission = (
        None
        if latent_values is None
        else StochasticLatentEmissionConfig(
            temperature=float(latent_values["temperature"]),
            initial_retention_probability=float(
                latent_values["initial_retention_probability"]
            ),
            normalization_epsilon=float(
                latent_values["normalization_epsilon"]
            ),
        )
    )
    return StochasticSITRoutingConfig(
        coefficient_support=coefficient_support,
        latent_emission=latent_emission,
    )


def ztp_sit_sparsity_config_from_mapping(
    config: Mapping[str, object],
) -> ZTPSITSparsityConfig:
    """Construct one causal support law shared by encoder and decoder."""

    values = config["ztp_sparsity"]
    support_values = values["shared_support_route"]
    routing_values = values["routing_rvq"]
    return ZTPSITSparsityConfig(
        shared_support_route=(
            None
            if support_values is None
            else SharedCausalSupportRouteConfig(
                relative_epsilon=float(
                    support_values["relative_epsilon"]
                ),
                decision=str(support_values["decision"]),
                empty_category_id=int(
                    support_values["empty_category_id"]
                ),
            )
        ),
        routing_rvq=ZTPMaskOperandRVQConfig(
            events_per_group=int(routing_values["events_per_group"]),
            index_bits=int(routing_values["index_bits"]),
            residual_word_bits=int(
                routing_values["residual_word_bits"]
            ),
            stage_count=int(routing_values["stage_count"]),
            codebook_size=int(routing_values["codebook_size"]),
            hidden_dim=int(config["hidden_dim"]),
            layout=str(routing_values["layout"]),
            document_latent_dim=int(
                routing_values["document_latent_dim"]
            ),
            exact_residuals=bool(routing_values["exact_residuals"]),
        ),
        routing_rvq_fit_loss_weight=float(
            routing_values["fit_loss_weight"]
        ),
    )


__all__ = [
    "continuous_sit_config_from_mapping",
    "scale_token_counts",
    "sparse_multilod_sit_config_from_mapping",
    "stochastic_sit_routing_config_from_mapping",
    "ztp_sit_sparsity_config_from_mapping",
]
