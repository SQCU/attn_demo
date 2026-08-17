"""Configuration mapping for the continuous spectral tokenizer."""

from collections.abc import Mapping

import torch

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
    EpsilonZTCFieldEstimatorConfig,
    EpsilonZTCRVQRateConfig,
    SparseMultiLODSITConfig,
)
from src.data import ImageCoefficientSerialization


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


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
    ffn_values: Mapping[str, object],
) -> FFNConfig:
    return FFNConfig(
        hidden_dim=int(config["hidden_dim"]),
        ffn_dim=int(ffn_values["intermediate_dim"]),
        activation=str(ffn_values["activation"]),
        num_experts=int(ffn_values["num_experts"]),
        top_k=int(ffn_values["top_k"]),
        num_shared_experts=int(ffn_values["num_shared_experts"]),
        n_group=int(ffn_values["n_group"]),
        topk_group=int(ffn_values["topk_group"]),
        moe_intermediate_size=int(ffn_values["expert_intermediate_dim"]),
        scoring_func=str(ffn_values["scoring_func"]),
        norm_topk_prob=bool(ffn_values["normalize_top_k"]),
        router_compute_dtype=str(ffn_values["router_compute_dtype"]),
        moe_activation=str(ffn_values["moe_activation"]),
        parallel_dense_moe=bool(ffn_values["parallel_dense_moe"]),
        residual_dense_gelu=bool(ffn_values["residual_dense_gelu"]),
        model_execution_mode=str(ffn_values["model_execution_mode"]),
        portable_expert_kernel=(
            None
            if ffn_values["portable_expert_kernel"] is None
            else str(ffn_values["portable_expert_kernel"])
        ),
        portable_expert_precision=(
            None
            if ffn_values["portable_expert_precision"] is None
            else str(ffn_values["portable_expert_precision"])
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
        training_precision=str(ffn_values["training_precision"]),
        router_bias_update_rate=float(
            ffn_values["router_bias_update_rate"]
        ),
        quack_dynamic_scheduler=bool(
            ffn_values["quack_dynamic_scheduler"]
        ),
    )


def _transformer_config_from_mapping(
    config: Mapping[str, object],
) -> ContinuousSITTransformerConfig:
    ffn_values = config["ffn"]
    return ContinuousSITTransformerConfig(
        num_layers=int(config["num_layers"]),
        num_heads=int(config["num_heads"]),
        hidden_dim=int(config["hidden_dim"]),
        normalization_eps=float(config["normalization_eps"]),
        projection_bias=bool(config["projection_bias"]),
        context_length=int(config["context_length"]),
        attention_backend=str(config["attention_backend"]),
        attention_native_kernel_target=(
            None
            if config["attention_native_kernel_target"] is None
            else str(config["attention_native_kernel_target"])
        ),
        rope_native_kernel_target=(
            None
            if config.get("rope_native_kernel_target") is None
            else str(config["rope_native_kernel_target"])
        ),
        ffn_native_kernel_target=(
            None
            if config["ffn_native_kernel_target"] is None
            else str(config["ffn_native_kernel_target"])
        ),
        rope_dims=tuple(int(value) for value in config["rope_dims"]),
        rope_kind=str(config["rope_kind"]),
        rope_theta=float(config["rope_theta"]),
        rotary_dims=int(config["rotary_dims"]),
        projection=IndependentProjectionConfig(
            backend=str(config["projection"]["backend"]),
            bias=bool(config["projection"]["bias"]),
            seed=int(config["projection"]["seed"]),
            rht_seed=int(config["projection"]["rht_seed"]),
            regularization_weight=0.0,
            row_plan_growth_factor=float(
                config["projection"]["row_plan_growth_factor"]
            ),
        ),
        ffn=_ffn_config_from_mapping(config, ffn_values),
    )


def _causal_auxiliary_head_config_from_mapping(
    config: Mapping[str, object],
) -> CausalAuxiliaryHeadConfig:
    projection_values = config["projection"]
    projection = IndependentProjectionConfig(
        backend=str(projection_values["backend"]),
        bias=bool(projection_values["bias"]),
        seed=int(projection_values["seed"]),
        rht_seed=int(projection_values["rht_seed"]),
        regularization_weight=0.0,
        row_plan_growth_factor=float(
            projection_values["row_plan_growth_factor"]
        ),
    )
    return CausalAuxiliaryHeadConfig(
        hidden_dim=int(config["hidden_dim"]),
        conditioning_dim=int(config["conditioning_dim"]),
        output_dim=int(config["output_dim"]),
        num_heads=int(config["num_heads"]),
        normalization_eps=float(config["normalization_eps"]),
        context_length=int(config["context_length"]),
        attention_backend=str(config["attention_backend"]),
        rope_dims=tuple(int(value) for value in config["rope_dims"]),
        rope_kind=str(config["rope_kind"]),
        rope_theta=float(config["rope_theta"]),
        rotary_dims=int(config["rotary_dims"]),
        projection=projection,
        native_kernel_target=(
            None
            if config["native_kernel_target"] is None
            else str(config["native_kernel_target"])
        ),
        rope_native_kernel_target=(
            None
            if config.get("rope_native_kernel_target") is None
            else str(config["rope_native_kernel_target"])
        ),
    )


def epsilon_ztc_field_config_from_mapping(
    config: Mapping[str, object],
) -> EpsilonZTCFieldEstimatorConfig:
    projection_values = config["projection"]
    projection = IndependentProjectionConfig(
        backend=str(projection_values["backend"]),
        bias=bool(projection_values["bias"]),
        seed=int(projection_values["seed"]),
        rht_seed=int(projection_values["rht_seed"]),
        regularization_weight=0.0,
        row_plan_growth_factor=float(
            projection_values["row_plan_growth_factor"]
        ),
    )
    contextualizer = CausalAuxiliaryHeadConfig(
        hidden_dim=int(config["hidden_dim"]),
        conditioning_dim=None,
        output_dim=8,
        num_heads=int(config["num_heads"]),
        normalization_eps=float(config["normalization_eps"]),
        context_length=int(config["context_length"]),
        attention_backend=str(config["attention_backend"]),
        rope_dims=tuple(int(value) for value in config["rope_dims"]),
        rope_kind=str(config["rope_kind"]),
        rope_theta=float(config["rope_theta"]),
        rotary_dims=int(config["rotary_dims"]),
        projection=projection,
        native_kernel_target=(
            None
            if config["native_kernel_target"] is None
            else str(config["native_kernel_target"])
        ),
        rope_native_kernel_target=(
            None
            if config.get("rope_native_kernel_target") is None
            else str(config["rope_native_kernel_target"])
        ),
    )
    rate_values = config["rvq_rate_selector"]
    rate_selector = (
        None
        if rate_values is None
        else EpsilonZTCRVQRateConfig(
            kind=str(rate_values["kind"]),
            minimum_stage_count=int(rate_values["minimum_stage_count"]),
            maximum_relative_residual=float(
                rate_values["maximum_relative_residual"]
            ),
            normalization_floor=float(rate_values["normalization_floor"]),
        )
    )
    return EpsilonZTCFieldEstimatorConfig(
        contextualizer=contextualizer,
        minimum_precision=float(config["minimum_precision"]),
        rvq_stage_count=int(config["rvq_stage_count"]),
        rvq_codebook_size=int(config["rvq_codebook_size"]),
        rvq_document_latent_dim=int(config["rvq_document_latent_dim"]),
        rvq_index_bits=int(config["rvq_index_bits"]),
        quantizer=str(config["quantizer"]),
        rvq_rate_selector=rate_selector,
    )


def continuous_sit_config_from_mapping(
    config: Mapping[str, object],
    patch_dimensions: tuple[int, ...],
) -> ContinuousSITConfig:
    """Construct the paper-scale continuous tokenizer configuration."""

    open_depth = bool(config["coefficient_serialization"]["variable_depth"])
    scale_count = None if open_depth else int(config["scale_count"])
    tokens_per_scale = None if open_depth else scale_token_counts(config)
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
        exact_residual_radix=int(metadata_values["exact_residual_radix"]),
        token_id_base=int(metadata_values["token_id_base"]),
        codebook_initial_span=float(
            metadata_values["codebook_initial_span"]
        ),
        emit_exact_residual=bool(metadata_values["emit_exact_residual"]),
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
    epsilon_ztc_field_values = config["epsilon_ztc_field"]
    epsilon_ztc_field = (
        None
        if epsilon_ztc_field_values is None
        else epsilon_ztc_field_config_from_mapping(
            epsilon_ztc_field_values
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
        projection_factorization=projection_factorization,
        independent_projection=independent_projection,
        tied_projection=tied_projection,
        metadata_rvq=metadata_rvq,
        metadata_rvq_dtype=DTYPES[str(metadata_values["dtype"])],
        metadata_rvq_stage_count=int(
            metadata_values["active_stage_count"]
        ),
        metadata_rvq_emit_exact_residual=bool(
            metadata_values["emit_exact_residual"]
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
        epsilon_ztc_field=epsilon_ztc_field,
    )


def sparse_multilod_sit_config_from_mapping(
    config: Mapping[str, object],
) -> SparseMultiLODSITConfig:
    """Construct the explicit open-depth route and address configuration."""

    values = config["sparse_multilod"]
    sample_weighting = values.get("sample_weighting")
    if sample_weighting is None:
        sample_weighting_function = "supplied_count_budget"
        sample_weighting_count_bounds = None
        sample_weighting_budget_selection = "estimator_selected_documents"
    else:
        sample_weighting_function = str(sample_weighting["function"])
        sample_weighting_budget_selection = str(
            sample_weighting.get(
                "budget_selection", "estimator_selected_documents"
            )
        )
        bounds = sample_weighting.get("count_bounds")
        sample_weighting_count_bounds = (
            None
            if bounds is None
            else (int(bounds["minimum"]), int(bounds["maximum"]))
        )
    return SparseMultiLODSITConfig(
        route_prior_pseudocount=float(
            values["route_prior_pseudocount"]
        ),
        scale_normalization_fractional_bits=int(
            values["scale_normalization_fractional_bits"]
        ),
        sample_weighting_function=sample_weighting_function,
        sample_weighting_count_bounds=sample_weighting_count_bounds,
        sample_weighting_budget_selection=(
            sample_weighting_budget_selection
        ),
    )


__all__ = [
    "continuous_sit_config_from_mapping",
    "scale_token_counts",
    "sparse_multilod_sit_config_from_mapping",
]
