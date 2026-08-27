"""One explicit configuration lowering for the literal task-basis SiT."""

from collections.abc import Mapping

import torch
from de_fault_transformer.config import FFNConfig
from de_fault_transformer.factorized_projection import IndependentProjectionConfig
from de_fault_transformer.integer_metadata_rvq import IntegerMetadataRVQConfig

from src.dnn.modules.task_basis_tokenizer_config import (
    TaskBasisSITConfig,
    TaskBasisTransformerConfig,
)
from src.dnn.modules.epsilon_ztc_estimator import EpsilonZTCEstimatorConfig
from src.dnn.modules.task_basis_graph_field_rvq import GraphFieldRVQConfig


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _optional_string(value: object) -> str | None:
    match value:
        case None:
            return None
        case str() as text:
            return text
        case unsupported:
            raise TypeError(f"unsupported optional string {unsupported!r}")


def _projection(values: Mapping[str, object]) -> IndependentProjectionConfig:
    return IndependentProjectionConfig(
        backend=str(values["backend"]),
        bias=bool(values["bias"]),
        seed=int(values["seed"]),
        rht_seed=int(values["rht_seed"]),
        regularization_weight=float(values["regularization_weight"]),
        row_plan_growth_factor=float(values["row_plan_growth_factor"]),
    )


def _ffn(values: Mapping[str, object], hidden_dim: int) -> FFNConfig:
    return FFNConfig(
        hidden_dim=hidden_dim,
        ffn_dim=int(values["intermediate_dim"]),
        activation=str(values["activation"]),
        num_experts=int(values["num_experts"]),
        top_k=int(values["top_k"]),
        num_shared_experts=int(values["num_shared_experts"]),
        n_group=int(values["n_group"]),
        topk_group=int(values["topk_group"]),
        moe_intermediate_size=int(values["expert_intermediate_dim"]),
        scoring_func=str(values["scoring_func"]),
        norm_topk_prob=bool(values["normalize_top_k"]),
        router_compute_dtype=str(values["router_compute_dtype"]),
        moe_activation=str(values["moe_activation"]),
        parallel_dense_moe=bool(values["parallel_dense_moe"]),
        residual_dense_gelu=bool(values["residual_dense_gelu"]),
        model_execution_mode=str(values["model_execution_mode"]),
        portable_expert_kernel=_optional_string(
            values["portable_expert_kernel"]
        ),
        portable_expert_precision=_optional_string(
            values["portable_expert_precision"]
        ),
        sm120_weight_gradient_policy=str(
            values["sm120_weight_gradient_policy"]
        ),
        sm120_weight_gradient_row_tiles_per_split=int(
            values["sm120_weight_gradient_row_tiles_per_split"]
        ),
        sm120_weight_gradient_max_splits=int(
            values["sm120_weight_gradient_max_splits"]
        ),
        sm120_weight_gradient_workspace_bytes=int(
            values["sm120_weight_gradient_workspace_bytes"]
        ),
        sm120_static_fp8_weight_shadows=bool(
            values["sm120_static_fp8_weight_shadows"]
        ),
        training_precision=str(values["training_precision"]),
        router_bias_update_rate=float(values["router_bias_update_rate"]),
        quack_dynamic_scheduler=bool(values["quack_dynamic_scheduler"]),
    )


def _transformer(values: Mapping[str, object]) -> TaskBasisTransformerConfig:
    hidden_dim = int(values["hidden_dim"])
    return TaskBasisTransformerConfig(
        num_layers=int(values["num_layers"]),
        num_heads=int(values["num_heads"]),
        hidden_dim=hidden_dim,
        normalization_eps=float(values["normalization_eps"]),
        context_length=int(values["context_length"]),
        attention_backend=str(values["attention_backend"]),
        attention_native_kernel_target=_optional_string(
            values["attention_native_kernel_target"]
        ),
        rope_native_kernel_target=_optional_string(
            values["rope_native_kernel_target"]
        ),
        ffn_native_kernel_target=_optional_string(
            values["ffn_native_kernel_target"]
        ),
        rope_dims=tuple(int(value) for value in values["rope_dims"]),
        rope_kind=str(values["rope_kind"]),
        rope_theta=float(values["rope_theta"]),
        rotary_dims=int(values["rotary_dims"]),
        projection=_projection(values["projection"]),
        ffn=_ffn(values["ffn"], hidden_dim),
    )


def task_basis_sit_config_from_mapping(
    values: Mapping[str, object],
) -> TaskBasisSITConfig:
    metadata = values["metadata_rvq"]
    sparsity = values["metadata_sparsity_rvq"]
    intrinsic = sparsity["intrinsic_field"]
    realized = sparsity["realized_graph"]
    estimator = values["epsilon_ztc_estimator"]
    return TaskBasisSITConfig(
        hidden_dim=int(values["hidden_dim"]),
        latent_dim=int(values["latent_dim"]),
        basis_row_embedding=_projection(values["basis_row_embedding"]),
        basis_row_unembedding=_projection(values["basis_row_unembedding"]),
        metadata_rvq=IntegerMetadataRVQConfig(
            descriptor_width=int(metadata["descriptor_width"]),
            codebook_sizes=tuple(int(value) for value in metadata["codebook_sizes"]),
            exact_residual_radix=int(metadata["exact_residual_radix"]),
            token_id_base=int(metadata["token_id_base"]),
            codebook_initial_span=float(metadata["codebook_initial_span"]),
        ),
        metadata_rvq_dtype=DTYPES[str(metadata["dtype"])],
        metadata_rvq_stage_count=int(metadata["active_stage_count"]),
        metadata_rvq_data_supported_initialization=bool(
            metadata["data_supported_initialization"]
        ),
        intrinsic_sparsity_rvq=GraphFieldRVQConfig(
            field_width=int(intrinsic["field_width"]),
            block_width=int(intrinsic["block_width"]),
            stage_count=int(intrinsic["stage_count"]),
            codebook_size=int(intrinsic["codebook_size"]),
        ),
        realized_sparsity_rvq=GraphFieldRVQConfig(
            field_width=int(realized["field_width"]),
            block_width=int(realized["block_width"]),
            stage_count=int(realized["stage_count"]),
            codebook_size=int(realized["codebook_size"]),
        ),
        epsilon_ztc_estimator=EpsilonZTCEstimatorConfig(
            num_heads=int(estimator["num_heads"]),
            normalization_eps=float(estimator["normalization_eps"]),
            context_length=int(estimator["context_length"]),
            attention_backend=str(estimator["attention_backend"]),
            attention_native_kernel_target=_optional_string(
                estimator["attention_native_kernel_target"]
            ),
            rope_native_kernel_target=_optional_string(
                estimator["rope_native_kernel_target"]
            ),
            rope_dims=tuple(int(value) for value in estimator["rope_dims"]),
            rope_kind=str(estimator["rope_kind"]),
            rope_theta=float(estimator["rope_theta"]),
            rotary_dims=int(estimator["rotary_dims"]),
            projection=_projection(estimator["projection"]),
            minimum_precision=float(estimator["minimum_precision"]),
            query_block_size=int(estimator["query_block_size"]),
            key_block_size=int(estimator["key_block_size"]),
        ),
        encoder_backbone=_transformer(values["encoder_backbone"]),
        decoder_backbone=_transformer(values["decoder_backbone"]),
    )


__all__ = ["DTYPES", "task_basis_sit_config_from_mapping"]
