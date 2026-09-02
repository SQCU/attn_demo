"""One explicit configuration lowering for the literal task-basis SiT."""

from collections.abc import Mapping

import torch
from de_fault_transformer.config import FFNConfig
from de_fault_transformer.factorized_projection import IndependentProjectionConfig
from de_fault_transformer.integer_metadata_rvq import IntegerMetadataRVQConfig

from codec.literal_numeric import (
    literal_boolean,
    literal_integer,
    literal_real,
    literal_string,
    optional_string,
    reduce_typed_mapping,
)
from codec.sit_execution_recipe import execution_recipe_from_mapping
from src.dnn.modules.epsilon_ztc_estimator import EpsilonZTCEstimatorConfig
from src.dnn.modules.projected_attention_config import ProjectedAttentionConfig
from src.dnn.modules.task_basis_graph_field_rvq import GraphFieldRVQConfig
from src.dnn.modules.task_basis_tokenizer_config import (
    TaskBasisSITConfig,
    TaskBasisTransformerConfig,
)


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _literal_mapping(value: object, scope: str) -> Mapping[str, object]:
    match value:
        case Mapping() as mapping:
            return mapping
        case malformed:
            raise TypeError(f"{scope} is not a mapping: {malformed!r}")


def _literal_integer_list(value: object, scope: str) -> tuple[int, ...]:
    match value:
        case list() as values:
            return tuple(literal_integer(item, scope) for item in values)
        case malformed:
            raise TypeError(f"{scope} is not a list: {malformed!r}")


def _metadata_dtype(value: object, scope: str) -> torch.dtype:
    name = literal_string(value, scope)
    match name in DTYPES:
        case True:
            return DTYPES[name]
        case False:
            raise ValueError(f"unsupported metadata RVQ dtype {name!r}")


_PROJECTION_FIELDS = {
    "backend": literal_string,
    "bias": literal_boolean,
    "seed": literal_integer,
    "rht_seed": literal_integer,
    "regularization_weight": literal_real,
    "row_plan_growth_factor": literal_real,
}

_FFN_FIELDS = {
    "intermediate_dim": literal_integer,
    "activation": literal_string,
    "num_experts": literal_integer,
    "top_k": literal_integer,
    "num_shared_experts": literal_integer,
    "n_group": literal_integer,
    "topk_group": literal_integer,
    "expert_intermediate_dim": literal_integer,
    "training_precision": literal_string,
    "scoring_func": literal_string,
    "normalize_top_k": literal_boolean,
    "router_compute_dtype": literal_string,
    "moe_activation": literal_string,
    "parallel_dense_moe": literal_boolean,
    "residual_dense_gelu": literal_boolean,
    "model_execution_mode": literal_string,
    "portable_expert_kernel": optional_string,
    "portable_expert_precision": optional_string,
    "sm120_weight_gradient_policy": literal_string,
    "sm120_weight_gradient_row_tiles_per_split": literal_integer,
    "sm120_weight_gradient_max_splits": literal_integer,
    "sm120_weight_gradient_workspace_bytes": literal_integer,
    "sm120_static_fp8_weight_shadows": literal_boolean,
    "router_bias_update_rate": literal_real,
    "quack_dynamic_scheduler": literal_boolean,
}

_FFN_RENAMES = {
    "intermediate_dim": "ffn_dim",
    "expert_intermediate_dim": "moe_intermediate_size",
    "normalize_top_k": "norm_topk_prob",
}

_ATTENTION_FIELDS = {
    "num_heads": literal_integer,
    "context_length": literal_integer,
    "attention_backend": literal_string,
    "attention_native_kernel_target": optional_string,
    "rope_native_kernel_target": optional_string,
    "rope_dims": _literal_integer_list,
    "rope_kind": literal_string,
    "rope_theta": literal_real,
    "rotary_dims": literal_integer,
}

_TRANSFORMER_FIELDS = {
    "num_layers": literal_integer,
    "hidden_dim": literal_integer,
    "normalization_eps": literal_real,
    "ffn_native_kernel_target": optional_string,
    **_ATTENTION_FIELDS,
    "projection": _literal_mapping,
    "ffn": _literal_mapping,
}

_GRAPH_FIELDS = {
    "field_width": literal_integer,
    "block_width": literal_integer,
    "stage_count": literal_integer,
    "codebook_size": literal_integer,
}

_METADATA_FIELDS = {
    "dtype": _metadata_dtype,
    "descriptor_width": literal_integer,
    "codebook_sizes": _literal_integer_list,
    "active_stage_count": literal_integer,
    "exact_residual_radix": literal_integer,
    "token_id_base": literal_integer,
    "codebook_initial_span": literal_real,
}

_ESTIMATOR_FIELDS = {
    "normalization_eps": literal_real,
    **_ATTENTION_FIELDS,
    "minimum_precision": literal_real,
    "query_block_size": literal_integer,
    "key_block_size": literal_integer,
    "projection": _literal_mapping,
}

_MODEL_FIELDS = {
    "dtype": literal_string,
    "initialization_seed": literal_integer,
    "hidden_dim": literal_integer,
    "latent_dim": literal_integer,
    "task_basis_loss": _literal_mapping,
    "basis_row_embedding": _literal_mapping,
    "basis_row_unembedding": _literal_mapping,
    "metadata_rvq": _literal_mapping,
    "metadata_sparsity_rvq": _literal_mapping,
    "epsilon_ztc_estimator": _literal_mapping,
    "encoder_backbone": _literal_mapping,
    "decoder_backbone": _literal_mapping,
}


def _projection(values: object) -> IndependentProjectionConfig:
    return IndependentProjectionConfig(
        **reduce_typed_mapping(values, _PROJECTION_FIELDS, "projection")
    )


def _ffn(values: object, hidden_dim: int) -> FFNConfig:
    return FFNConfig(
        hidden_dim=hidden_dim,
        **reduce_typed_mapping(
            values,
            _FFN_FIELDS,
            "transformer FFN",
            renames=_FFN_RENAMES,
        ),
    )


def _take(values: dict[str, object], names: Mapping[str, object]) -> dict[str, object]:
    return {name: values.pop(name) for name in names}


def _transformer(values: object) -> TaskBasisTransformerConfig:
    retained = reduce_typed_mapping(values, _TRANSFORMER_FIELDS, "transformer")
    projection = _projection(retained.pop("projection"))
    ffn = _ffn(retained.pop("ffn"), retained["hidden_dim"])
    attention = ProjectedAttentionConfig(**_take(retained, _ATTENTION_FIELDS))
    return TaskBasisTransformerConfig(
        **retained,
        projection=projection,
        ffn=ffn,
        attention=attention,
    )


def _graph_field(values: object, scope: str) -> GraphFieldRVQConfig:
    return GraphFieldRVQConfig(**reduce_typed_mapping(values, _GRAPH_FIELDS, scope))


def _metadata(values: object) -> tuple[IntegerMetadataRVQConfig, torch.dtype, int]:
    retained = reduce_typed_mapping(values, _METADATA_FIELDS, "metadata RVQ")
    dtype = retained.pop("dtype")
    stage_count = retained.pop("active_stage_count")
    return IntegerMetadataRVQConfig(**retained), dtype, stage_count


def _estimator(values: object) -> EpsilonZTCEstimatorConfig:
    retained = reduce_typed_mapping(
        values, _ESTIMATOR_FIELDS, "epsilon-ZTC estimator"
    )
    projection = _projection(retained.pop("projection"))
    attention = ProjectedAttentionConfig(**_take(retained, _ATTENTION_FIELDS))
    return EpsilonZTCEstimatorConfig(
        **retained,
        projection=projection,
        attention=attention,
    )


def task_basis_sit_config_from_mapping(
    values: Mapping[str, object],
) -> TaskBasisSITConfig:
    retained = reduce_typed_mapping(
        values,
        _MODEL_FIELDS,
        "task-basis model",
        optional=("execution_recipe",),
    )
    reduce_typed_mapping(
        retained.pop("task_basis_loss"),
        {
            "coefficient_value": literal_real,
            "realized_support": literal_real,
            "intrinsic_sparsity_field": literal_real,
            "epsilon_ztc_estimator": literal_real,
            "metadata_rvq": literal_real,
        },
        "task-basis loss",
    )
    match values:
        case {"execution_recipe": recipe}:
            execution_recipe_from_mapping(recipe)
        case _:
            pass

    metadata_rvq, metadata_dtype, metadata_stage_count = _metadata(
        retained.pop("metadata_rvq")
    )
    sparsity = reduce_typed_mapping(
        retained.pop("metadata_sparsity_rvq"),
        {"intrinsic_field": _literal_mapping, "realized_graph": _literal_mapping},
        "metadata sparsity RVQ",
    )
    config = {
        "hidden_dim": retained.pop("hidden_dim"),
        "latent_dim": retained.pop("latent_dim"),
        "basis_row_embedding": _projection(retained.pop("basis_row_embedding")),
        "basis_row_unembedding": _projection(retained.pop("basis_row_unembedding")),
        "metadata_rvq": metadata_rvq,
        "metadata_rvq_dtype": metadata_dtype,
        "metadata_rvq_stage_count": metadata_stage_count,
        "intrinsic_sparsity_rvq": _graph_field(
            sparsity["intrinsic_field"], "intrinsic-field RVQ"
        ),
        "realized_sparsity_rvq": _graph_field(
            sparsity["realized_graph"], "realized-graph RVQ"
        ),
        "epsilon_ztc_estimator": _estimator(retained.pop("epsilon_ztc_estimator")),
        "encoder_backbone": _transformer(retained.pop("encoder_backbone")),
        "decoder_backbone": _transformer(retained.pop("decoder_backbone")),
    }
    return TaskBasisSITConfig(**config)


__all__ = ["DTYPES", "task_basis_sit_config_from_mapping"]
