"""One explicit configuration lowering for the literal task-basis SiT."""

from collections.abc import Mapping

import torch
from de_fault_transformer.config import FFNConfig
from de_fault_transformer.factorized_projection import IndependentProjectionConfig
from de_fault_transformer.integer_metadata_rvq import IntegerMetadataRVQConfig

from codec.literal_numeric import literal_fields, literal_string
from codec.sit_execution_recipe import execution_recipe_from_mapping
from src.dnn.modules.epsilon_ztc_estimator import EpsilonZTCEstimatorConfig
from src.dnn.modules.projected_attention_config import ProjectedAttentionConfig
from src.dnn.modules.task_basis_graph_field_rvq import GraphFieldRVQConfig
from src.dnn.modules.task_basis_tokenizer_config import (
    TaskBasisSITConfig,
    TaskBasisTransformerConfig,
)


def dtype_from_name(value: object, scope: str) -> torch.dtype:
    """Lower one exact configured scalar dtype without a name registry."""

    match literal_string(value, scope):
        case "float32":
            return torch.float32
        case "float16":
            return torch.float16
        case "bfloat16":
            return torch.bfloat16
        case unsupported:
            raise ValueError(f"unsupported {scope} {unsupported!r}")


_ATTENTION_INTEGERS = ("num_heads", "context_length", "rotary_dims")
_ATTENTION_REALS = ("rope_theta",)
_ATTENTION_STRINGS = ("attention_backend", "flex_kernel_backend", "rope_kind")
_ATTENTION_OPTIONAL_STRINGS = (
    "attention_native_kernel_target",
    "rope_native_kernel_target",
)
_ATTENTION_INTEGER_LISTS = ("rope_dims",)


def _projection(values: object, scope: str) -> IndependentProjectionConfig:
    return IndependentProjectionConfig(
        **literal_fields(
            values,
            scope,
            strings=("backend",),
            integers=("seed", "rht_seed"),
            reals=("regularization_weight", "row_plan_growth_factor"),
            booleans=("bias",),
        )
    )


def _ffn(values: object, hidden_dim: int, scope: str) -> FFNConfig:
    fields = literal_fields(
        values,
        scope,
        strings=(
            "activation",
            "training_precision",
            "scoring_func",
            "router_compute_dtype",
            "moe_activation",
            "model_execution_mode",
            "sm120_weight_gradient_policy",
        ),
        optional_strings=("portable_expert_kernel", "portable_expert_precision"),
        integers=(
            "intermediate_dim",
            "num_experts",
            "top_k",
            "num_shared_experts",
            "n_group",
            "topk_group",
            "expert_intermediate_dim",
            "sm120_weight_gradient_row_tiles_per_split",
            "sm120_weight_gradient_max_splits",
            "sm120_weight_gradient_workspace_bytes",
        ),
        reals=("router_bias_update_rate",),
        booleans=(
            "normalize_top_k",
            "parallel_dense_moe",
            "residual_dense_gelu",
            "sm120_static_fp8_weight_shadows",
            "quack_dynamic_scheduler",
        ),
    )
    fields["ffn_dim"] = fields.pop("intermediate_dim")
    fields["moe_intermediate_size"] = fields.pop("expert_intermediate_dim")
    fields["norm_topk_prob"] = fields.pop("normalize_top_k")
    return FFNConfig(hidden_dim=hidden_dim, **fields)


def _attention(fields: dict[str, object]) -> ProjectedAttentionConfig:
    return ProjectedAttentionConfig(
        **{name: fields.pop(name) for name in ProjectedAttentionConfig._fields}
    )


def _transformer(values: object, scope: str) -> TaskBasisTransformerConfig:
    fields = literal_fields(
        values,
        scope,
        strings=_ATTENTION_STRINGS,
        optional_strings=_ATTENTION_OPTIONAL_STRINGS + ("ffn_native_kernel_target",),
        integers=_ATTENTION_INTEGERS + ("num_layers", "hidden_dim"),
        reals=_ATTENTION_REALS + ("normalization_eps",),
        integer_lists=_ATTENTION_INTEGER_LISTS,
        mappings=("projection", "ffn"),
    )
    projection = _projection(fields.pop("projection"), f"{scope} projection")
    ffn = _ffn(fields.pop("ffn"), fields["hidden_dim"], f"{scope} FFN")
    attention = _attention(fields)
    return TaskBasisTransformerConfig(
        **fields,
        projection=projection,
        ffn=ffn,
        attention=attention,
    )


def _graph_field(values: object, scope: str) -> GraphFieldRVQConfig:
    return GraphFieldRVQConfig(
        **literal_fields(
            values,
            scope,
            integers=("field_width", "block_width", "stage_count", "codebook_size"),
        )
    )


def _metadata(values: object) -> tuple[IntegerMetadataRVQConfig, torch.dtype, int]:
    scope = "metadata RVQ"
    fields = literal_fields(
        values,
        scope,
        strings=("dtype",),
        integers=(
            "descriptor_width",
            "active_stage_count",
            "exact_residual_radix",
            "token_id_base",
        ),
        reals=("codebook_initial_span",),
        integer_lists=("codebook_sizes",),
    )
    dtype = dtype_from_name(fields.pop("dtype"), f"{scope} dtype")
    stage_count = fields.pop("active_stage_count")
    return IntegerMetadataRVQConfig(**fields), dtype, stage_count


def _estimator(values: object) -> EpsilonZTCEstimatorConfig:
    scope = "epsilon-ZTC estimator"
    fields = literal_fields(
        values,
        scope,
        strings=_ATTENTION_STRINGS,
        optional_strings=_ATTENTION_OPTIONAL_STRINGS,
        integers=_ATTENTION_INTEGERS + ("query_block_size", "key_block_size"),
        reals=_ATTENTION_REALS + ("normalization_eps", "minimum_precision"),
        integer_lists=_ATTENTION_INTEGER_LISTS,
        mappings=("projection",),
    )
    projection = _projection(fields.pop("projection"), f"{scope} projection")
    attention = _attention(fields)
    return EpsilonZTCEstimatorConfig(
        **fields,
        projection=projection,
        attention=attention,
    )


def task_basis_sit_config_from_mapping(
    values: Mapping[str, object],
) -> TaskBasisSITConfig:
    fields = literal_fields(
        values,
        "task-basis model",
        strings=("dtype",),
        integers=("initialization_seed", "hidden_dim", "latent_dim", "coefficients_per_patch"),
        reals=("coefficient_projection_gain_exponent",),
        mappings=(
            "task_basis_loss",
            "coefficient_support_energy",
            "basis_row_embedding",
            "basis_row_unembedding",
            "metadata_rvq",
            "metadata_sparsity_rvq",
            "epsilon_ztc_estimator",
            "encoder_backbone",
            "decoder_backbone",
        ),
        optional=("execution_recipe",),
    )
    match values:
        case {"execution_recipe": recipe}:
            execution_recipe_from_mapping(recipe)
        case _:
            pass
    dtype_from_name(fields.pop("dtype"), "model dtype")
    fields.pop("initialization_seed")
    fields.pop("coefficient_support_energy")
    literal_fields(
        fields.pop("task_basis_loss"),
        "task-basis loss",
        reals=(
            "coefficient_value",
            "realized_support",
            "intrinsic_sparsity_field",
            "epsilon_ztc_estimator",
            "metadata_rvq",
        ),
    )
    sparsity = literal_fields(
        fields.pop("metadata_sparsity_rvq"),
        "metadata sparsity RVQ",
        mappings=("intrinsic_field", "realized_graph"),
    )
    metadata, metadata_dtype, metadata_stages = _metadata(
        fields.pop("metadata_rvq")
    )
    embedding = _projection(
        fields.pop("basis_row_embedding"), "basis-row embedding projection"
    )
    unembedding = _projection(
        fields.pop("basis_row_unembedding"), "basis-row unembedding projection"
    )
    estimator = _estimator(fields.pop("epsilon_ztc_estimator"))
    encoder = _transformer(fields.pop("encoder_backbone"), "encoder transformer")
    decoder = _transformer(fields.pop("decoder_backbone"), "decoder transformer")
    return TaskBasisSITConfig(
        **fields,
        basis_row_embedding=embedding,
        basis_row_unembedding=unembedding,
        metadata_rvq=metadata,
        metadata_rvq_dtype=metadata_dtype,
        metadata_rvq_stage_count=metadata_stages,
        intrinsic_sparsity_rvq=_graph_field(
            sparsity["intrinsic_field"], "intrinsic-field RVQ"
        ),
        realized_sparsity_rvq=_graph_field(
            sparsity["realized_graph"], "realized-graph RVQ"
        ),
        epsilon_ztc_estimator=estimator,
        encoder_backbone=encoder,
        decoder_backbone=decoder,
    )


__all__ = ["dtype_from_name", "task_basis_sit_config_from_mapping"]
