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
from src.dnn.modules.projected_attention_config import ProjectedAttentionConfig
from src.dnn.modules.task_basis_graph_field_rvq import GraphFieldRVQConfig

from codec.literal_numeric import literal_integer, literal_real


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _exact_fields(
    values: object,
    names: tuple[str, ...],
    scope: str,
    optional: tuple[str, ...] = (),
) -> Mapping[str, object]:
    match values:
        case Mapping() as mapping:
            missing = tuple(name for name in names if name not in mapping)
            extra = tuple(
                name for name in mapping if name not in names + optional
            )
            match missing, extra:
                case (), ():
                    return mapping
                case _:
                    raise TypeError(
                        f"{scope} has missing fields {missing!r} and "
                        f"extra fields {extra!r}"
                    )
        case malformed:
            raise TypeError(f"{scope} is not a mapping: {malformed!r}")


def _literal_boolean(value: object, scope: str) -> bool:
    match value:
        case bool() as flag:
            return flag
        case malformed:
            raise TypeError(f"{scope} is not a literal boolean: {malformed!r}")


def _literal_string(value: object, scope: str) -> str:
    match value:
        case str() as text:
            return text
        case malformed:
            raise TypeError(f"{scope} is not a literal string: {malformed!r}")


def _optional_string(value: object, scope: str) -> str | None:
    match value:
        case None:
            return None
        case str() as text:
            return text
        case unsupported:
            raise TypeError(f"{scope} is not an optional string: {unsupported!r}")


def _projection(values: Mapping[str, object]) -> IndependentProjectionConfig:
    values = _exact_fields(
        values,
        (
            "backend",
            "bias",
            "seed",
            "rht_seed",
            "regularization_weight",
            "row_plan_growth_factor",
        ),
        "projection",
    )
    return IndependentProjectionConfig(
        backend=_literal_string(values["backend"], "projection backend"),
        bias=_literal_boolean(values["bias"], "projection bias"),
        seed=literal_integer(values["seed"], "projection seed"),
        rht_seed=literal_integer(values["rht_seed"], "projection RHT seed"),
        regularization_weight=literal_real(
            values["regularization_weight"],
            "projection regularization weight",
        ),
        row_plan_growth_factor=literal_real(
            values["row_plan_growth_factor"],
            "projection row-plan growth factor",
        ),
    )


def _ffn(values: Mapping[str, object], hidden_dim: int) -> FFNConfig:
    values = _exact_fields(
        values,
        (
            "intermediate_dim",
            "activation",
            "num_experts",
            "top_k",
            "num_shared_experts",
            "n_group",
            "topk_group",
            "expert_intermediate_dim",
            "training_precision",
            "scoring_func",
            "normalize_top_k",
            "router_compute_dtype",
            "moe_activation",
            "parallel_dense_moe",
            "residual_dense_gelu",
            "model_execution_mode",
            "portable_expert_kernel",
            "portable_expert_precision",
            "sm120_weight_gradient_policy",
            "sm120_weight_gradient_row_tiles_per_split",
            "sm120_weight_gradient_max_splits",
            "sm120_weight_gradient_workspace_bytes",
            "sm120_static_fp8_weight_shadows",
            "router_bias_update_rate",
            "quack_dynamic_scheduler",
        ),
        "transformer FFN",
    )
    return FFNConfig(
        hidden_dim=hidden_dim,
        ffn_dim=literal_integer(values["intermediate_dim"], "FFN dimension"),
        activation=_literal_string(values["activation"], "FFN activation"),
        num_experts=literal_integer(values["num_experts"], "FFN expert count"),
        top_k=literal_integer(values["top_k"], "FFN top-k"),
        num_shared_experts=literal_integer(
            values["num_shared_experts"], "FFN shared expert count"
        ),
        n_group=literal_integer(values["n_group"], "FFN group count"),
        topk_group=literal_integer(values["topk_group"], "FFN top-k group count"),
        moe_intermediate_size=literal_integer(
            values["expert_intermediate_dim"], "FFN expert dimension"
        ),
        scoring_func=_literal_string(values["scoring_func"], "FFN scoring function"),
        norm_topk_prob=_literal_boolean(values["normalize_top_k"], "FFN top-k normalization"),
        router_compute_dtype=_literal_string(values["router_compute_dtype"], "FFN router dtype"),
        moe_activation=_literal_string(values["moe_activation"], "FFN MoE activation"),
        parallel_dense_moe=_literal_boolean(values["parallel_dense_moe"], "FFN parallel dense MoE"),
        residual_dense_gelu=_literal_boolean(values["residual_dense_gelu"], "FFN residual dense GELU"),
        model_execution_mode=_literal_string(values["model_execution_mode"], "FFN execution mode"),
        portable_expert_kernel=_optional_string(
            values["portable_expert_kernel"], "FFN portable expert kernel"
        ),
        portable_expert_precision=_optional_string(
            values["portable_expert_precision"], "FFN portable expert precision"
        ),
        sm120_weight_gradient_policy=_literal_string(
            values["sm120_weight_gradient_policy"], "FFN SM120 gradient policy"
        ),
        sm120_weight_gradient_row_tiles_per_split=literal_integer(
            values["sm120_weight_gradient_row_tiles_per_split"], "FFN SM120 row tiles per split"
        ),
        sm120_weight_gradient_max_splits=literal_integer(
            values["sm120_weight_gradient_max_splits"], "FFN SM120 maximum splits"
        ),
        sm120_weight_gradient_workspace_bytes=literal_integer(
            values["sm120_weight_gradient_workspace_bytes"], "FFN SM120 workspace bytes"
        ),
        sm120_static_fp8_weight_shadows=_literal_boolean(
            values["sm120_static_fp8_weight_shadows"], "FFN SM120 static FP8 shadows"
        ),
        training_precision=_literal_string(values["training_precision"], "FFN training precision"),
        router_bias_update_rate=literal_real(values["router_bias_update_rate"], "FFN router bias update rate"),
        quack_dynamic_scheduler=_literal_boolean(values["quack_dynamic_scheduler"], "FFN dynamic scheduler"),
    )


def _attention(values: Mapping[str, object]) -> ProjectedAttentionConfig:
    """Lower the one flat configuration grammar to its shared product."""

    match values["rope_dims"]:
        case list() as rope_dims:
            retained_rope_dims = tuple(
                literal_integer(value, "attention RoPE dimension")
                for value in rope_dims
            )
        case malformed:
            raise TypeError(
                f"attention RoPE dimensions are not a list: {malformed!r}"
            )
    return ProjectedAttentionConfig(
        num_heads=literal_integer(values["num_heads"], "attention head count"),
        context_length=literal_integer(values["context_length"], "attention context length"),
        attention_backend=_literal_string(values["attention_backend"], "attention backend"),
        attention_native_kernel_target=_optional_string(
            values["attention_native_kernel_target"], "attention native kernel target"
        ),
        rope_native_kernel_target=_optional_string(
            values["rope_native_kernel_target"], "RoPE native kernel target"
        ),
        rope_dims=retained_rope_dims,
        rope_kind=_literal_string(values["rope_kind"], "RoPE kind"),
        rope_theta=literal_real(values["rope_theta"], "RoPE theta"),
        rotary_dims=literal_integer(values["rotary_dims"], "rotary dimension count"),
    )


def _transformer(values: Mapping[str, object]) -> TaskBasisTransformerConfig:
    values = _exact_fields(
        values,
        (
            "num_layers",
            "num_heads",
            "hidden_dim",
            "normalization_eps",
            "context_length",
            "attention_backend",
            "attention_native_kernel_target",
            "rope_native_kernel_target",
            "ffn_native_kernel_target",
            "rope_dims",
            "rope_kind",
            "rope_theta",
            "rotary_dims",
            "projection",
            "ffn",
        ),
        "transformer",
    )
    hidden_dim = literal_integer(values["hidden_dim"], "transformer hidden dimension")
    return TaskBasisTransformerConfig(
        num_layers=literal_integer(values["num_layers"], "transformer layer count"),
        hidden_dim=hidden_dim,
        normalization_eps=literal_real(values["normalization_eps"], "transformer normalization epsilon"),
        ffn_native_kernel_target=_optional_string(
            values["ffn_native_kernel_target"], "transformer FFN native kernel target"
        ),
        projection=_projection(values["projection"]),
        ffn=_ffn(values["ffn"], hidden_dim),
        attention=_attention(values),
    )


def task_basis_sit_config_from_mapping(
    values: Mapping[str, object],
) -> TaskBasisSITConfig:
    values = _exact_fields(
        values,
        (
            "dtype",
            "initialization_seed",
            "hidden_dim",
            "latent_dim",
            "task_basis_loss",
            "basis_row_embedding",
            "basis_row_unembedding",
            "metadata_rvq",
            "metadata_sparsity_rvq",
            "epsilon_ztc_estimator",
            "encoder_backbone",
            "decoder_backbone",
        ),
        "task-basis model",
        optional=("execution_recipe",),
    )
    _literal_string(values["dtype"], "model dtype")
    literal_integer(values["initialization_seed"], "model initialization seed")
    loss = _exact_fields(
        values["task_basis_loss"],
        (
            "coefficient_value",
            "realized_support",
            "intrinsic_sparsity_field",
            "epsilon_ztc_estimator",
            "metadata_rvq",
        ),
        "task-basis loss",
    )
    for name, value in loss.items():
        literal_real(value, f"task-basis loss {name}")
    match values:
        case {"execution_recipe": Mapping() as execution_recipe}:
            _exact_fields(
                execution_recipe,
                (
                    "schema",
                    "name",
                    "projection_backend",
                    "training_precision",
                    "portable_expert_kernel",
                    "portable_expert_precision",
                    "model_execution_mode",
                    "attention_backend",
                    "attention_native_kernel_target",
                    "rope_native_kernel_target",
                    "ffn_native_kernel_target",
                    "row_plan_growth_factor",
                ),
                "retained execution recipe",
            )
        case _:
            pass
    metadata = values["metadata_rvq"]
    metadata = _exact_fields(
        metadata,
        (
            "dtype",
            "descriptor_width",
            "codebook_sizes",
            "active_stage_count",
            "exact_residual_radix",
            "token_id_base",
            "codebook_initial_span",
        ),
        "metadata RVQ",
    )
    sparsity = values["metadata_sparsity_rvq"]
    sparsity = _exact_fields(
        sparsity,
        ("intrinsic_field", "realized_graph"),
        "metadata sparsity RVQ",
    )
    intrinsic = sparsity["intrinsic_field"]
    realized = sparsity["realized_graph"]
    graph_field_names = (
        "field_width",
        "block_width",
        "stage_count",
        "codebook_size",
    )
    intrinsic = _exact_fields(intrinsic, graph_field_names, "intrinsic-field RVQ")
    realized = _exact_fields(realized, graph_field_names, "realized-graph RVQ")
    estimator = values["epsilon_ztc_estimator"]
    estimator = _exact_fields(
        estimator,
        (
            "num_heads",
            "normalization_eps",
            "context_length",
            "attention_backend",
            "attention_native_kernel_target",
            "rope_native_kernel_target",
            "rope_dims",
            "rope_kind",
            "rope_theta",
            "rotary_dims",
            "minimum_precision",
            "query_block_size",
            "key_block_size",
            "projection",
        ),
        "epsilon-ZTC estimator",
    )
    match metadata["codebook_sizes"]:
        case list() as codebook_sizes:
            retained_codebook_sizes = tuple(
                literal_integer(value, "metadata RVQ codebook size")
                for value in codebook_sizes
            )
        case malformed:
            raise TypeError(
                f"metadata RVQ codebook sizes are not a list: {malformed!r}"
            )
    dtype_name = _literal_string(metadata["dtype"], "metadata RVQ dtype")
    match dtype_name in DTYPES:
        case True:
            metadata_dtype = DTYPES[dtype_name]
        case False:
            raise ValueError(f"unsupported metadata RVQ dtype {dtype_name!r}")
    return TaskBasisSITConfig(
        hidden_dim=literal_integer(values["hidden_dim"], "model hidden dimension"),
        latent_dim=literal_integer(values["latent_dim"], "model latent dimension"),
        basis_row_embedding=_projection(values["basis_row_embedding"]),
        basis_row_unembedding=_projection(values["basis_row_unembedding"]),
        metadata_rvq=IntegerMetadataRVQConfig(
            descriptor_width=literal_integer(metadata["descriptor_width"], "metadata RVQ descriptor width"),
            codebook_sizes=retained_codebook_sizes,
            exact_residual_radix=literal_integer(metadata["exact_residual_radix"], "metadata RVQ residual radix"),
            token_id_base=literal_integer(metadata["token_id_base"], "metadata RVQ token base"),
            codebook_initial_span=literal_real(metadata["codebook_initial_span"], "metadata RVQ initial span"),
        ),
        metadata_rvq_dtype=metadata_dtype,
        metadata_rvq_stage_count=literal_integer(metadata["active_stage_count"], "metadata RVQ active stage count"),
        intrinsic_sparsity_rvq=GraphFieldRVQConfig(
            field_width=literal_integer(intrinsic["field_width"], "intrinsic-field width"),
            block_width=literal_integer(intrinsic["block_width"], "intrinsic-field block width"),
            stage_count=literal_integer(intrinsic["stage_count"], "intrinsic-field stage count"),
            codebook_size=literal_integer(intrinsic["codebook_size"], "intrinsic-field codebook size"),
        ),
        realized_sparsity_rvq=GraphFieldRVQConfig(
            field_width=literal_integer(realized["field_width"], "realized-graph width"),
            block_width=literal_integer(realized["block_width"], "realized-graph block width"),
            stage_count=literal_integer(realized["stage_count"], "realized-graph stage count"),
            codebook_size=literal_integer(realized["codebook_size"], "realized-graph codebook size"),
        ),
        epsilon_ztc_estimator=EpsilonZTCEstimatorConfig(
            normalization_eps=literal_real(estimator["normalization_eps"], "epsilon-ZTC normalization epsilon"),
            projection=_projection(estimator["projection"]),
            minimum_precision=literal_real(estimator["minimum_precision"], "epsilon-ZTC minimum precision"),
            query_block_size=literal_integer(estimator["query_block_size"], "epsilon-ZTC query block size"),
            key_block_size=literal_integer(estimator["key_block_size"], "epsilon-ZTC key block size"),
            attention=_attention(estimator),
        ),
        encoder_backbone=_transformer(values["encoder_backbone"]),
        decoder_backbone=_transformer(values["decoder_backbone"]),
    )


__all__ = ["DTYPES", "task_basis_sit_config_from_mapping"]
