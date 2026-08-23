"""Map model configuration to the fixed-depth channel-lane reference graph."""

from collections.abc import Mapping

from de_fault_transformer.factorized_projection import (
    FactorizedProjectionConfig,
    IndependentProjectionConfig,
)
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQConfig,
)

from .config import ReferenceSITConfig, ReferenceSITTransformerConfig
from .epsilon_successor import (
    ReferenceCausalHeadConfig,
    ReferenceEpsilonSuccessorConfig,
)


def _scale_token_counts(config: Mapping[str, object]) -> tuple[int, ...]:
    configured = config["tokens_per_scale"]
    return (
        (int(configured),) * int(config["scale_count"])
        if isinstance(configured, int)
        else tuple(int(value) for value in configured)
    )


def _transformer_config(
    config: Mapping[str, object],
) -> ReferenceSITTransformerConfig:
    return ReferenceSITTransformerConfig(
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
        approximation_ffn=None,
        detail_ffn=None,
        router_bias_update_rate=0.0,
        quack_dynamic_scheduler=True,
    )


def _causal_head_config(
    config: Mapping[str, object],
) -> ReferenceCausalHeadConfig:
    return ReferenceCausalHeadConfig(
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


def reference_sit_config_from_mapping(
    config: Mapping[str, object],
    _checkpoint_patch_dimensions: tuple[int, ...],
) -> ReferenceSITConfig:
    """Recover the reference topology with B/3B channel-lane projections."""

    factorization_values = config["projection_factorization"]
    projection_factorization = (
        None
        if factorization_values is None
        else FactorizedProjectionConfig(
            rank=int(factorization_values["rank"]),
            group_indices=tuple(
                int(value) for value in factorization_values["group_indices"]
            ),
            strip_backend=str(factorization_values["strip_backend"]),
            basis_backend=str(factorization_values["basis_backend"]),
            bias=False,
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
            bias=False,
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
    metadata_values = config["metadata_rvq"]
    metadata_rvq = IntegerMetadataRVQConfig(
        descriptor_width=int(metadata_values["descriptor_width"]),
        codebook_sizes=tuple(
            int(value) for value in metadata_values["codebook_sizes"]
        ),
        exact_residual_radix=int(metadata_values["exact_residual_radix"]),
        token_id_base=int(metadata_values["token_id_base"]),
        codebook_initial_span=float(metadata_values["codebook_initial_span"]),
    )
    epsilon_values = config["epsilon_successor"]
    epsilon_successor = (
        None
        if epsilon_values is None
        else ReferenceEpsilonSuccessorConfig(
            teacher=_causal_head_config(epsilon_values["teacher"]),
            student=(
                None
                if epsilon_values["student"] is None
                else _causal_head_config(epsilon_values["student"])
            ),
            decoder=_causal_head_config(epsilon_values["decoder"]),
            probe_only=bool(epsilon_values["probe_only"]),
        )
    )
    cells_per_patch = tuple(int(value) for value in config["cells_per_patch"])
    return ReferenceSITConfig(
        scale_count=int(config["scale_count"]),
        tokens_per_scale=_scale_token_counts(config),
        cells_per_patch=cells_per_patch,
        patch_dimensions=(
            cells_per_patch[0],
            3 * max(cells_per_patch[1:]),
        ),
        hidden_dim=int(config["hidden_dim"]),
        latent_dim=int(config["latent_dim"]),
        projection_bias=bool(config["projection_bias"]),
        stop_gradient_across_scale_boundaries=bool(
            config["stop_gradient_across_scale_boundaries"]
        ),
        projection_factorization=projection_factorization,
        independent_projection=independent_projection,
        metadata_rvq=metadata_rvq,
        metadata_rvq_stage_count=int(metadata_values["active_stage_count"]),
        metadata_rvq_fit_loss_weight=float(metadata_values["fit_loss_weight"]),
        encoder_backbone=_transformer_config(config["encoder_backbone"]),
        decoder_backbone=_transformer_config(config["decoder_backbone"]),
        epsilon_successor=epsilon_successor,
    )


__all__ = ["reference_sit_config_from_mapping"]
