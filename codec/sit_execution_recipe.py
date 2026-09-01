"""Lower one coherent SIT execution recipe onto an unchanged model graph."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from copy import deepcopy

from codec.literal_numeric import literal_real


RECIPE_SCHEMA = "sit.execution-recipe/v3"

# v2 hard migration: recipe keys that lower onto de_fault_transformer
# parameters use the library's exact leaf names (config.py FFNConfig and
# factorized_projection.py are the authority):
#   expert_kernel             -> portable_expert_kernel   (FFNConfig leaf)
#   expert_precision          -> portable_expert_precision (FFNConfig leaf)
#   expert_training_precision -> training_precision        (FFNConfig leaf)
# model_execution_mode is already the library FFNConfig leaf name and is
# unchanged. attention_backend, quack_dynamic_scheduler, and
# row_plan_growth_factor were already library names.
#
# v3 hard migration: the single ambiguous ``native_kernel_target`` splits
# into two explicit keys so the recipe declares each lowering target and no
# code resolves the pair quietly:
#   attention_native_kernel_target -> attention/head lowering only
#   ffn_native_kernel_target       -> backbone ffn lowering only
# Each key lowers verbatim onto its targets; there is no conditional
# nulling against attention_backend inside this module.
_RETIRED_SCHEMA_V1 = "sit.execution-recipe/v1"
_RETIRED_SCHEMA_V2 = "sit.execution-recipe/v2"


def apply_execution_recipe(
    model_configuration: Mapping[str, object],
    recipe: Mapping[str, object],
) -> dict[str, object]:
    """Return one graph whose physical arithmetic comes from one recipe.

    Model and head configurations retain geometry, coefficient-projection
    semantics, and initialization seeds. The recipe owns only physical
    precision and accelerator kernels.
    """

    schema = recipe["schema"] if "schema" in recipe else None
    if schema == _RETIRED_SCHEMA_V1:
        raise ValueError(
            f"SIT execution recipe schema {_RETIRED_SCHEMA_V1!r} is retired;"
            f" migrate the recipe to {RECIPE_SCHEMA!r} by renaming"
            " expert_kernel -> portable_expert_kernel,"
            " expert_precision -> portable_expert_precision, and"
            " expert_training_precision -> training_precision"
            " (the de_fault_transformer FFNConfig leaf names), and by"
            " splitting native_kernel_target into"
            " attention_native_kernel_target and ffn_native_kernel_target."
        )
    if schema == _RETIRED_SCHEMA_V2:
        raise ValueError(
            f"SIT execution recipe schema {_RETIRED_SCHEMA_V2!r} is retired;"
            f" migrate the recipe to {RECIPE_SCHEMA!r} by splitting"
            " native_kernel_target into attention_native_kernel_target"
            " (consumed only by attention/head lowering) and"
            " ffn_native_kernel_target (consumed only by backbone ffn"
            " lowering); every other key keeps its name."
        )
    if schema != RECIPE_SCHEMA:
        raise ValueError(f"SIT execution recipe must use {RECIPE_SCHEMA!r}")
    match recipe:
        case {
            "schema": str(),
            "name": str(),
            "projection_backend": str() as projection_backend,
            "training_precision": str() as training_precision,
            "portable_expert_kernel": (str() | None) as portable_kernel,
            "portable_expert_precision": (str() | None) as portable_precision,
            "model_execution_mode": str() as execution_mode,
            "attention_backend": str() as attention_backend,
            "attention_native_kernel_target": (
                str() | None
            ) as attention_native_target,
            "rope_native_kernel_target": (str() | None) as rope_native_target,
            "ffn_native_kernel_target": (str() | None) as ffn_native_target,
            "row_plan_growth_factor": row_growth_value,
            **remaining,
        } if not remaining:
            pass
        case malformed:
            raise TypeError(f"unsupported SIT execution recipe {malformed!r}")

    model = deepcopy(dict(model_configuration))
    # projection_backend is a recipe-level selection, not a renamed library
    # leaf: it lowers onto the de_fault_transformer
    # IndependentProjectionConfig field named ``backend``.
    row_growth = literal_real(
        row_growth_value,
        "execution recipe row-plan growth factor",
    )

    for name in ("basis_row_embedding", "basis_row_unembedding"):
        value = model[name]
        if not isinstance(value, MutableMapping):
            raise TypeError(f"{name} must be a mapping")
        value["row_plan_growth_factor"] = row_growth

    for name in ("encoder_backbone", "decoder_backbone"):
        backbone = model[name]
        if not isinstance(backbone, MutableMapping):
            raise TypeError(f"{name} must be a mapping")
        backbone["attention_backend"] = attention_backend
        backbone["attention_native_kernel_target"] = attention_native_target
        backbone["rope_native_kernel_target"] = rope_native_target
        backbone["ffn_native_kernel_target"] = ffn_native_target
        projection = backbone["projection"]
        if not isinstance(projection, MutableMapping):
            raise TypeError(f"{name}.projection must be a mapping")
        projection["backend"] = projection_backend
        projection["row_plan_growth_factor"] = row_growth
        ffn = backbone["ffn"]
        if not isinstance(ffn, MutableMapping):
            raise TypeError(f"{name}.ffn must be a mapping")
        ffn["training_precision"] = training_precision
        # The recipe key is the library FFNConfig leaf ``model_execution_mode``;
        # the model block's ``execution_mode`` spelling is the existing model
        # configuration vocabulary consumed by codec configuration mapping.
        ffn["model_execution_mode"] = execution_mode
        ffn["portable_expert_kernel"] = portable_kernel
        ffn["portable_expert_precision"] = portable_precision

    model["execution_recipe"] = dict(recipe)
    return model


__all__ = ["RECIPE_SCHEMA", "apply_execution_recipe"]
