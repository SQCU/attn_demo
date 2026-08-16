"""Lower one coherent SIT execution recipe onto an unchanged model graph."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from copy import deepcopy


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


def _projection(
    backend: str,
    *,
    seed: int,
    bias: bool,
    row_plan_growth_factor: float,
) -> dict[str, object]:
    return {
        "backend": backend,
        "bias": bias,
        "seed": seed,
        "rht_seed": seed + 1,
        "row_plan_growth_factor": row_plan_growth_factor,
    }


def _apply_head_projection(
    head: MutableMapping[str, object],
    *,
    backend: str,
    seed: int,
    attention_native_kernel_target: str | None,
    rope_native_kernel_target: str | None,
    attention_backend: str,
    row_plan_growth_factor: float,
) -> None:
    head["attention_backend"] = attention_backend
    head["native_kernel_target"] = attention_native_kernel_target
    head["rope_native_kernel_target"] = rope_native_kernel_target
    head["projection"] = _projection(
        backend,
        seed=seed,
        bias=bool(head["projection_bias"]),
        row_plan_growth_factor=row_plan_growth_factor,
    )


def apply_execution_recipe(
    model_configuration: Mapping[str, object],
    recipe: Mapping[str, object],
) -> dict[str, object]:
    """Return one graph whose physical arithmetic comes from one recipe.

    Model and head configurations retain geometry and initialization seeds.  They
    do not choose physical precision or accelerator kernels.  The coefficient
    embedding has its own recipe role because its explicitly requested 2:4
    structure is model semantics rather than a license for every module to pick
    an unrelated precision.
    """

    schema = str(recipe.get("schema"))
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
    required = (
        "name",
        "projection_backend",
        "coefficient_projection_backend",
        "training_precision",
        "portable_expert_kernel",
        "portable_expert_precision",
        "model_execution_mode",
        "attention_backend",
        "attention_native_kernel_target",
        "rope_native_kernel_target",
        "ffn_native_kernel_target",
        "row_plan_growth_factor",
        "auxiliary_projection_seed_base",
    )
    missing = tuple(name for name in required if name not in recipe)
    if missing:
        raise ValueError(f"SIT execution recipe is missing {missing!r}")

    model = deepcopy(dict(model_configuration))
    # projection_backend is a recipe-level selection, not a renamed library
    # leaf: it lowers onto the de_fault_transformer
    # IndependentProjectionConfig field named ``backend`` (and the
    # TiedProjectionConfig ``backend`` / FactorizedProjectionConfig
    # ``strip_backend``/``basis_backend`` leaves for the coefficient
    # projections below).
    projection_backend = str(recipe["projection_backend"])
    coefficient_backend = str(recipe["coefficient_projection_backend"])
    attention_backend = str(recipe["attention_backend"])
    attention_target_value = recipe["attention_native_kernel_target"]
    attention_native_target = (
        None if attention_target_value is None else str(attention_target_value)
    )
    rope_target_value = recipe["rope_native_kernel_target"]
    rope_native_target = (
        None if rope_target_value is None else str(rope_target_value)
    )
    ffn_target_value = recipe["ffn_native_kernel_target"]
    ffn_native_target = (
        None if ffn_target_value is None else str(ffn_target_value)
    )
    row_growth = float(recipe["row_plan_growth_factor"])
    seed_base = int(recipe["auxiliary_projection_seed_base"])

    for name in ("projection_factorization", "independent_projection", "tied_projection"):
        value = model.get(name)
        if not isinstance(value, MutableMapping):
            continue
        if name == "projection_factorization":
            value["strip_backend"] = coefficient_backend
            value["basis_backend"] = coefficient_backend
        else:
            value["backend"] = coefficient_backend

    for index, name in enumerate(("encoder_backbone", "decoder_backbone")):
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
        ffn = backbone["ffn"]
        if not isinstance(ffn, MutableMapping):
            raise TypeError(f"{name}.ffn must be a mapping")
        ffn["training_precision"] = str(recipe["training_precision"])
        # The recipe key is the library FFNConfig leaf ``model_execution_mode``;
        # the model block's ``execution_mode`` spelling is the existing model
        # configuration vocabulary consumed by codec configuration mapping.
        ffn["model_execution_mode"] = str(recipe["model_execution_mode"])
        ffn["portable_expert_kernel"] = recipe["portable_expert_kernel"]
        ffn["portable_expert_precision"] = recipe["portable_expert_precision"]
        if "quack_dynamic_scheduler" in recipe:
            ffn["quack_dynamic_scheduler"] = bool(recipe["quack_dynamic_scheduler"])
        projection.setdefault("seed", seed_base + index * 100)
        projection.setdefault("rht_seed", seed_base + index * 100 + 1)

    field = model.get("epsilon_ztc_field")
    if isinstance(field, MutableMapping):
        _apply_head_projection(
            field,
            backend=projection_backend,
            seed=seed_base + 1000,
            attention_native_kernel_target=attention_native_target,
            rope_native_kernel_target=rope_native_target,
            attention_backend=attention_backend,
            row_plan_growth_factor=row_growth,
        )

    successor = model.get("epsilon_successor")
    if isinstance(successor, MutableMapping):
        for offset, name in enumerate(("teacher", "student", "decoder")):
            head = successor.get(name)
            if isinstance(head, MutableMapping):
                _apply_head_projection(
                    head,
                    backend=projection_backend,
                    seed=seed_base + 2000 + offset * 100,
                    attention_native_kernel_target=attention_native_target,
                    rope_native_kernel_target=rope_native_target,
                    attention_backend=attention_backend,
                    row_plan_growth_factor=row_growth,
                )

    model["execution_recipe"] = dict(recipe)
    return model


__all__ = ["RECIPE_SCHEMA", "apply_execution_recipe"]
