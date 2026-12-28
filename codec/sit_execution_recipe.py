"""Lower one coherent SIT execution recipe onto an unchanged model graph."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from copy import deepcopy
from typing import NamedTuple

from src.literal_numeric import literal_fields


RECIPE_SCHEMA = "sit.execution-recipe/v3"

# v2 hard migration: recipe keys that lower onto de_fault_transformer
# parameters use the library's exact leaf names. v3 splits the formerly
# ambiguous native_kernel_target between attention and FFN lowering.
_RETIRED_SCHEMA_V1 = "sit.execution-recipe/v1"
_RETIRED_SCHEMA_V2 = "sit.execution-recipe/v2"


class _ExecutionRecipe(NamedTuple):
    schema: str
    name: str
    projection_backend: str
    training_precision: str
    portable_expert_kernel: str | None
    portable_expert_precision: str | None
    model_execution_mode: str
    attention_backend: str
    attention_native_kernel_target: str | None
    rope_native_kernel_target: str | None
    ffn_native_kernel_target: str | None
    row_plan_growth_factor: float


def execution_recipe_from_mapping(values: object) -> _ExecutionRecipe:
    match values:
        case {"schema": schema} if schema == _RETIRED_SCHEMA_V1:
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
        case {"schema": schema} if schema == _RETIRED_SCHEMA_V2:
            raise ValueError(
                f"SIT execution recipe schema {_RETIRED_SCHEMA_V2!r} is retired;"
                f" migrate the recipe to {RECIPE_SCHEMA!r} by splitting"
                " native_kernel_target into attention_native_kernel_target"
                " (consumed only by attention/head lowering) and"
                " ffn_native_kernel_target (consumed only by backbone ffn"
                " lowering); every other key keeps its name."
            )
        case {"schema": schema} if schema == RECIPE_SCHEMA:
            fields = literal_fields(
                values,
                "SIT execution recipe",
                strings=(
                    "schema",
                    "name",
                    "projection_backend",
                    "training_precision",
                    "model_execution_mode",
                    "attention_backend",
                ),
                optional_strings=(
                    "portable_expert_kernel",
                    "portable_expert_precision",
                    "attention_native_kernel_target",
                    "rope_native_kernel_target",
                    "ffn_native_kernel_target",
                ),
                reals=("row_plan_growth_factor",),
            )
            return _ExecutionRecipe(**fields)
        case {"schema": schema}:
            raise ValueError(
                f"SIT execution recipe must use {RECIPE_SCHEMA!r}, not "
                f"{schema!r}"
            )
        case malformed:
            raise TypeError(f"SIT execution recipe is malformed: {malformed!r}")


def _mutable_child(
    values: MutableMapping[str, object], name: str, scope: str
) -> MutableMapping[str, object]:
    match values[name]:
        case MutableMapping() as child:
            return child
        case _:
            raise TypeError(f"{scope} must be a mapping")


def apply_execution_recipe(
    model_configuration: Mapping[str, object],
    recipe: Mapping[str, object],
) -> dict[str, object]:
    """Return one graph whose physical arithmetic comes from one recipe."""

    retained = execution_recipe_from_mapping(recipe)
    memo: dict[int, object] = {}
    model = {
        key: deepcopy(value, memo)
        for key, value in model_configuration.items()
    }
    row_growth = retained.row_plan_growth_factor

    for name in ("basis_row_embedding", "basis_row_unembedding"):
        _mutable_child(model, name, name)["row_plan_growth_factor"] = row_growth

    backbone_fields = {
        "attention_backend": retained.attention_backend,
        "attention_native_kernel_target": (
            retained.attention_native_kernel_target
        ),
        "rope_native_kernel_target": retained.rope_native_kernel_target,
        "ffn_native_kernel_target": retained.ffn_native_kernel_target,
    }
    ffn_fields = {
        "training_precision": retained.training_precision,
        "model_execution_mode": retained.model_execution_mode,
        "portable_expert_kernel": retained.portable_expert_kernel,
        "portable_expert_precision": retained.portable_expert_precision,
    }
    for name in ("encoder_backbone", "decoder_backbone"):
        backbone = _mutable_child(model, name, name)
        backbone.update(backbone_fields)
        _mutable_child(backbone, "projection", f"{name}.projection").update(
            backend=retained.projection_backend,
            row_plan_growth_factor=row_growth,
        )
        _mutable_child(backbone, "ffn", f"{name}.ffn").update(ffn_fields)

    model["execution_recipe"] = retained._asdict()
    return model


__all__ = [
    "RECIPE_SCHEMA",
    "apply_execution_recipe",
    "execution_recipe_from_mapping",
]
