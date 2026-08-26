"""Literal configuration imports and recursive mapping composition."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import NamedTuple, TypeAlias


ROOT = Path(__file__).resolve().parents[1]


class MergeConfiguration(NamedTuple):
    path: Path


class ApplyExecutionRecipe(NamedTuple):
    path: Path


ConfigurationImport: TypeAlias = MergeConfiguration | ApplyExecutionRecipe


def merge_configuration(
    base: Mapping[str, object],
    override: Mapping[str, object],
) -> dict[str, object]:
    merged = dict(base)
    for name, value in override.items():
        match (merged.get(name), value):
            case (Mapping() as previous, Mapping() as replacement):
                merged[name] = merge_configuration(previous, replacement)
            case _:
                merged[name] = value
    return merged


def _configuration_path(reference: str) -> Path:
    path = Path(reference)
    match path.is_absolute():
        case True:
            return path
        case False:
            return ROOT / path


def _configuration_import(values: Mapping[str, object]) -> ConfigurationImport:
    match values:
        case {"merge": str() as reference}:
            return MergeConfiguration(_configuration_path(reference))
        case {"apply_execution_recipe": str() as reference}:
            return ApplyExecutionRecipe(_configuration_path(reference))
        case _:
            raise TypeError(f"unknown configuration import {values!r}")


def _apply_import(
    configuration: Mapping[str, object],
    imported: ConfigurationImport,
) -> dict[str, object]:
    match imported:
        case MergeConfiguration(path):
            return merge_configuration(configuration, load_configuration(path))
        case ApplyExecutionRecipe(path):
            from codec.sit_execution_recipe import apply_execution_recipe

            return {
                **configuration,
                "model": apply_execution_recipe(
                    configuration["model"],
                    json.loads(path.read_text()),
                ),
            }


def load_configuration(path: Path) -> dict[str, object]:
    """Fold imported fragments left-to-right, then apply the local mapping."""

    match json.loads(path.read_text()):
        case {"imports": list() as imports, **local}:
            configuration: dict[str, object] = {}
            for values in imports:
                match values:
                    case Mapping() as import_values:
                        configuration = _apply_import(
                            configuration,
                            _configuration_import(import_values),
                        )
                    case _:
                        raise TypeError(
                            f"configuration import is not a mapping: {values!r}"
                        )
            return merge_configuration(configuration, local)
        case Mapping() as configuration:
            return dict(configuration)
        case values:
            raise TypeError(f"configuration root is not a mapping: {values!r}")


def select_configuration_fold(
    configuration: Mapping[str, object],
    fold_index: int | None,
) -> dict[str, object]:
    selected = dict(configuration)
    folds = selected.pop("folds", None)
    match (folds, fold_index):
        case (None, _):
            return selected
        case (list() as variants, int() as index):
            match variants[index]:
                case Mapping() as variant:
                    return merge_configuration(selected, variant)
                case values:
                    raise TypeError(
                        f"configuration fold is not a mapping: {values!r}"
                    )
        case (list(), None):
            raise ValueError("a configuration with folds requires --fold-index")
        case (values, _):
            raise TypeError(f"configuration folds are not a list: {values!r}")


__all__ = [
    "ApplyExecutionRecipe",
    "ConfigurationImport",
    "MergeConfiguration",
    "load_configuration",
    "merge_configuration",
    "select_configuration_fold",
]
