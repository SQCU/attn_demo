"""Literal configuration imports and recursive mapping composition."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple, TypeAlias

from src.literal_json import literal_json_loads


ROOT = Path(__file__).resolve().parents[1]


class MergeConfiguration(NamedTuple):
    path: Path


class ApplyExecutionRecipe(NamedTuple):
    path: Path


class LoadedConfiguration(NamedTuple):
    """One resolved repository path and its fully folded literal mapping."""

    path: Path
    values: Mapping[str, object]


ConfigurationImport: TypeAlias = MergeConfiguration | ApplyExecutionRecipe


def merge_configuration(
    base: Mapping[str, object],
    override: Mapping[str, object],
) -> dict[str, object]:
    merged = dict(base)
    for name, value in override.items():
        previous = merged[name] if name in merged else None
        match (previous, value):
            case (Mapping() as previous, Mapping() as replacement):
                merged[name] = merge_configuration(previous, replacement)
            case _:
                merged[name] = value
    return merged


def _configuration_path(reference: str) -> Path:
    path = Path(reference)
    match path.is_absolute():
        case True:
            raise ValueError(
                f"configuration imports are repository-relative: {reference!r}"
            )
        case False:
            resolved = (ROOT / path).resolve()
            try:
                resolved.relative_to(ROOT)
            except ValueError as error:
                raise ValueError(
                    f"configuration import escapes the repository: {reference!r}"
                ) from error
            return resolved


def _load_literal_mapping(path: Path, scope: str) -> Mapping[str, object]:
    match literal_json_loads(path.read_text()):
        case Mapping() as values:
            return values
        case malformed:
            raise TypeError(f"{scope} root is not a mapping: {malformed!r}")


def _configuration_import(values: Mapping[str, object]) -> ConfigurationImport:
    match values:
        case {"merge": str() as reference, **remaining} if not remaining:
            return MergeConfiguration(_configuration_path(reference))
        case {
            "apply_execution_recipe": str() as reference,
            **remaining,
        } if not remaining:
            return ApplyExecutionRecipe(_configuration_path(reference))
        case _:
            raise TypeError(f"unknown configuration import {values!r}")


def _apply_import(
    configuration: Mapping[str, object],
    imported: ConfigurationImport,
    import_stack: tuple[Path, ...],
) -> dict[str, object]:
    match imported:
        case MergeConfiguration(path):
            return merge_configuration(
                configuration,
                _load_configuration(path, import_stack),
            )
        case ApplyExecutionRecipe(path):
            from codec.sit_execution_recipe import apply_execution_recipe

            match configuration:
                case {"model": Mapping() as model}:
                    pass
                case malformed:
                    raise TypeError(
                        "execution recipe precedes the model configuration: "
                        f"{malformed!r}"
                    )
            return {
                **configuration,
                "model": apply_execution_recipe(
                    model,
                    _load_literal_mapping(path, "execution recipe"),
                ),
            }


def _load_configuration(
    path: Path,
    import_stack: tuple[Path, ...],
) -> dict[str, object]:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError(
            f"configuration is outside the repository: {path}"
        ) from error
    match resolved in import_stack:
        case True:
            cycle = " -> ".join(
                str(member.relative_to(ROOT))
                for member in import_stack + (resolved,)
            )
            raise ValueError(f"configuration import cycle: {cycle}")
        case False:
            stack = import_stack + (resolved,)

    match _load_literal_mapping(resolved, "configuration"):
        case {"imports": list() as imports, **local}:
            configuration: dict[str, object] = {}
            for values in imports:
                match values:
                    case Mapping() as import_values:
                        configuration = _apply_import(
                            configuration,
                            _configuration_import(import_values),
                            stack,
                        )
                    case _:
                        raise TypeError(
                            f"configuration import is not a mapping: {values!r}"
                        )
            return merge_configuration(configuration, local)
        case configuration:
            return dict(configuration)


def load_configuration(path: Path) -> LoadedConfiguration:
    """Bind a repository path to one left-to-right import fold."""

    resolved = path.expanduser().resolve()
    return LoadedConfiguration(resolved, _load_configuration(resolved, ()))


__all__ = [
    "LoadedConfiguration",
    "load_configuration",
    "merge_configuration",
]
