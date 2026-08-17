"""Pure configuration composition for continuous SIT programs."""

from collections.abc import Mapping
import json
import math
from pathlib import Path


def merge_configuration(
    base: Mapping[str, object],
    override: Mapping[str, object],
) -> dict[str, object]:
    merged = dict(base)
    for name, value in override.items():
        previous = merged[name] if name in merged else None
        merged[name] = (
            merge_configuration(previous, value)
            if isinstance(previous, Mapping) and isinstance(value, Mapping)
            else value
        )
    return merged


def streaming_preembed_row_capacity(
    training: Mapping[str, object],
    document_count: int,
) -> int:
    """Compose one aggregate arena from expected rows and document count."""

    return math.ceil(
        int(document_count)
        * int(training["streaming_preembed_expected_rows_per_document"])
        * float(training["streaming_preembed_capacity_factor"])
    )


def load_configuration(path: Path) -> dict[str, object]:
    """Resolve experiment and model inheritance without importing a backend."""

    configuration = json.loads(path.read_text())
    experiment_path = configuration.pop("experiment_configuration", None)
    if experiment_path is not None:
        reference = Path(experiment_path)
        if not reference.is_absolute():
            reference = path.resolve().parents[1] / reference
        configuration = merge_configuration(
            load_configuration(reference),
            configuration,
        )
    model_path = configuration.pop("model_configuration", None)
    if model_path is not None:
        reference = Path(model_path)
        if not reference.is_absolute():
            reference = path.resolve().parents[1] / reference
        base = load_configuration(reference)
        configuration["model"] = merge_configuration(
            base["model"],
            configuration.get("model", {}),
        )
    recipe_path = configuration.pop("execution_recipe_configuration", None)
    if recipe_path is not None:
        reference = Path(recipe_path)
        if not reference.is_absolute():
            reference = path.resolve().parents[1] / reference
        recipe = json.loads(reference.read_text())
        from codec.sit_execution_recipe import apply_execution_recipe

        configuration["model"] = apply_execution_recipe(
            configuration["model"], recipe
        )
    return configuration


def select_configuration_fold(
    configuration: Mapping[str, object],
    fold_index: int | None,
) -> dict[str, object]:
    """Select one explicitly configured data split without changing its task."""

    selected = dict(configuration)
    folds = selected.pop("folds", None)
    if folds is None:
        return selected
    if fold_index is None:
        raise ValueError("a configuration with folds requires --fold-index")
    return merge_configuration(selected, folds[fold_index])


__all__ = [
    "load_configuration",
    "merge_configuration",
    "select_configuration_fold",
    "streaming_preembed_row_capacity",
]
