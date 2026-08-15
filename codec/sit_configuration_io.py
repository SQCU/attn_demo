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


def _validate_native_kernel_targets(
    block: Mapping[str, object],
    origin: Path,
    key_path: str,
) -> None:
    """Reject resolved model blocks pairing a non-native attention backend
    with a concrete attention native kernel target.

    ``native_kernel_target`` is the head spelling and
    ``attention_native_kernel_target`` is the backbone spelling; both select
    an attention kernel and must be null unless the block runs
    ``native-fwd-v3``. ``ffn_native_kernel_target`` selects ffn kernels and
    is independent of the attention backend.
    """

    backend = block.get("attention_backend")
    for name in ("native_kernel_target", "attention_native_kernel_target"):
        target = block.get(name)
        if target is not None and backend != "native-fwd-v3":
            raise ValueError(
                f"{origin} resolves {key_path} to {name}"
                f" {target!r} alongside attention_backend {backend!r}, but"
                f" {name} must be null unless attention_backend"
                " is 'native-fwd-v3'."
            )
    for name, value in block.items():
        if name == "execution_recipe":
            continue
        if isinstance(value, Mapping):
            _validate_native_kernel_targets(
                value, origin, f"{key_path}.{name}"
            )


def load_configuration(
    path: Path,
    *,
    _outermost: bool = True,
) -> dict[str, object]:
    """Resolve experiment and model inheritance without importing a backend."""

    configuration = json.loads(path.read_text())
    experiment_path = configuration.pop("experiment_configuration", None)
    if experiment_path is not None:
        reference = Path(experiment_path)
        if not reference.is_absolute():
            reference = path.resolve().parents[1] / reference
        configuration = merge_configuration(
            load_configuration(reference, _outermost=False),
            configuration,
        )
    model_path = configuration.pop("model_configuration", None)
    if model_path is not None:
        reference = Path(model_path)
        if not reference.is_absolute():
            reference = path.resolve().parents[1] / reference
        base = load_configuration(reference, _outermost=False)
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
    if _outermost:
        model = configuration.get("model")
        if isinstance(model, Mapping):
            _validate_native_kernel_targets(model, path, "model")
    return configuration


__all__ = [
    "load_configuration",
    "merge_configuration",
    "streaming_preembed_row_capacity",
]
