"""Shared construction and coefficient reconstruction task for continuous SIT."""

from collections.abc import Mapping
import json
from pathlib import Path

import torch

from codec.sit_continuous import Codec
from codec.sit_continuous_configuration import (
    continuous_sit_config_from_mapping,
)
from src.data import (
    CoefficientBatch,
    reconstruct_spectral_patches,
)


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
CHECKPOINT_FORMAT = "sit_continuous_training_v1"


def bind_model_accelerator_backends(
    model_configuration: Mapping[str, object],
    device: torch.device | str,
) -> None:
    """Bind explicitly configured device operators before model preflight."""

    factorization = model_configuration.get("projection_factorization")
    independent = model_configuration.get("independent_projection")
    if isinstance(factorization, Mapping):
        backends = (
            str(factorization["strip_backend"]),
            str(factorization["basis_backend"]),
        )
    elif isinstance(independent, Mapping):
        backends = (str(independent["backend"]),)
    else:
        return
    target = torch.device(device)
    if target.type != "cuda" or not any(
        backend.startswith("selfopt_nvfp4_") for backend in backends
    ):
        return
    from de_fault_transformer.selfopt_nvfp4.selfopt_cuda_ops import (
        bind_selfopt_cuda_extension,
    )

    device_index = (
        torch.cuda.current_device()
        if target.index is None
        else int(target.index)
    )
    bind_selfopt_cuda_extension(device_index)


def _merge_configuration(
    base: Mapping[str, object],
    override: Mapping[str, object],
) -> dict[str, object]:
    merged = dict(base)
    for name, value in override.items():
        previous = merged.get(name)
        if (
            name == "data"
            and isinstance(value, Mapping)
            and "source" in value
        ):
            merged[name] = value
            continue
        merged[name] = (
            _merge_configuration(previous, value)
            if isinstance(previous, Mapping) and isinstance(value, Mapping)
            else value
        )
    return merged


def load_configuration(path: Path) -> dict[str, object]:
    """Resolve the paper model configuration into one experiment mapping."""

    configuration = json.loads(path.read_text())
    experiment_path = configuration.pop("experiment_configuration", None)
    if experiment_path is not None:
        reference = Path(experiment_path)
        if not reference.is_absolute():
            reference = path.resolve().parents[1] / reference
        configuration = _merge_configuration(
            load_configuration(reference),
            configuration,
        )
    model_path = configuration.pop("model_configuration", None)
    if model_path is not None:
        reference = Path(model_path)
        if not reference.is_absolute():
            reference = path.resolve().parents[1] / reference
        base = load_configuration(reference)
        configuration["model"] = _merge_configuration(
            base["model"],
            configuration.get("model", {}),
        )
    return configuration


def build_codec(
    model_configuration: Mapping[str, object],
    patch_dimensions: tuple[int, ...],
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> Codec:
    bind_model_accelerator_backends(model_configuration, device)
    return Codec(
        continuous_sit_config_from_mapping(
            model_configuration,
            patch_dimensions,
        ),
        device=device,
        dtype=dtype,
    )


def prefix_reconstructions(
    scale_values: tuple[torch.Tensor, ...],
    framing,
    full_reconstruction: CoefficientBatch | None = None,
) -> tuple[CoefficientBatch, ...]:
    """Decode each complete scale prefix for deployment evaluation."""

    incomplete = tuple(
        reconstruct_spectral_patches(
            tuple(
                values if scale <= prefix else torch.zeros_like(values)
                for scale, values in enumerate(scale_values)
            ),
            framing,
        )
        for prefix in range(len(scale_values) - 1)
    )
    complete = (
        reconstruct_spectral_patches(scale_values, framing)
        if full_reconstruction is None
        else full_reconstruction
    )
    return (*incomplete, complete)


__all__ = [
    "CHECKPOINT_FORMAT",
    "DTYPES",
    "bind_model_accelerator_backends",
    "build_codec",
    "load_configuration",
    "prefix_reconstructions",
]
