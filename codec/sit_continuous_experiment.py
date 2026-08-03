"""Shared construction and coefficient reconstruction task for continuous SIT."""

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import NamedTuple

import torch

from codec.sit_continuous import Codec
from codec.sit_continuous_configuration import (
    continuous_sit_config_from_mapping,
)
from src.data import (
    CoefficientBatch,
    PackedSpectralPatches,
    prepare_spectral_patches,
    reconstruct_spectral_patches,
)


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
CHECKPOINT_FORMAT = "sit_continuous_training_v1"


class ContinuousSITLosses(NamedTuple):
    """Direct coefficient reconstruction loss for every scale frame."""

    total: torch.Tensor
    coefficient: torch.Tensor


def _merge_configuration(
    base: Mapping[str, object],
    override: Mapping[str, object],
) -> dict[str, object]:
    merged = dict(base)
    for name, value in override.items():
        previous = merged.get(name)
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
        base = json.loads(reference.read_text())
        model = dict(base["model"])
        model.update(configuration.get("model", {}))
        configuration["model"] = model
        if "data" not in configuration:
            configuration["data"] = base["data"]
    return configuration


def model_coefficients(
    coefficients: CoefficientBatch,
    dtype: torch.dtype,
) -> CoefficientBatch:
    return CoefficientBatch(
        bricks=coefficients.bricks.to(dtype=dtype),
        geometry=coefficients.geometry,
        source_parameters=coefficients.source_parameters,
    )


def model_patches(
    coefficients: CoefficientBatch,
    *,
    tokens_per_scale: int | Sequence[int],
    cells_per_patch: Sequence[int] | None = None,
    dtype: torch.dtype,
) -> PackedSpectralPatches:
    patches = prepare_spectral_patches(
        coefficients,
        tokens_per_scale=tokens_per_scale,
        cells_per_patch=cells_per_patch,
    )
    return PackedSpectralPatches(
        scale_values=tuple(
            values.to(dtype=dtype) for values in patches.scale_values
        ),
        framing=patches.framing,
    )


def build_codec(
    model_configuration: Mapping[str, object],
    patch_dimensions: tuple[int, ...],
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> Codec:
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


def reconstruction_losses(
    scale_values: tuple[torch.Tensor, ...],
    target_patches: PackedSpectralPatches,
    target: CoefficientBatch,
    loss_configuration: Mapping[str, object],
) -> ContinuousSITLosses:
    """Compare each decoder scale frame with its coefficient target.

    Later-scale states retain causal access to coarser states. The objective is
    attached only to coefficients emitted in the scale frame being scored, so
    no later loss is routed through an earlier scale's coefficient readout.
    """

    accumulation_dtype = DTYPES[
        str(loss_configuration["accumulation_dtype"])
    ]
    documents = target_patches.framing.document_offsets.shape[0] - 1
    scale_losses = []
    for prediction, expected, offsets, validity in zip(
        scale_values,
        target_patches.scale_values,
        target_patches.framing.scale_document_offsets,
        target_patches.framing.scale_validity,
    ):
        prediction = prediction.to(dtype=accumulation_dtype)
        expected = expected.to(dtype=accumulation_dtype)
        valid = validity.to(dtype=accumulation_dtype)
        row_counts = offsets.diff().to(torch.int64)
        document_ids = torch.repeat_interleave(
            torch.arange(
                documents,
                dtype=torch.int64,
                device=prediction.device,
            ),
            row_counts,
            output_size=prediction.shape[0],
        )
        squared_error = ((prediction - expected).square() * valid).sum(-1)
        valid_count = valid.sum(-1)
        document_error = prediction.new_zeros(documents).index_add(
            0,
            document_ids,
            squared_error,
        )
        document_count = prediction.new_zeros(documents).index_add(
            0,
            document_ids,
            valid_count,
        )
        scale_losses.append((document_error / document_count).mean())
    coefficient = torch.stack(tuple(scale_losses))
    return ContinuousSITLosses(
        total=coefficient,
        coefficient=coefficient,
    )


__all__ = [
    "CHECKPOINT_FORMAT",
    "ContinuousSITLosses",
    "DTYPES",
    "build_codec",
    "load_configuration",
    "model_coefficients",
    "model_patches",
    "prefix_reconstructions",
    "reconstruction_losses",
]
