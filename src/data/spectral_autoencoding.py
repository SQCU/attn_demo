"""Prepared coefficient-native task consumed by spectral autoencoders."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from .coefficients import CoefficientBatch
from .image_serialization import (
    ImageCoefficientSerialization,
    cast_coefficient_serialization,
)
from .spectral_patches import (
    PackedSpectralPatches,
    prepare_spectral_patches,
)


@dataclass(frozen=True, slots=True)
class SpectralAutoencodingTask:
    """DNN input and reconstruction target in one coefficient serialization."""

    model_input: PackedSpectralPatches
    target: CoefficientBatch
    serialization: ImageCoefficientSerialization


@dataclass(frozen=True, slots=True)
class ScaleCoefficientLosses:
    """Direct coefficient reconstruction loss at every scale frame."""

    total: torch.Tensor
    coefficient: torch.Tensor


def prepare_spectral_autoencoding(
    coefficients: CoefficientBatch,
    *,
    serialization: ImageCoefficientSerialization,
    tokens_per_scale: int | Sequence[int],
    cells_per_patch: Sequence[int] | None,
    model_dtype: torch.dtype,
) -> SpectralAutoencodingTask:
    """Cast a source document and prepare its scale-major Morton DNN rows."""

    target = cast_coefficient_serialization(coefficients, serialization)
    patches = prepare_spectral_patches(
        target,
        tokens_per_scale=tokens_per_scale,
        cells_per_patch=cells_per_patch,
    )
    model_input = PackedSpectralPatches(
        scale_values=tuple(
            values.to(dtype=model_dtype) for values in patches.scale_values
        ),
        framing=patches.framing,
    )
    return SpectralAutoencodingTask(
        model_input=model_input,
        target=target,
        serialization=serialization,
    )


def scale_coefficient_reconstruction_losses(
    predictions: tuple[torch.Tensor, ...],
    task: SpectralAutoencodingTask,
    *,
    accumulation_dtype: torch.dtype,
) -> ScaleCoefficientLosses:
    """Compare every emitted scale only with that scale's coefficients."""

    patches = task.model_input
    documents = patches.framing.document_offsets.shape[0] - 1
    scale_losses = []
    for prediction, expected, offsets, validity in zip(
        predictions,
        patches.scale_values,
        patches.framing.scale_document_offsets,
        patches.framing.scale_validity,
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
    return ScaleCoefficientLosses(
        total=coefficient,
        coefficient=coefficient,
    )


def serialization_from_data_configuration(
    data_configuration: Mapping[str, object],
) -> ImageCoefficientSerialization:
    """Read the one basis contract shared by source, task, and DNN input."""

    return ImageCoefficientSerialization.from_mapping(
        data_configuration["serialization"]
    )


__all__ = [
    "ScaleCoefficientLosses",
    "SpectralAutoencodingTask",
    "prepare_spectral_autoencoding",
    "scale_coefficient_reconstruction_losses",
    "serialization_from_data_configuration",
]
