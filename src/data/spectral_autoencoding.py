"""One model-owned data module for coefficient spectral autoencoding."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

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
from .source import CoefficientProducer, open_source, prepare_batch


@dataclass(frozen=True, slots=True)
class SpectralAutoencodingTask:
    """DNN input and reconstruction target in one coefficient serialization."""

    model_input: PackedSpectralPatches
    target_scale_values: tuple[torch.Tensor, ...]
    target: CoefficientBatch
    serialization: ImageCoefficientSerialization


@dataclass(frozen=True, slots=True)
class SpectralAutoencodingDataModule:
    """Bind a content source to the model's one coefficient representation."""

    source: CoefficientProducer
    serialization: ImageCoefficientSerialization
    tokens_per_scale: tuple[int, ...]
    cells_per_patch: tuple[int, ...] | None
    model_dtype: torch.dtype

    def prepare(
        self,
        sample_keys: Sequence[object],
    ) -> SpectralAutoencodingTask:
        return _prepare_spectral_autoencoding(
            prepare_batch(self.source, sample_keys),
            serialization=self.serialization,
            tokens_per_scale=self.tokens_per_scale,
            cells_per_patch=self.cells_per_patch,
            model_dtype=self.model_dtype,
        )


@dataclass(frozen=True, slots=True)
class ScaleCoefficientLosses:
    """Direct coefficient reconstruction loss at every scale frame."""

    total: torch.Tensor
    coefficient: torch.Tensor


@dataclass(frozen=True, slots=True)
class ScaleFSQLikelihoodLosses:
    """Factorized finite-scalar likelihood at every coefficient row."""

    total: torch.Tensor
    fsq_nll: torch.Tensor
    position_nll: tuple[torch.Tensor, ...]


def _finite_laplace_log_partition(
    centers: torch.Tensor,
    *,
    levels: int,
    temperature: float,
) -> torch.Tensor:
    """Log normalizer for exp(-abs(level - center) / temperature)."""

    lower = centers.floor().to(torch.int64)
    log_ratio = -1.0 / temperature
    ratio = math.exp(log_ratio)
    denominator = 1.0 - ratio
    left_count = lower + 1
    left = (
        torch.exp(-(centers - lower) / temperature)
        * (1.0 - torch.exp(left_count * log_ratio))
        / denominator
    )
    right_count = levels - lower - 1
    right = (
        torch.exp(-(lower + 1 - centers) / temperature)
        * (1.0 - torch.exp(right_count * log_ratio))
        / denominator
    )
    return (left + right).log()


def _factorized_fsq_excess_nll(
    prediction: torch.Tensor,
    expected: torch.Tensor,
    validity: torch.Tensor,
    *,
    levels: int,
    temperature: float,
    companding_scale: float,
) -> torch.Tensor:
    """Support-balanced FSQ likelihood regret for each patch row."""

    half_range = 0.5 * (levels - 1)
    target_centers = (
        torch.tanh(expected / companding_scale) + 1.0
    ) * half_range
    target_ids = target_centers.round().clamp(0, levels - 1)
    predicted_centers = (
        torch.tanh(prediction / companding_scale) + 1.0
    ) * half_range
    predicted_log_partition = _finite_laplace_log_partition(
        predicted_centers,
        levels=levels,
        temperature=temperature,
    )
    target_log_partition = _finite_laplace_log_partition(
        target_ids,
        levels=levels,
        temperature=temperature,
    )
    predicted_nll = (
        (target_ids - predicted_centers).abs() / temperature
        + predicted_log_partition
    )
    valid = validity.to(torch.bool)
    live = valid & target_ids.ne(half_range)
    zero = valid & target_ids.eq(half_range)
    excess_nll = predicted_nll - target_log_partition
    live_count = live.sum(-1)
    zero_count = zero.sum(-1)
    live_mean = (
        excess_nll * live.to(excess_nll.dtype)
    ).sum(-1) / live_count.clamp_min(1)
    zero_mean = (
        excess_nll * zero.to(excess_nll.dtype)
    ).sum(-1) / zero_count.clamp_min(1)
    present_partitions = live_count.gt(0).to(
        excess_nll.dtype
    ) + zero_count.gt(0).to(excess_nll.dtype)
    return (live_mean + zero_mean) / present_partitions.clamp_min(1)


def scale_fsq_likelihood_losses(
    predictions: tuple[torch.Tensor, ...],
    task: SpectralAutoencodingTask,
    *,
    accumulation_dtype: torch.dtype,
    levels: int,
    temperature: float,
    companding_scales: Sequence[float],
) -> ScaleFSQLikelihoodLosses:
    """Assign one width-independent finite-scalar error to every patch row."""

    patches = task.model_input
    documents = patches.framing.document_offsets.shape[0] - 1
    scale_losses = []
    position_losses = []
    for prediction, expected, offsets, validity, companding_scale in zip(
        predictions,
        task.target_scale_values,
        patches.framing.scale_document_offsets,
        patches.framing.scale_validity,
        companding_scales,
    ):
        row_loss = _factorized_fsq_excess_nll(
            prediction.to(dtype=accumulation_dtype),
            expected.to(dtype=accumulation_dtype),
            validity,
            levels=levels,
            temperature=temperature,
            companding_scale=float(companding_scale),
        )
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
        document_loss = row_loss.new_zeros(documents).index_add(
            0,
            document_ids,
            row_loss,
        )
        scale_losses.append((document_loss / row_counts).mean())
        position_losses.append(row_loss)
    fsq_nll = torch.stack(tuple(scale_losses))
    return ScaleFSQLikelihoodLosses(
        total=fsq_nll,
        fsq_nll=fsq_nll,
        position_nll=tuple(position_losses),
    )


def spectral_reconstruction_losses(
    predictions: tuple[torch.Tensor, ...],
    task: SpectralAutoencodingTask,
    *,
    configuration: Mapping[str, object],
    accumulation_dtype: torch.dtype,
) -> ScaleCoefficientLosses | ScaleFSQLikelihoodLosses:
    """Apply the reconstruction likelihood selected by experiment config."""

    if str(configuration["name"]) == "factorized_fsq_nll":
        return scale_fsq_likelihood_losses(
            predictions,
            task,
            accumulation_dtype=accumulation_dtype,
            levels=int(configuration["levels"]),
            temperature=float(configuration["temperature"]),
            companding_scales=tuple(
                float(value)
                for value in configuration["companding_scales"]
            ),
        )
    return scale_coefficient_reconstruction_losses(
        predictions,
        task,
        accumulation_dtype=accumulation_dtype,
    )


def _prepare_spectral_autoencoding(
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
        target_scale_values=patches.scale_values,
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
        task.target_scale_values,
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


def serialization_from_model_configuration(
    model_configuration: Mapping[str, object],
) -> ImageCoefficientSerialization:
    """Read the coefficient contract owned by the model definition."""

    return ImageCoefficientSerialization.from_mapping(
        model_configuration["coefficient_serialization"]
    )


def open_spectral_autoencoding_data_module(
    *,
    model_configuration: Mapping[str, object],
    data_configuration: Mapping[str, object],
    device: torch.device,
    model_dtype: torch.dtype,
) -> SpectralAutoencodingDataModule:
    """Construct the sole source-to-model preparation path used by SIT."""

    serialization = serialization_from_model_configuration(
        model_configuration
    )
    scale_count = int(model_configuration["scale_count"])
    configured_tokens = model_configuration["tokens_per_scale"]
    tokens_per_scale = (
        (int(configured_tokens),) * scale_count
        if isinstance(configured_tokens, int)
        else tuple(int(value) for value in configured_tokens)
    )
    cells_per_patch = (
        None
        if "cells_per_patch" not in model_configuration
        else tuple(
            int(value)
            for value in model_configuration["cells_per_patch"]
        )
    )
    return SpectralAutoencodingDataModule(
        source=open_source(
            str(data_configuration["source"]),
            config=data_configuration["config"],
            device=device,
            serialization=serialization,
        ),
        serialization=serialization,
        tokens_per_scale=tokens_per_scale,
        cells_per_patch=cells_per_patch,
        model_dtype=model_dtype,
    )


__all__ = [
    "ScaleCoefficientLosses",
    "ScaleFSQLikelihoodLosses",
    "SpectralAutoencodingDataModule",
    "SpectralAutoencodingTask",
    "open_spectral_autoencoding_data_module",
    "scale_coefficient_reconstruction_losses",
    "scale_fsq_likelihood_losses",
    "serialization_from_model_configuration",
    "spectral_reconstruction_losses",
]
