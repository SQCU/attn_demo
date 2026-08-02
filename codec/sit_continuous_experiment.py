"""Shared construction and multi-scale objective for continuous SIT runs."""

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
    PackedSpectralPatches,
    pack_documents,
    prepare_spectral_patches,
    reconstruct_spectral_patches,
)
from src.dnn.modules import (
    PackedReconstructionLosses,
    coefficient_reconstruction_losses,
)


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
CHECKPOINT_FORMAT = "sit_continuous_training_v1"


def load_configuration(path: Path) -> dict[str, object]:
    """Resolve the paper model configuration into one experiment mapping."""

    configuration = json.loads(path.read_text())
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
    tokens_per_scale: int,
    dtype: torch.dtype,
) -> PackedSpectralPatches:
    patches = prepare_spectral_patches(
        coefficients,
        tokens_per_scale=tokens_per_scale,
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
    """Decode every complete scale prefix, zeroing only unavailable octaves."""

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


def repeated_prefix_documents(
    prefixes: tuple[CoefficientBatch, ...],
    target: CoefficientBatch,
) -> tuple[CoefficientBatch, CoefficientBatch]:
    """Put document-major scale prefixes into the shared multi-rate reducer."""

    reconstructions = pack_documents(
        tuple(
            prefixes[prefix].document(document)
            for document in range(target.document_count)
            for prefix in range(len(prefixes))
        )
    )
    targets = pack_documents(
        tuple(
            target.document(document)
            for document in range(target.document_count)
            for _ in prefixes
        )
    )
    return reconstructions, targets


def reconstruction_losses(
    prefixes: tuple[CoefficientBatch, ...],
    target: CoefficientBatch,
    loss_configuration: Mapping[str, object],
) -> PackedReconstructionLosses:
    reconstruction, repeated_target = repeated_prefix_documents(
        prefixes,
        target,
    )
    accumulation_dtype = DTYPES[
        str(loss_configuration["accumulation_dtype"])
    ]
    reconstruction = model_coefficients(
        reconstruction,
        accumulation_dtype,
    )
    repeated_target = model_coefficients(
        repeated_target,
        accumulation_dtype,
    )
    return coefficient_reconstruction_losses(
        reconstruction,
        repeated_target,
        rates=len(prefixes),
        charbonnier_weight=float(
            loss_configuration["charbonnier_weight"]
        ),
        charbonnier_epsilon=float(
            loss_configuration["charbonnier_epsilon"]
        ),
        document_mean_weight=float(
            loss_configuration["document_mean_weight"]
        ),
        document_rms_weight=float(
            loss_configuration["document_rms_weight"]
        ),
        document_covariance_weight=float(
            loss_configuration["document_covariance_weight"]
        ),
    )


__all__ = [
    "CHECKPOINT_FORMAT",
    "DTYPES",
    "build_codec",
    "load_configuration",
    "model_coefficients",
    "model_patches",
    "prefix_reconstructions",
    "reconstruction_losses",
    "repeated_prefix_documents",
]
