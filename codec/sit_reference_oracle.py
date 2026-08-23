"""Fixed-depth correctness reference for the mandatory channel-lane SIT."""

from typing import cast

import torch

from codec.sit_continuous_experiment import bind_model_accelerator_backends
from src.data import (
    CoefficientBatch,
    PreparedSpectralAutoencoding,
    PreparedSpectralDecoderExecution,
    SpectralDecoderGeometry,
    SpectralTrainingContext,
    prepare_spectral_decoder_execution,
    reconstruct_spectral_patches,
)
from src.dnn.reference_sit import (
    ContinuousSITEncoderForward,
    ContinuousSITEncoding,
    ContinuousSITOutput,
    ReferenceContinuousSpectralImageTokenizer,
    reference_sit_config_from_mapping,
)


CHECKPOINT_FORMAT = "sit_continuous_training_v3_channel_lanes"


def build_reference_codec(
    model_configuration,
    checkpoint_patch_dimensions: tuple[int, ...],
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> ReferenceContinuousSpectralImageTokenizer:
    """Construct the fixed-depth correctness reference for current artifacts."""

    bind_model_accelerator_backends(model_configuration, device)
    return ReferenceContinuousSpectralImageTokenizer(
        reference_sit_config_from_mapping(
            model_configuration,
            checkpoint_patch_dimensions,
        ),
        device=device,
        dtype=dtype,
    )


def reconstruct_task(
    model: ReferenceContinuousSpectralImageTokenizer,
    prepared: PreparedSpectralAutoencoding,
) -> tuple[ContinuousSITOutput, SpectralTrainingContext]:
    encoded, output, decoder_context = reconstruct_task_with_auxiliary(
        model,
        prepared,
    )
    del encoded
    return output, decoder_context


def reconstruct_task_with_auxiliary(
    model: ReferenceContinuousSpectralImageTokenizer,
    prepared: PreparedSpectralAutoencoding,
) -> tuple[
    ContinuousSITEncoderForward,
    ContinuousSITOutput,
    SpectralTrainingContext,
]:
    encoder_tensors, _ = prepared
    encoded = model.encode_with_auxiliary(encoder_tensors)
    decoder_tensors, decoder_context = prepare_decoder_execution(
        model,
        encoded.encoding,
    )
    return encoded, model(encoded.encoding, decoder_tensors), decoder_context


def prepare_decoder_execution(
    model: ReferenceContinuousSpectralImageTokenizer,
    encoding: ContinuousSITEncoding,
) -> tuple[PreparedSpectralDecoderExecution, SpectralTrainingContext]:
    decoded_metadata_rows = model.decode_metadata_tokens(encoding)
    return prepare_spectral_decoder_execution(
        encoding.content_latents,
        encoding.metadata_token_ids,
        encoding.metadata_document_offsets,
        decoded_metadata_rows,
    )


def target_coefficients(
    prepared: PreparedSpectralAutoencoding,
) -> CoefficientBatch:
    return cast(CoefficientBatch, prepared[1]["target"])


def prefix_reconstructions(
    scale_values: tuple[torch.Tensor, ...],
    geometry: SpectralDecoderGeometry,
    full_reconstruction: CoefficientBatch | None = None,
) -> tuple[CoefficientBatch, ...]:
    incomplete = tuple(
        reconstruct_spectral_patches(
            tuple(
                values if scale <= prefix else torch.zeros_like(values)
                for scale, values in enumerate(scale_values)
            ),
            geometry,
        )
        for prefix in range(len(scale_values) - 1)
    )
    complete = (
        reconstruct_spectral_patches(scale_values, geometry)
        if full_reconstruction is None
        else full_reconstruction
    )
    return (*incomplete, complete)


__all__ = [
    "CHECKPOINT_FORMAT",
    "build_reference_codec",
    "prefix_reconstructions",
    "prepare_decoder_execution",
    "reconstruct_task",
    "reconstruct_task_with_auxiliary",
    "target_coefficients",
]
