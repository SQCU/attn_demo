"""Shared construction and coefficient reconstruction task for continuous SIT."""

from collections.abc import Mapping
import json
from pathlib import Path
from typing import cast

import torch

from codec.sit_continuous import Codec
from codec.sit_continuous_configuration import (
    continuous_sit_config_from_mapping,
    sparse_multilod_sit_config_from_mapping,
    stochastic_sit_routing_config_from_mapping,
    ztp_sit_sparsity_config_from_mapping,
)
from src.dnn.modules import (
    ContinuousSITOutput,
    SparseMultiLODContinuousSpectralImageTokenizer,
    StochasticRoutedContinuousSpectralImageTokenizer,
    PublicRouteContinuousSITEncoding,
    ZTPCategoricalSparseContinuousSpectralImageTokenizer,
)
from src.data import (
    CoefficientBatch,
    PreparedSpectralAutoencoding,
    SpectralDecoderGeometry,
    SpectralTrainingContext,
    prepare_spectral_decoder_execution,
    prepare_public_route_spectral_decoder_execution,
    ragged_field_metadata_rows,
    reconstruct_spectral_patches,
    spectral_decoder_geometry_from_metadata_rows,
)


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
CHECKPOINT_FORMAT = "sit_continuous_training_v2_literal_metadata"


def bind_model_accelerator_backends(
    model_configuration: Mapping[str, object],
    device: torch.device | str,
) -> None:
    """Bind explicitly configured device operators before model preflight."""

    factorization = model_configuration["projection_factorization"]
    independent = model_configuration["independent_projection"]
    tied = model_configuration["tied_projection"]
    backends = []
    if isinstance(factorization, Mapping):
        backends.extend((
            str(factorization["strip_backend"]),
            str(factorization["basis_backend"]),
        ))
    elif isinstance(independent, Mapping):
        backends.append(str(independent["backend"]))
    elif isinstance(tied, Mapping):
        backends.append(str(tied["backend"]))
    for backbone_name in ("encoder_backbone", "decoder_backbone"):
        backbone = model_configuration.get(backbone_name)
        if isinstance(backbone, Mapping):
            projection = backbone.get("projection")
            if isinstance(projection, Mapping):
                backends.append(str(projection["backend"]))
    epsilon_ztc_field = model_configuration.get("epsilon_ztc_field")
    if isinstance(epsilon_ztc_field, Mapping):
        projection = epsilon_ztc_field.get("projection")
        if isinstance(projection, Mapping):
            backends.append(str(projection["backend"]))
    if not backends:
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
        previous = merged[name] if name in merged else None
        merged[name] = (
            _merge_configuration(previous, value)
            if isinstance(previous, Mapping) and isinstance(value, Mapping)
            else value
        )
    return merged


def load_configuration(path: Path) -> dict[str, object]:
    """Resolve the paper model configuration into one experiment mapping."""

    configuration = json.loads(path.read_text())
    experiment_path = (
        configuration.pop("experiment_configuration")
        if "experiment_configuration" in configuration
        else None
    )
    if experiment_path is not None:
        reference = Path(experiment_path)
        if not reference.is_absolute():
            reference = path.resolve().parents[1] / reference
        configuration = _merge_configuration(
            load_configuration(reference),
            configuration,
        )
    model_path = (
        configuration.pop("model_configuration")
        if "model_configuration" in configuration
        else None
    )
    if model_path is not None:
        reference = Path(model_path)
        if not reference.is_absolute():
            reference = path.resolve().parents[1] / reference
        base = load_configuration(reference)
        configuration["model"] = _merge_configuration(
            base["model"],
            configuration["model"] if "model" in configuration else {},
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
    codec_module = str(model_configuration["codec_module"])
    if codec_module == "continuous_sit_sparse_multilod":
        serialization = model_configuration["coefficient_serialization"]
        cells_per_brick = int(serialization["cells_per_brick"])
        channels = int(model_configuration["coefficient_channels"])
        patch_dimensions = (
            channels * cells_per_brick,
            3 * channels * cells_per_brick,
        )
    sit_config = continuous_sit_config_from_mapping(
        model_configuration,
        patch_dimensions,
    )
    if codec_module == "continuous_sit_reference":
        return Codec(
            sit_config,
            device=device,
            dtype=dtype,
        )
    if codec_module == "continuous_sit_stochastic_routing":
        return StochasticRoutedContinuousSpectralImageTokenizer(
            sit_config,
            stochastic_sit_routing_config_from_mapping(
                model_configuration
            ),
            device=device,
            dtype=dtype,
        )
    if codec_module == "continuous_sit_ztp_sparsity":
        return ZTPCategoricalSparseContinuousSpectralImageTokenizer(
            sit_config,
            ztp_sit_sparsity_config_from_mapping(model_configuration),
            device=device,
            dtype=dtype,
        )
    if codec_module == "continuous_sit_sparse_multilod":
        return SparseMultiLODContinuousSpectralImageTokenizer(
            sit_config,
            sparse_multilod_sit_config_from_mapping(model_configuration),
            device=device,
            dtype=dtype,
        )
    raise ValueError(f"unknown configured codec module {codec_module}")


def reconstruct_task(
    model: Codec,
    prepared: PreparedSpectralAutoencoding,
) -> tuple[ContinuousSITOutput, SpectralTrainingContext]:
    """Run SIT across its literal-token decoder boundary.

    The source framing terminates at the encoder.  The decoder receives the
    literal RVQ token IDs, decodes their exact integer descriptor rows, and
    asks the data module to derive output geometry from those decoded rows.
    """

    _encoded, output, decoder_context = reconstruct_task_with_auxiliary(
        model,
        prepared,
    )
    return output, decoder_context


def reconstruct_task_with_auxiliary(
    model: Codec,
    prepared: PreparedSpectralAutoencoding,
):
    """Run the shared task while retaining optional encoder observations."""

    encoder_tensors, _ = prepared
    encoded = model.encode_with_auxiliary(encoder_tensors)
    encoding = encoded.encoding
    decoder_tensors, decoder_context = prepare_decoder_execution(
        model,
        encoding,
    )
    return encoded, model(encoding, decoder_tensors), decoder_context


def prepare_decoder_execution(model: Codec, encoding):
    """Decode the public stream into its configured decoder tensor packet."""

    decoded_metadata_rows = model.decode_metadata_tokens(encoding)
    if isinstance(encoding, PublicRouteContinuousSITEncoding):
        decoder_geometry = spectral_decoder_geometry_from_metadata_rows(
            ragged_field_metadata_rows(decoded_metadata_rows),
            device=encoding.content_latents.device,
        )
        route_operands = model.decode_routing_tokens(
            encoding,
            decoder_geometry.document_offsets,
            decoder_geometry.positions,
        )
        decoder_tensors, decoder_context = (
            prepare_public_route_spectral_decoder_execution(
                encoding.content_latents,
                route_operands.selected_source_indices,
                route_operands.positions,
                encoding.metadata_token_ids,
                encoding.metadata_document_offsets,
                decoded_metadata_rows,
                decoder_geometry,
            )
        )
        decoder_context["public_route_successor_mask_ids"] = (
            route_operands.successor_mask_ids
        )
    else:
        decoder_tensors, decoder_context = prepare_spectral_decoder_execution(
            encoding.content_latents,
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
            decoded_metadata_rows,
        )
    return decoder_tensors, decoder_context


def target_coefficients(
    prepared: PreparedSpectralAutoencoding,
) -> CoefficientBatch:
    """Read the reconstruction target from the adjacent training context."""

    return cast(CoefficientBatch, prepared[1]["target"])


def literal_metadata_transport(
    model: Codec,
    metadata_document_offsets: torch.Tensor,
) -> dict[str, object]:
    """Describe the fixed-width packing cost of public metadata token IDs."""

    vocabulary_size = model.encoder.metadata_rvq.token_layout.vocabulary_size
    bits_per_token = max(1, (vocabulary_size - 1).bit_length())
    token_counts = tuple(
        int(value)
        for value in metadata_document_offsets.diff().detach().cpu().tolist()
    )
    return {
        "vocabulary_size": vocabulary_size,
        "bits_per_token": bits_per_token,
        "token_counts_by_document": list(token_counts),
        "minimum_packed_bytes_by_document": [
            (count * bits_per_token + 7) // 8 for count in token_counts
        ],
    }


def prefix_reconstructions(
    scale_values: tuple[torch.Tensor, ...],
    geometry: SpectralDecoderGeometry,
    full_reconstruction: CoefficientBatch | None = None,
) -> tuple[CoefficientBatch, ...]:
    """Decode content prefixes while retaining the literal metadata prefix."""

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
    "DTYPES",
    "bind_model_accelerator_backends",
    "build_codec",
    "literal_metadata_transport",
    "prepare_decoder_execution",
    "load_configuration",
    "prefix_reconstructions",
    "reconstruct_task",
    "reconstruct_task_with_auxiliary",
    "target_coefficients",
]
