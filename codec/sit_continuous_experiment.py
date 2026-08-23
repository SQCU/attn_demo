"""Production construction for the continuous spectral tokenizer."""

from collections.abc import Mapping
from pathlib import Path

import torch

from codec.sit_configuration_io import load_configuration, merge_configuration
from codec.sit_continuous_configuration import (
    continuous_sit_config_from_mapping,
    sparse_multilod_sit_config_from_mapping,
)
from codec.sit_execution_recipe import apply_execution_recipe
from src.dnn.modules import (
    ContinuousSpectralImageTokenizer,
)
from src.terminal_host import terminal_host_values


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
BuiltCodec = ContinuousSpectralImageTokenizer
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_CONFIGURATION = ROOT / "configs/sit_continuous_model_default.json"


def complete_model_configuration(
    model_configuration: Mapping[str, object],
) -> dict[str, object]:
    """Apply one partial model override to the sole complete model schema."""

    base = load_configuration(DEFAULT_MODEL_CONFIGURATION)["model"]
    model = merge_configuration(base, model_configuration)
    recipe_override = model.get("execution_recipe")
    if isinstance(recipe_override, Mapping):
        recipe_path = (
            ROOT
            / "configs/execution"
            / f"{recipe_override['name']}.json"
        )
        recipe = merge_configuration(
            load_configuration(recipe_path),
            recipe_override,
        )
        model["execution_recipe"] = recipe
        model = apply_execution_recipe(model, recipe)
    return model


def complete_checkpoint_model_configuration(
    checkpoint_configuration: Mapping[str, object],
) -> dict[str, object]:
    """Construct a checkpoint model from its one named training config."""

    named_configuration = load_configuration(
        ROOT / "configs" / f"{checkpoint_configuration['name']}.json"
    )
    model = merge_configuration(
        named_configuration["model"],
        checkpoint_configuration["model"],
    )
    return complete_model_configuration(model)


def bind_projection_accelerator_backend(
    projection_configuration: Mapping[str, object],
    device: torch.device | str,
) -> None:
    """Bind one explicitly configured projection backend before construction."""

    backend = str(projection_configuration["backend"])
    target = torch.device(device)
    if target.type != "cuda" or not backend.startswith("selfopt_nvfp4_"):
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


def bind_model_accelerator_backends(
    model_configuration: Mapping[str, object],
    device: torch.device | str,
) -> None:
    """Bind explicitly configured device operators before model preflight."""

    recipe = model_configuration.get("execution_recipe")
    if not isinstance(recipe, Mapping):
        return
    bind_projection_accelerator_backend(
        {"backend": recipe["projection_backend"]},
        device,
    )
    bind_projection_accelerator_backend(
        {"backend": recipe["coefficient_projection_backend"]},
        device,
    )


def _iter_projection_configurations(
    model_configuration: Mapping[str, object],
):
    """Yield every projection mapping the model configuration carries."""

    for name in ("independent_projection", "tied_projection"):
        value = model_configuration.get(name)
        if isinstance(value, Mapping) and "backend" in value:
            yield value
    factorization = model_configuration.get("projection_factorization")
    if isinstance(factorization, Mapping):
        for key in ("strip_backend", "basis_backend"):
            if key in factorization:
                yield {"backend": factorization[key]}
    for name in ("encoder_backbone", "decoder_backbone", "epsilon_ztc_field"):
        block = model_configuration.get(name)
        if isinstance(block, Mapping):
            projection = block.get("projection")
            if isinstance(projection, Mapping) and "backend" in projection:
                yield projection
    successor = model_configuration.get("epsilon_successor")
    if isinstance(successor, Mapping):
        for name in ("teacher", "student", "decoder"):
            head = successor.get(name)
            if isinstance(head, Mapping):
                projection = head.get("projection")
                if isinstance(projection, Mapping) and "backend" in projection:
                    yield projection


def build_codec(
    model_configuration: Mapping[str, object],
    patch_dimensions: tuple[int, ...],
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> BuiltCodec:
    """Construct the sole production codec for full or sampled support."""

    model_configuration = complete_model_configuration(model_configuration)
    bind_model_accelerator_backends(model_configuration, device)
    for projection in _iter_projection_configurations(model_configuration):
        bind_projection_accelerator_backend(projection, device)
    serialization = model_configuration["coefficient_serialization"]
    cells_per_brick = int(serialization["cells_per_brick"])
    cells_per_patch = model_configuration["cells_per_patch"]
    patch_dimensions = (
        (cells_per_brick, 3 * cells_per_brick)
        if bool(serialization["variable_depth"])
        else (
            int(cells_per_patch[0]),
            3 * max(int(cells) for cells in cells_per_patch[1:]),
        )
    )
    sit_config = continuous_sit_config_from_mapping(
        model_configuration,
        patch_dimensions,
    )
    return ContinuousSpectralImageTokenizer(
        sit_config,
        sparse_multilod_sit_config_from_mapping(model_configuration),
        device=device,
        dtype=dtype,
    )


def literal_metadata_transport(
    model,
    metadata_document_offsets: torch.Tensor,
) -> dict[str, object]:
    """Describe the fixed-width packing cost of public metadata token IDs."""

    vocabulary_size = model.encoder.metadata_rvq.token_layout.vocabulary_size
    bits_per_token = max(1, (vocabulary_size - 1).bit_length())
    token_counts = tuple(
        int(value)
        for value in terminal_host_values(metadata_document_offsets.diff())
    )
    return {
        "vocabulary_size": vocabulary_size,
        "bits_per_token": bits_per_token,
        "token_counts_by_document": list(token_counts),
        "minimum_packed_bytes_by_document": [
            (count * bits_per_token + 7) // 8 for count in token_counts
        ],
    }


__all__ = [
    "DTYPES",
    "bind_model_accelerator_backends",
    "bind_projection_accelerator_backend",
    "build_codec",
    "complete_checkpoint_model_configuration",
    "complete_model_configuration",
    "literal_metadata_transport",
    "load_configuration",
]
