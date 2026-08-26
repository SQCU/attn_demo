"""Construction and configuration authority for the literal task-basis SiT."""

from collections.abc import Mapping
from pathlib import Path

import torch

from codec.sit_configuration_io import load_configuration, merge_configuration
from codec.task_basis_configuration import (
    DTYPES,
    task_basis_sit_config_from_mapping,
)
from src.dnn.modules.task_basis_tokenizer import TaskBasisSpectralTokenizer
from src.data.audio_chirplet_metadata import (
    audio_chirplet_layout_function_product,
)
from src.data.audio_chirplet_types import audio_chirplet_config_from_mapping
from src.data.haar_task_basis import (
    haar_layout_function_product,
    haar_task_basis_config_from_mapping,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_CONFIGURATION = ROOT / "configs/sit_continuous_model_default.json"


def complete_model_configuration(
    model_configuration: Mapping[str, object],
) -> dict[str, object]:
    base = load_configuration(DEFAULT_MODEL_CONFIGURATION)["model"]
    return merge_configuration(base, model_configuration)


def complete_checkpoint_model_configuration(
    checkpoint_configuration: Mapping[str, object],
) -> dict[str, object]:
    named = load_configuration(
        ROOT / "configs" / f"{checkpoint_configuration['name']}.json"
    )
    return complete_model_configuration(
        merge_configuration(named["model"], checkpoint_configuration["model"])
    )


def _bind_projection_backend(
    projection: Mapping[str, object],
    device: torch.device | str,
) -> None:
    backend = str(projection["backend"])
    target = torch.device(device)
    if target.type != "cuda" or not backend.startswith("selfopt_nvfp4_"):
        return
    from de_fault_transformer.selfopt_nvfp4.selfopt_cuda_ops import (
        bind_selfopt_cuda_extension,
    )

    bind_selfopt_cuda_extension(
        torch.cuda.current_device() if target.index is None else int(target.index)
    )


def build_task_basis_codec(
    model_configuration: Mapping[str, object],
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> TaskBasisSpectralTokenizer:
    values = complete_model_configuration(model_configuration)
    for projection in (
        values["basis_row_embedding"],
        values["basis_row_unembedding"],
        values["encoder_backbone"]["projection"],
        values["decoder_backbone"]["projection"],
    ):
        _bind_projection_backend(projection, device)
    task_basis = values["task_basis"]
    layout = {
        "complete_complex_audio_chirplet_frame_v1": lambda: (
            audio_chirplet_layout_function_product(
                audio_chirplet_config_from_mapping(task_basis["audio_chirplet"])
            )
        ),
        "orthonormal_haar_2d_v1": lambda: haar_layout_function_product(
            haar_task_basis_config_from_mapping(task_basis["image_haar"])
        ),
    }[str(task_basis["name"])]()
    return TaskBasisSpectralTokenizer(
        task_basis_sit_config_from_mapping(values),
        layout,
        device=device,
        dtype=dtype,
    )


__all__ = [
    "DTYPES",
    "build_task_basis_codec",
    "complete_checkpoint_model_configuration",
    "complete_model_configuration",
    "load_configuration",
]
