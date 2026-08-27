"""Construction and configuration authority for the literal task-basis SiT."""

from collections.abc import Mapping
import torch

from codec.sit_configuration_io import load_configuration
from codec.task_basis_configuration import (
    DTYPES,
    task_basis_sit_config_from_mapping,
)
from src.dnn.modules.task_basis_tokenizer import TaskBasisSpectralTokenizer
from src.data.audio_chirplet_types import audio_chirplet_config_from_mapping
from src.data.haar_task_basis import (
    haar_task_basis_config_from_mapping,
)


def complete_checkpoint_model_configuration(
    checkpoint_configuration: Mapping[str, object],
) -> dict[str, object]:
    return dict(checkpoint_configuration["model"])


def _bind_projection_backend(
    projection: Mapping[str, object],
    device: torch.device | str,
) -> None:
    backend = str(projection["backend"])
    target = torch.device(device)
    match (target.type, backend.startswith("selfopt_nvfp4_"), target.index):
        case ("cuda", True, None):
            from de_fault_transformer.selfopt_nvfp4.selfopt_cuda_ops import (
                bind_selfopt_cuda_extension,
            )

            bind_selfopt_cuda_extension(torch.cuda.current_device())
        case ("cuda", True, int() as index):
            from de_fault_transformer.selfopt_nvfp4.selfopt_cuda_ops import (
                bind_selfopt_cuda_extension,
            )

            bind_selfopt_cuda_extension(index)
        case _:
            return


def build_task_basis_codec(
    model_configuration: Mapping[str, object],
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> TaskBasisSpectralTokenizer:
    values = dict(model_configuration)
    torch.manual_seed(int(values["initialization_seed"]))
    for projection in (
        values["basis_row_embedding"],
        values["basis_row_unembedding"],
        values["encoder_backbone"]["projection"],
        values["decoder_backbone"]["projection"],
    ):
        _bind_projection_backend(projection, device)
    task_basis = values["task_basis"]
    match str(task_basis["name"]):
        case "complete_complex_audio_chirplet_frame_v1":
            basis = audio_chirplet_config_from_mapping(
                task_basis["audio_chirplet"]
            )
        case "orthonormal_haar_2d_v1":
            basis = haar_task_basis_config_from_mapping(task_basis["image_haar"])
        case values:
            raise TypeError(f"unsupported task basis {values!r}")
    return TaskBasisSpectralTokenizer(
        task_basis_sit_config_from_mapping(values),
        basis,
        device=device,
        dtype=dtype,
    )


__all__ = [
    "DTYPES",
    "build_task_basis_codec",
    "complete_checkpoint_model_configuration",
    "load_configuration",
]
