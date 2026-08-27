"""Construction and configuration authority for the literal task-basis SiT."""

from collections.abc import Mapping
import torch

from codec.sit_configuration_io import load_configuration
from codec.task_basis_configuration import (
    DTYPES,
    task_basis_sit_config_from_mapping,
)
from src.dnn.modules.task_basis_tokenizer import TaskBasisSpectralTokenizer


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
    # CLEANUP NOTE (2026-08-26): the shared model is constructed without any
    # source basis config.  Source selection is resolved separately from the
    # same ``task_basis`` mapping by
    # ``codec.task_basis_source_bindings.resolve_task_basis_source_binding``;
    # the former name-match here duplicated that selection and stored a
    # source class on the shared nn.Module.
    return TaskBasisSpectralTokenizer(
        task_basis_sit_config_from_mapping(values),
        device=device,
        dtype=dtype,
    )


__all__ = [
    "DTYPES",
    "build_task_basis_codec",
    "complete_checkpoint_model_configuration",
    "load_configuration",
]
