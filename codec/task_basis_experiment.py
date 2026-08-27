"""Construction and configuration authority for the literal task-basis SiT."""

from collections.abc import Mapping
import hashlib
import json
import torch

from codec.sit_configuration_io import load_configuration
from codec.task_basis_configuration import (
    DTYPES,
    task_basis_sit_config_from_mapping,
)
from src.dnn.modules.task_basis_tokenizer import TaskBasisSpectralTokenizer


def task_basis_training_contract(
    configuration: Mapping[str, object],
) -> dict[str, object]:
    """Retain every resolved operand that determines one optimizer run."""

    match configuration:
        case {
            "name": str() as name,
            "model": Mapping() as model,
            "training": Mapping() as training,
            "execution": Mapping() as execution,
            "task_basis_source_members": Mapping() as source_members,
            "population": {"training": Mapping() as population},
        }:
            return {
                "name": name,
                "model": dict(model),
                "training": dict(training),
                "execution": dict(execution),
                "task_basis_source_members": dict(source_members),
                "population": dict(population),
            }
        case malformed:
            raise TypeError(
                f"unsupported resolved task-basis training contract {malformed!r}"
            )


def task_basis_training_contract_sha256(
    contract: Mapping[str, object],
) -> str:
    payload = json.dumps(
        contract,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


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
    # The pure-data source case is resolved outside the shared model.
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
    "task_basis_training_contract",
    "task_basis_training_contract_sha256",
]
