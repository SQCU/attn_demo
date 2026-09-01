"""Construction and configuration authority for the literal task-basis SiT."""

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import torch

from codec.sit_configuration_io import load_configuration as _load_configuration
from codec.literal_numeric import literal_integer
from codec.task_basis_configuration import (
    DTYPES as _DTYPES,
    task_basis_sit_config_from_mapping,
)
from codec.task_basis_source_operations import open_task_basis_source
from codec.task_basis_presentation import task_basis_selection_for_step
from src.data.header import (
    CompleteCoefficientRowPDFProducer,
    CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer,
    FineToCoarseLogLinearCompleteCoefficientRowPDFProducer,
    FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer,
    OpusRateTelescopeCompleteCoefficientRowPDFProducer,
    UniformCompleteCoefficientRowPDFProducer,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
    task_basis_source_members_from_mapping,
)
from src.dnn.modules.task_basis_tokenizer import TaskBasisSpectralTokenizer


class OpenTaskBasisTrainingExperiment(NamedTuple):
    configuration_file: Path
    configuration_reference: str
    configuration: Mapping[str, object]
    device: torch.device
    dtype: torch.dtype
    model: TaskBasisSpectralTokenizer
    source_members: tuple[TaskBasisSourceMember, ...]
    sources: Mapping[str, object]
    complete_coefficient_pdf_runtime: "CompleteCoefficientRowPDFRuntimeBinding"


class CompleteCoefficientRowPDFRuntimeBinding(NamedTuple):
    """One exact producer configuration and its resolved run-scoped state."""

    producer: CompleteCoefficientRowPDFProducer
    runtime: object


def open_complete_coefficient_row_pdf_runtime(
    producer: CompleteCoefficientRowPDFProducer,
    current_model: TaskBasisSpectralTokenizer,
    device: torch.device,
) -> CompleteCoefficientRowPDFRuntimeBinding:
    """Open producer runtime state once at the run or evaluation boundary."""

    match producer:
        case (
            UniformCompleteCoefficientRowPDFProducer()
            | FineToCoarseLogLinearCompleteCoefficientRowPDFProducer()
            | OpusRateTelescopeCompleteCoefficientRowPDFProducer()
        ):
            runtime = None
        case CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer():
            runtime = current_model
        case FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer(
            model_artifact,
            discovery,
        ):
            from codec.frozen_epsilon_ztc_online_runtime import (
                open_frozen_epsilon_ztc_online_runtime,
            )

            runtime = open_frozen_epsilon_ztc_online_runtime(
                model_artifact,
                discovery,
                device=device,
            )
        case unsupported:
            raise TypeError(
                "unsupported complete coefficient-row PDF runtime producer "
                f"{unsupported!r}"
            )
    return CompleteCoefficientRowPDFRuntimeBinding(producer, runtime)


def complete_coefficient_row_pdf_runtime(
    runtimes: tuple[CompleteCoefficientRowPDFRuntimeBinding, ...],
    producer: CompleteCoefficientRowPDFProducer,
) -> object:
    """Resolve runtime state by full producer-product equality."""

    match tuple(runtime for runtime in runtimes if runtime.producer == producer):
        case (CompleteCoefficientRowPDFRuntimeBinding(_, runtime),):
            return runtime
        case malformed:
            raise KeyError(
                "complete coefficient-row PDF runtime is not singular for "
                f"{producer!r}: {malformed!r}"
            )


def _bind_projection_backend(
    projection: Mapping[str, object],
    device: torch.device | str,
) -> None:
    match projection["backend"]:
        case str() as backend:
            pass
        case malformed:
            raise TypeError(f"projection backend is not a string: {malformed!r}")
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
    model = task_basis_sit_config_from_mapping(values)
    torch.manual_seed(
        literal_integer(values["initialization_seed"], "model initialization seed")
    )
    for projection in (
        values["basis_row_embedding"],
        values["basis_row_unembedding"],
        values["encoder_backbone"]["projection"],
        values["decoder_backbone"]["projection"],
    ):
        _bind_projection_backend(projection, device)
    # The pure-data source case is resolved outside the shared model.
    return TaskBasisSpectralTokenizer(
        model,
        device=device,
        dtype=dtype,
    )


def open_task_basis_training_experiment(
    configuration_path: str | Path,
    *,
    repository_root: Path,
) -> OpenTaskBasisTrainingExperiment:
    """Load, lower, and open the common task-basis training operands once."""

    configuration_file = Path(configuration_path).resolve()
    configuration = _load_configuration(configuration_file)
    match configuration:
        case {
            "model": Mapping() as model_configuration,
            "training": Mapping() as training,
            "population": {"training": Mapping()},
        }:
            pass
        case malformed:
            raise TypeError(
                f"unsupported task-basis training configuration {malformed!r}"
            )
    device = torch.device("cuda", torch.cuda.current_device())
    match model_configuration["dtype"]:
        case str() as dtype_name if dtype_name in _DTYPES:
            dtype = _DTYPES[dtype_name]
        case malformed:
            raise TypeError(f"unsupported model dtype {malformed!r}")
    model = build_task_basis_codec(
        model_configuration,
        device=device,
        dtype=dtype,
    )
    source_members = task_basis_source_members_from_mapping(configuration)
    selection, _ = task_basis_selection_for_step(training, 0)
    pdf_runtime = open_complete_coefficient_row_pdf_runtime(
        selection.complete_coefficient_pdf_producer,
        model,
        device,
    )
    sources: dict[str, object] = {}
    for member in source_members:
        match member:
            case TaskBasisSourceMember(
                name=name,
                source_case=source_case,
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
            ):
                sources[name] = open_task_basis_source(
                    source_case,
                    dataset_configuration=dataset_configuration,
                    source_configuration=source_configuration,
                    device=device,
                )
    return OpenTaskBasisTrainingExperiment(
        configuration_file=configuration_file,
        configuration_reference=str(
            configuration_file.relative_to(repository_root)
        ),
        configuration=configuration,
        device=device,
        dtype=dtype,
        model=model,
        source_members=source_members,
        sources=sources,
        complete_coefficient_pdf_runtime=pdf_runtime,
    )


__all__ = [
    "OpenTaskBasisTrainingExperiment",
    "CompleteCoefficientRowPDFRuntimeBinding",
    "build_task_basis_codec",
    "complete_coefficient_row_pdf_runtime",
    "open_complete_coefficient_row_pdf_runtime",
    "open_task_basis_training_experiment",
]
