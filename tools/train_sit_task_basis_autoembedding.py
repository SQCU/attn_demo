"""Fit the production coefficient embedding/unembedding modules by themselves.

The configured source population is sampled independently per document. Each
physical microbatch groups those draws only for vectorized source analysis,
then composes every result into one heterogeneous ragged relation. The
Torch-BF16 production embedding and unembedding parameters are composed over
their live coefficient rectangle between ``c_in`` and ``c_out``; neither
transformer backbone, latent path, metadata path, nor epsilon-ZTC network
participates in that trainable path or backward. A
configured current or frozen epsilon-ZTC PDF producer may evaluate its
full-frontier estimator under ``no_grad`` during source preparation.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
import sys
import time
from typing import NamedTuple

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.task_basis_experiment import open_task_basis_training_experiment
from codec.sit_configuration_io import LoadedConfiguration, load_configuration
from codec.repository_paths import repository_reference, repository_revision
from codec.task_basis_checkpoint_state import (
    publish_task_basis_checkpoint,
    task_basis_checkpoint_publication,
)
from codec.task_basis_autoembedding import (
    production_autoembedding_binding,
    production_autoembedding_state,
)
from codec.task_basis_presentation import task_basis_selection_for_step
from codec.task_basis_formats import (
    TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT,
    TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE,
    TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT,
)
from codec.task_basis_source_operations import (
    prepare_task_basis_autoembedding_microbatch,
)
from src.data.header import (
    TaskBasisDocumentLayoutTemplateCache,
    basis_row_layout_document_scalar_counts,
    task_basis_population_normalized_span_error,
    task_basis_task_coordinate_span_squared_error,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
)
from src.dnn.modules.task_basis_operations import (
    autoembed_normalized_task_basis_rows,
)
from tools.task_basis_training_runtime import (
    apply_fp32_training_optimizer_step_,
    bind_fp32_training_optimizer,
    draw_task_basis_training_batch,
    emit_training_telemetry,
    finalize_fp32_training_gradients_,
    middle_checkpoint_due,
    prepare_training_output_paths,
    training_batch_geometry,
    training_telemetry_record,
)


class _MicrobatchTrainingReceipt(NamedTuple):
    normalized_document_mse: torch.Tensor
    task_document_mse: torch.Tensor | None
    defined_documents: torch.Tensor


def _train_prepared_microbatch(
    model,
    packet,
    gradient_accumulator,
    *,
    optimizer_batch_size: int,
    measure_task_mse: bool,
) -> _MicrobatchTrainingReceipt:
    """Backpropagate one compact graph for a physical ragged microbatch."""

    rows = packet.rows
    scalar_counts = basis_row_layout_document_scalar_counts(
        rows.layout
    )
    defined_documents = scalar_counts.gt(0)
    safe_scalar_counts = scalar_counts.clamp_min(1).to(torch.float32)
    normalized_output_rows = autoembed_normalized_task_basis_rows(
        model,
        rows.values,
        packet.content_layout,
    )
    target_values = rows.values.to(torch.float32)
    coefficient_error = task_basis_population_normalized_span_error(
        target_values,
        normalized_output_rows.values,
        normalized_output_rows.layout,
        normalized_output_rows.layout,
    )
    normalized_document_mse = (
        coefficient_error.differentiable_normalized_squared_error
        / safe_scalar_counts
    )
    objective = normalized_document_mse[defined_documents].sum() / (
        optimizer_batch_size
    )

    gradient_accumulator.begin_microbatch(final=False)
    objective.backward()
    gradient_accumulator.accumulate()

    match measure_task_mse:
        case True:
            with torch.no_grad():
                task_document_mse = (
                    task_basis_task_coordinate_span_squared_error(
                        target_values,
                        normalized_output_rows.values.detach(),
                        normalized_output_rows.layout,
                        normalized_output_rows.layout,
                    )
                    / safe_scalar_counts
                )
        case False:
            task_document_mse = None

    return _MicrobatchTrainingReceipt(
        normalized_document_mse=normalized_document_mse.detach(),
        task_document_mse=task_document_mse,
        defined_documents=defined_documents,
    )


def _source_document_positions(
    member_names: tuple[str, ...],
    member_document_offsets: tuple[int, ...],
    member_name: str,
    device: torch.device,
) -> torch.Tensor:
    ranges = tuple(
        torch.arange(begin, limit, dtype=torch.int64, device=device)
        for name, begin, limit in zip(
            member_names,
            member_document_offsets[:-1],
            member_document_offsets[1:],
            strict=True,
        )
        if name == member_name
    )
    match ranges:
        case ():
            return torch.empty(0, dtype=torch.int64, device=device)
        case (positions,):
            return positions
        case _:
            return torch.cat(ranges)


def _source_mse_values(
    members: tuple[TaskBasisSourceMember, ...],
    sums: Mapping[str, torch.Tensor],
    counts: Mapping[str, torch.Tensor],
) -> dict[str, float | None]:
    result = {}
    for member in members:
        count = int(counts[member.name].item())
        match count:
            case 0:
                result[member.name] = None
            case _:
                result[member.name] = float(
                    (sums[member.name] / count).item()
                )
    return result


def train(loaded_configuration: LoadedConfiguration) -> Path:
    experiment = open_task_basis_training_experiment(loaded_configuration)
    configuration = experiment.configuration.values
    configuration_reference = repository_reference(
        experiment.configuration.path
    )
    model_values = configuration["model"]
    training = configuration["training"]
    population = configuration["population"]["training"]
    batch_geometry = training_batch_geometry(
        training,
        configuration["execution"],
    )
    device = experiment.device
    model = experiment.model
    autoembedding = production_autoembedding_binding(model, trainable=True)
    model.train()
    members = experiment.source_members
    sources = experiment.sources
    optimizer_values = training["optimizer"]
    training_optimizer = bind_fp32_training_optimizer(
        autoembedding.modules,
        autoembedding.modules.parameters(),
        optimizer_values,
    )
    gradient_accumulator = training_optimizer.gradient_accumulator
    optimizer = training_optimizer.optimizer
    output_paths = prepare_training_output_paths(ROOT, configuration)
    checkpoint_publication = task_basis_checkpoint_publication(
        output_paths.checkpoint_directory,
        TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT,
        TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE,
        configuration,
        configuration_reference,
        source_revision=repository_revision(),
    )
    presented_documents_by_source = {member.name: 0 for member in members}
    checkpoint_progress = {
        "step": 0,
        "training_seconds": 0.0,
        "presented_documents": 0,
        "presented_documents_by_source": presented_documents_by_source,
    }
    publish_task_basis_checkpoint(
        checkpoint_publication,
        "initial",
        production_autoembedding_state(autoembedding),
        optimizer.state_dict(),
        **checkpoint_progress,
        label="initial",
        next_document_ordinal=0,
    )

    maximum_training_seconds = float(training["maximum_training_seconds"])
    telemetry_every_steps = int(training["telemetry_every_steps"])
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    step = 0
    presented_documents = 0
    middle_saved = False
    previous_loss = None
    layout_template_cache = TaskBasisDocumentLayoutTemplateCache(
        int(
            configuration["execution"]
            ["task_basis_document_continuation"]
            ["source_preparation_document_capacity"]
        )
    )
    with output_paths.telemetry_path.open("w") as telemetry:
        while True:
            elapsed = time.perf_counter() - started
            match elapsed >= maximum_training_seconds:
                case True:
                    break
                case False:
                    pass

            torch.cuda.synchronize(device)
            update_started = time.perf_counter()
            gradient_accumulator.zero()
            normalized_mse_sum = torch.zeros(
                (), dtype=torch.float32, device=device
            )
            telemetry_due = (step + 1) % telemetry_every_steps == 0
            match telemetry_due:
                case True:
                    task_mse_sums = {
                        member.name: torch.zeros(
                            (), dtype=torch.float64, device=device
                        )
                        for member in members
                    }
                    sampled_counts = {
                        member.name: torch.zeros(
                            (), dtype=torch.int64, device=device
                        )
                        for member in members
                    }
                case False:
                    task_mse_sums = None
                    sampled_counts = None
            selection_preparation, selection_replay_seed = (
                task_basis_selection_for_step(
                    training,
                    step,
                )
            )
            training_batch = draw_task_basis_training_batch(
                population,
                tuple(member.name for member in members),
                presented_documents_by_source,
                presented_documents,
                batch_geometry,
            )
            for selections in training_batch.physical_microbatches:
                prepared_microbatch = prepare_task_basis_autoembedding_microbatch(
                    members,
                    sources,
                    model_values,
                    device,
                    selections,
                    selection_preparation,
                    selection_replay_seed,
                    layout_template_cache,
                    maximum_documents_per_source_shard=int(
                        configuration["execution"]
                        ["task_basis_document_continuation"]
                        ["source_preparation_document_capacity"]
                    ),
                    maximum_rows_per_cover=(
                        batch_geometry.physical_row_capacity
                    ),
                )
                receipt = _train_prepared_microbatch(
                    model,
                    prepared_microbatch.packet,
                    gradient_accumulator,
                    optimizer_batch_size=batch_geometry.batch_size,
                    measure_task_mse=telemetry_due,
                )
                normalized_mse_sum = (
                    normalized_mse_sum
                    + receipt.normalized_document_mse[
                        receipt.defined_documents
                    ].sum()
                )
                match (
                    receipt.task_document_mse,
                    task_mse_sums,
                    sampled_counts,
                ):
                    case (
                        torch.Tensor() as task_document_mse,
                        dict() as task_sums,
                        dict() as task_counts,
                    ):
                        for member in members:
                            source_positions = _source_document_positions(
                                prepared_microbatch.member_names,
                                prepared_microbatch.member_document_offsets,
                                member.name,
                                device,
                            )
                            source_defined = (
                                receipt.defined_documents.index_select(
                                    0,
                                    source_positions,
                                )
                            )
                            task_sums[member.name] = (
                                task_sums[member.name]
                                + task_document_mse.index_select(
                                    0,
                                    source_positions,
                                )[source_defined].sum()
                            )
                            task_counts[member.name] = (
                                task_counts[member.name]
                                + source_defined.sum(dtype=torch.int64)
                            )
                    case (None, None, None):
                        pass
                del prepared_microbatch, receipt

            found_inf = finalize_fp32_training_gradients_(
                training_optimizer
            )
            apply_fp32_training_optimizer_step_(
                training_optimizer,
                found_inf,
            )
            torch.cuda.synchronize(device)
            update_seconds = time.perf_counter() - update_started
            step += 1
            presented_documents += batch_geometry.batch_size
            for member_name, count in (
                training_batch.document_counts_by_source.items()
            ):
                presented_documents_by_source[member_name] += count
            elapsed = time.perf_counter() - started
            checkpoint_progress.update(
                step=step,
                training_seconds=elapsed,
                presented_documents=presented_documents,
            )
            match telemetry_due, task_mse_sums, sampled_counts:
                case True, dict() as task_sums, dict() as task_counts:
                    loss_value = float(
                        (
                            normalized_mse_sum / batch_geometry.batch_size
                        ).item()
                    )
                    record, previous_loss = training_telemetry_record(
                        TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT,
                        step=step,
                        training_seconds=elapsed,
                        presented_documents=presented_documents,
                        completed_documents=batch_geometry.batch_size,
                        update_seconds=update_seconds,
                        loss=loss_value,
                        previous=previous_loss,
                        mse={
                            "task_coefficient_after_c_out_by_source": (
                                _source_mse_values(
                                    members,
                                    task_sums,
                                    task_counts,
                                )
                            )
                        },
                    )
                    emit_training_telemetry(telemetry, record, echo=True)
                case _:
                    pass
            if middle_checkpoint_due(
                middle_saved,
                elapsed,
                maximum_training_seconds,
            ):
                publish_task_basis_checkpoint(
                    checkpoint_publication,
                    "middle",
                    production_autoembedding_state(
                        autoembedding
                    ),
                    optimizer.state_dict(),
                    **checkpoint_progress,
                    label="middle",
                    next_document_ordinal=presented_documents,
                )
                middle_saved = True
    checkpoint_progress["training_seconds"] = time.perf_counter() - started
    return publish_task_basis_checkpoint(
        checkpoint_publication,
        "final",
        production_autoembedding_state(autoembedding),
        optimizer.state_dict(),
        **checkpoint_progress,
        label="final",
        next_document_ordinal=presented_documents,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "configuration",
        type=Path,
        nargs="?",
        default=(
            ROOT
            / "configs/sit_joint_task_basis_production_autoembedding_10min_h200.json"
        ),
    )
    arguments = parser.parse_args()
    print(train(load_configuration(arguments.configuration)), flush=True)


match __name__:
    case "__main__":
        main()
    case _:
        pass
