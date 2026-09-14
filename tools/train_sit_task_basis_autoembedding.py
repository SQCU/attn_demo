"""Fit the production coefficient embedding/unembedding modules by themselves.

The configured source population is sampled independently per document. Each
physical microbatch groups those draws only for vectorized source analysis,
then composes every result into one heterogeneous ragged relation. The
Torch-BF16 production embedding and unembedding parameters are composed over
their live coefficient rectangle between ``c_in`` and ``c_out``; neither
transformer backbone, latent path, metadata path, nor epsilon-ZTC network
participates in that trainable path or backward. A
configured current or frozen epsilon-ZTC PDF policy may evaluate its packed
present-edge field under ``no_grad`` during source preparation.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.task_basis_experiment import (
    open_task_basis_training_experiment,
    resolve_pdf_runtime,
)
from codec.sit_configuration_io import LoadedConfiguration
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
    plan_covers,
    prepare_task_basis_autoembedding_microbatch,
)
from src.data.header import (
    TaskBasisDocumentLayoutTemplateCache,
    coefficient_row_document_scalar_counts,
    task_basis_population_normalized_span_error,
)
from src.dnn.modules.task_basis_operations import (
    execute_task_basis_autoembedding,
)
from tools.task_basis_training_runtime import (
    apply_fp32_training_optimizer_step_,
    bind_fp32_training_optimizer,
    draw_task_basis_training_batch,
    emit_training_telemetry,
    finalize_fp32_training_gradients_,
    middle_checkpoint_due,
    prepare_training_output_paths,
    telemetry_due,
    training_batch_geometry,
    training_telemetry_record,
)


def _train_prepared_microbatch(
    model,
    packet,
    *,
    optimizer_batch_size: int,
) -> torch.Tensor:
    """Backpropagate one compact graph for a physical ragged microbatch."""

    execution = execute_task_basis_autoembedding(
        model,
        packet,
    )
    scalar_counts = coefficient_row_document_scalar_counts(
        packet.valid_counts,
        packet.document_ids,
        packet.document_offsets.shape[0] - 1,
    )
    coefficient_error = task_basis_population_normalized_span_error(
        execution,
    )
    safe_scalar_counts = scalar_counts.to(torch.float32)
    normalized_document_mse = (
        coefficient_error.differentiable_normalized_squared_error
        / safe_scalar_counts
    )
    objective = normalized_document_mse.sum() / optimizer_batch_size

    objective.backward()

    return normalized_document_mse.detach()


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
    with task_basis_checkpoint_publication(
        output_paths.checkpoint_directory,
        TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT,
        TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE,
        configuration,
        configuration_reference,
        source_revision=repository_revision(),
    ) as checkpoint_publication:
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
        observation_started = started
        step = 0
        presented_documents = 0
        observation_presented_documents = 0
        middle_saved = False
        previous_loss = None
        last_telemetry_step = None
        elapsed = 0.0
        layout_template_cache = TaskBasisDocumentLayoutTemplateCache(
            int(
                configuration["execution"]
                ["task_basis_document_continuation"]
                ["layout_template_capacity"]
            )
        )
        with output_paths.telemetry_path.open("w") as telemetry:
            while True:
                match elapsed >= maximum_training_seconds:
                    case True:
                        break
                    case False:
                        pass

                gradient_accumulator.zero()
                normalized_mse_sum = torch.zeros(
                    (), dtype=torch.float32, device=device
                )
                selection, selection_replay_seed = (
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
                value_acquisition_byte_capacity = int(
                    configuration["execution"]
                    ["task_basis_document_continuation"]
                    ["value_acquisition_byte_capacity"]
                )
                cover_plans = plan_covers(
                    members,
                    sources,
                    model_values,
                    device,
                    training_batch.physical_microbatches,
                    layout_template_cache,
                    value_acquisition_byte_capacity,
                )
                document_counts_by_source = (
                    training_batch.document_counts_by_source
                )
                del training_batch
                pdf_runtime = resolve_pdf_runtime(
                    (experiment.pdf_runtime,),
                    selection.pdf,
                )
                for cover_plan in cover_plans:
                    prepared_microbatch = prepare_task_basis_autoembedding_microbatch(
                        cover_plan,
                        device,
                        selection,
                        selection_replay_seed,
                        pdf_runtime,
                        value_acquisition_byte_capacity=value_acquisition_byte_capacity,
                        maximum_rows_per_cover=(
                            batch_geometry.physical_row_capacity
                        ),
                    )
                    normalized_document_mse = _train_prepared_microbatch(
                        model,
                        prepared_microbatch.packet,
                        optimizer_batch_size=batch_geometry.batch_size,
                    )
                    normalized_mse_sum = (
                        normalized_mse_sum
                        + normalized_document_mse.sum()
                    )
                    del prepared_microbatch, normalized_document_mse

                del cover_plan, cover_plans
                found_inf = finalize_fp32_training_gradients_(
                    training_optimizer
                )
                apply_fp32_training_optimizer_step_(
                    training_optimizer,
                    found_inf,
                )
                step += 1
                presented_documents += batch_geometry.batch_size
                for member_name, count in (
                    document_counts_by_source.items()
                ):
                    presented_documents_by_source[member_name] += count
                elapsed = time.perf_counter() - started
                checkpoint_progress.update(
                    step=step,
                    training_seconds=elapsed,
                    presented_documents=presented_documents,
                )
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
                    elapsed = time.perf_counter() - started
                publish_telemetry = telemetry_due(
                    step,
                    telemetry_every_steps,
                    elapsed >= maximum_training_seconds,
                    last_telemetry_step,
                )
                match publish_telemetry:
                    case True:
                        torch.cuda.synchronize(device)
                        observed = time.perf_counter()
                        elapsed = observed - started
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
                            completed_documents=(
                                presented_documents
                                - observation_presented_documents
                            ),
                            update_seconds=(
                                observed - observation_started
                            ),
                            loss=loss_value,
                            previous=previous_loss,
                        )
                        emit_training_telemetry(telemetry, record, echo=True)
                        observation_started = observed
                        observation_presented_documents = presented_documents
                        last_telemetry_step = step
                    case False:
                        pass
                checkpoint_progress["training_seconds"] = elapsed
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
