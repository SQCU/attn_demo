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

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.task_basis_experiment import open_task_basis_training_experiment
from codec.sit_configuration_io import LoadedConfiguration
from codec.repository_paths import repository_reference, repository_revision
from codec.task_basis_autoembedding import (
    production_autoembedding_binding,
    production_autoembedding_state,
)
from codec.task_basis_formats import (
    TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT,
    TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE,
    TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT,
)
from codec.task_basis_source_operations import (
    prepare_task_basis_autoembedding_microbatch,
)
from src.data.header import (
    task_basis_population_normalized_document_error,
)
from src.dnn.modules.task_basis_operations import (
    execute_task_basis_autoembedding,
)
from tools.task_basis_training_runtime import (
    bind_fp32_training_optimizer,
    run_task_basis_training_loop,
    training_batch_geometry,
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
    coefficient_error = task_basis_population_normalized_document_error(
        execution,
    )
    normalized_document_mse = (
        coefficient_error.differentiable_normalized_mean_squared_error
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
    training = configuration["training"]
    batch_geometry = training_batch_geometry(
        training,
        configuration["execution"],
    )
    device = experiment.device
    model = experiment.model
    autoembedding = production_autoembedding_binding(model, trainable=True)
    model.train()
    training_optimizer = bind_fp32_training_optimizer(
        autoembedding.modules,
        autoembedding.modules.parameters(),
        training["optimizer"],
    )

    def run_covers(
        cover_plans,
        selection,
        selection_replay_seed,
        pdf_runtime,
        value_acquisition_byte_capacity,
    ) -> torch.Tensor:
        normalized_mse_sum = torch.zeros((), dtype=torch.float32, device=device)
        for cover_plan in cover_plans:
            prepared_microbatch = prepare_task_basis_autoembedding_microbatch(
                cover_plan,
                device,
                selection,
                selection_replay_seed,
                pdf_runtime,
                value_acquisition_byte_capacity=value_acquisition_byte_capacity,
                maximum_rows_per_cover=batch_geometry.physical_row_capacity,
            )
            normalized_document_mse = _train_prepared_microbatch(
                model,
                prepared_microbatch.packet,
                optimizer_batch_size=batch_geometry.batch_size,
            )
            normalized_mse_sum = normalized_mse_sum + normalized_document_mse.sum()
            del prepared_microbatch, normalized_document_mse
        return normalized_mse_sum

    return run_task_basis_training_loop(
        ROOT,
        experiment,
        configuration_reference,
        batch_geometry,
        training_optimizer,
        checkpoint_format=TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT,
        model_state_scope=TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE,
        telemetry_record_format=TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT,
        telemetry_echo=True,
        sync_after_step=False,
        source_revision=repository_revision(),
        state_dict_fn=lambda: production_autoembedding_state(autoembedding),
        checkpoint_fields_fn=lambda label, presented, _updates_by_source: {
            "label": label,
            "next_document_ordinal": presented,
        },
        run_covers_fn=run_covers,
        loss_value_fn=lambda normalized_mse_sum: float(
            (normalized_mse_sum / batch_geometry.batch_size).item()
        ),
    )
