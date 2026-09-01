"""Fit the production coefficient embedding/unembedding modules by themselves.

The configured source population is sampled independently per document. Each
physical microbatch groups those draws only for vectorized source analysis,
then composes every result into one heterogeneous ragged relation. The network
path is exactly ``c_in -> production embedding -> production unembedding ->
c_out``; neither transformer backbone, latent path, metadata path, nor
epsilon-ZTC network participates in that trainable path or backward. A
configured current or frozen epsilon-ZTC PDF producer may evaluate its
full-frontier estimator under ``no_grad`` during source preparation.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import sys
import time
from typing import NamedTuple

import torch
from de_fault_transformer.optimizer import FP32MasterAdamW
from de_fault_transformer.train import OverlappedGradientAccumulator


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.task_basis_experiment import (
    complete_coefficient_row_pdf_runtime,
    open_task_basis_training_experiment,
)
from codec.artifact_publication import flush_file_durable, publish_file_atomic
from codec.task_basis_presentation import task_basis_selection_for_step
from codec.task_basis_formats import (
    TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT,
    TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE,
    TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT,
)
from codec.task_basis_source_operations import (
    prepare_task_basis_autoencoding_microbatch,
)
from src.data.header import (
    basis_row_layout_document_scalar_counts,
    task_basis_population_normalized_span_error,
    uniform_task_basis_microbatch_selections,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
)
from src.dnn.modules.task_basis_operations import (
    autoembed_normalized_task_basis_row_span,
)
from tools.retention_context import require_retention_invocation


class _TrainingShape(NamedTuple):
    microbatch_size: int
    batch_size: int
    physical_cover_count: int
    row_capacity: int


class _MicrobatchTrainingReceipt(NamedTuple):
    normalized_document_mse: torch.Tensor
    task_document_mse: torch.Tensor
    defined_documents: torch.Tensor


class _LossObservation(NamedTuple):
    training_seconds: float
    loss: float


class _ProductionAutoembeddingBinding(NamedTuple):
    state_prefixes: tuple[str, ...]
    modules: torch.nn.ModuleList


def _training_shape(
    training: Mapping[str, object],
    execution: Mapping[str, object],
) -> _TrainingShape:
    microbatch_size = int(training["microbatch_size"])
    batch_size = int(training["batch_size"])
    row_capacity = int(
        execution["task_basis_document_continuation"]["physical_row_capacity"]
    )
    match (
        microbatch_size > 0,
        batch_size > 0,
        batch_size % microbatch_size,
        row_capacity > 0,
    ):
        case True, True, 0, True:
            return _TrainingShape(
                microbatch_size=microbatch_size,
                batch_size=batch_size,
                physical_cover_count=(
                    batch_size // microbatch_size
                ),
                row_capacity=row_capacity,
            )
        case malformed:
            raise ValueError(
                "autoembedding batch geometry requires positive sizes and an "
                "optimizer batch divisible by the physical microbatch: "
                f"{malformed!r}"
            )


def _production_autoembedding_binding(model) -> _ProductionAutoembeddingBinding:
    """Bind the one production affine relation used by training and retention."""

    model.requires_grad_(False)
    entries = (
        (
            "encoder.coarsest_basis_row_embedding",
            model.encoder.coarsest_basis_row_embedding,
        ),
        (
            "encoder.refined_basis_row_embedding",
            model.encoder.refined_basis_row_embedding,
        ),
        (
            "decoder.coarsest_basis_row_unembedding",
            model.decoder.coarsest_basis_row_unembedding,
        ),
        (
            "decoder.refined_basis_row_unembedding",
            model.decoder.refined_basis_row_unembedding,
        ),
    )
    modules = torch.nn.ModuleList(module for _prefix, module in entries)
    modules.requires_grad_(True)
    return _ProductionAutoembeddingBinding(
        tuple(prefix for prefix, _module in entries),
        modules,
    )


def _production_autoembedding_state(
    binding: _ProductionAutoembeddingBinding,
) -> dict[str, torch.Tensor]:
    """Retain only the actual production coefficient-module state."""

    return {
        f"{prefix}.{name}": value.detach().cpu().clone()
        for prefix, module in zip(
            binding.state_prefixes,
            binding.modules,
            strict=True,
        )
        for name, value in module.state_dict().items()
    }


def _save_checkpoint(
    path: Path,
    binding: _ProductionAutoembeddingBinding,
    optimizer: FP32MasterAdamW,
    configuration: Mapping[str, object],
    configuration_reference: str,
    source_revision: str,
    *,
    label: str,
    step: int,
    training_seconds: float,
    presented_documents: int,
    presented_documents_by_source: Mapping[str, int],
) -> None:
    envelope = {
        "format": TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT,
        "model_state_scope": TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE,
        "model_state": _production_autoembedding_state(binding),
        "optimizer_state": optimizer.state_dict(),
        "configuration": dict(configuration),
        "configuration_reference": configuration_reference,
        "source_revision": source_revision,
        "training_state": {
            "label": label,
            "step": step,
            "training_seconds": training_seconds,
            "presented_documents": presented_documents,
            "presented_documents_by_source": dict(
                presented_documents_by_source
            ),
            "next_document_ordinal": presented_documents,
        },
    }
    publish_file_atomic(
        path,
        lambda checkpoint_stream: torch.save(
            envelope,
            checkpoint_stream,
        ),
    )


def _train_prepared_microbatch(
    model,
    packet,
    gradient_accumulator: OverlappedGradientAccumulator,
    *,
    optimizer_batch_size: int,
    row_capacity: int,
) -> _MicrobatchTrainingReceipt:
    """Backpropagate the exact production affine pair over bounded row spans."""

    rows = packet.rows
    document_count = rows.layout.document_offsets.shape[0] - 1
    scalar_counts = basis_row_layout_document_scalar_counts(
        rows.layout
    )
    defined_documents = scalar_counts.gt(0)
    safe_scalar_counts = scalar_counts.clamp_min(1).to(torch.float32)
    normalized_document_mse = rows.values.new_zeros(
        document_count, dtype=torch.float32
    )
    task_document_mse = rows.values.new_zeros(
        document_count, dtype=torch.float32
    )
    row_count = rows.values.shape[0]
    for row_start in range(0, row_count, row_capacity):
        row_stop = min(row_count, row_start + row_capacity)
        # fixed-capacity span: the tail repeats the final row so kernel
        # shapes never depend on the data; validity masks the repeats out
        # of every loss and metric reduction below
        row_positions = torch.arange(
            row_start,
            row_start + row_capacity,
            dtype=torch.int64,
            device=rows.values.device,
        ).clamp_(max=row_count - 1)
        row_validity = torch.arange(
            row_capacity,
            device=rows.values.device,
        ).lt(row_stop - row_start)
        normalized_output_rows = autoembed_normalized_task_basis_row_span(
            model,
            packet,
            row_positions,
        )
        target_values = rows.values.index_select(0, row_positions).to(
            torch.float32
        )
        coefficient_error = task_basis_population_normalized_span_error(
            target_values,
            *normalized_output_rows,
            packet.content_layout,
            row_validity,
        )
        normalized_document_contribution = (
            coefficient_error.normalized_squared_error / safe_scalar_counts
        )
        task_document_contribution = (
            coefficient_error.task_squared_error / safe_scalar_counts
        )
        objective = (
            (
                coefficient_error.differentiable_normalized_squared_error
                / safe_scalar_counts
            )[defined_documents].sum()
            / optimizer_batch_size
        )
        gradient_accumulator.begin_microbatch(final=False)
        objective.backward()
        gradient_accumulator.accumulate()
        normalized_document_mse = (
            normalized_document_mse
            + normalized_document_contribution.detach()
        )
        task_document_mse = (
            task_document_mse
            + task_document_contribution.detach()
        )

    return _MicrobatchTrainingReceipt(
        normalized_document_mse=normalized_document_mse,
        task_document_mse=task_document_mse,
        defined_documents=defined_documents,
    )


def _source_document_positions(
    document_member_names: tuple[str, ...],
    member_name: str,
    device: torch.device,
) -> torch.Tensor:
    positions = []
    for position, name in enumerate(document_member_names):
        match name == member_name:
            case True:
                positions.append(position)
            case False:
                pass
    return torch.tensor(tuple(positions), dtype=torch.int64, device=device)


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


def _loss_derivative(
    previous: _LossObservation | None,
    current: _LossObservation,
) -> float | None:
    match previous:
        case None:
            return 0.0
        case _LossObservation(
            training_seconds=previous_seconds,
            loss=previous_loss,
        ):
            return (current.loss - previous_loss) / max(
                current.training_seconds - previous_seconds,
                1.0e-12,
            )


def train(configuration_path: str | Path) -> Path:
    retention = require_retention_invocation()
    experiment = open_task_basis_training_experiment(
        configuration_path,
        repository_root=ROOT,
    )
    configuration_file = experiment.configuration_file
    configuration_reference = experiment.configuration_reference
    configuration = experiment.configuration
    model_values = configuration["model"]
    training = configuration["training"]
    population = configuration["population"]["training"]
    shape = _training_shape(training, configuration["execution"])
    device = experiment.device
    model = experiment.model
    autoembedding = _production_autoembedding_binding(model)
    model.train()
    members = experiment.source_members
    sources = experiment.sources
    optimizer_values = training["optimizer"]
    gradient_accumulator = OverlappedGradientAccumulator(
        autoembedding.modules.parameters(),
        world_size=1,
        reduction_dtype=torch.float32,
        overlap_final_backward=False,
        bucket_bytes=(
            int(optimizer_values["fp32_gradient_bucket_megabytes"])
            * 1024
            * 1024
        ),
    )
    optimizer = FP32MasterAdamW(
        autoembedding.modules,
        gradient_accumulator.gradients(),
        lr=float(optimizer_values["learning_rate"]),
        betas=tuple(float(value) for value in optimizer_values["betas"]),
        eps=float(optimizer_values["epsilon"]),
        weight_decay=float(optimizer_values["weight_decay"]),
    )
    checkpoint_directory = ROOT / str(configuration["checkpoint"]["directory"])
    telemetry_path = ROOT / str(configuration["telemetry"]["path"])
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    presented_documents_by_source = {member.name: 0 for member in members}
    _save_checkpoint(
        checkpoint_directory / "initial.pt",
        autoembedding,
        optimizer,
        configuration,
        configuration_reference,
        retention.source_revision,
        label="initial",
        step=0,
        training_seconds=0.0,
        presented_documents=0,
        presented_documents_by_source=presented_documents_by_source,
    )

    maximum_training_seconds = float(training["maximum_training_seconds"])
    telemetry_every_steps = int(training["telemetry_every_steps"])
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    step = 0
    presented_documents = 0
    middle_saved = False
    previous_loss = None
    with telemetry_path.open("w") as telemetry:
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
            task_mse_sums = {
                member.name: torch.zeros(
                    (), dtype=torch.float32, device=device
                )
                for member in members
            }
            sampled_counts = {
                member.name: torch.zeros(
                    (), dtype=torch.int64, device=device
                )
                for member in members
            }
            selection_preparation, selection_replay_seed = (
                task_basis_selection_for_step(
                    training,
                    step,
                )
            )
            for physical_microbatch_ordinal in range(
                shape.physical_cover_count
            ):
                first_document_ordinal = (
                    presented_documents
                    + physical_microbatch_ordinal * shape.microbatch_size
                )
                selections = uniform_task_basis_microbatch_selections(
                    population,
                    tuple(member.name for member in members),
                    presented_documents_by_source,
                    first_document_ordinal,
                    shape.microbatch_size,
                )
                for selection in selections:
                    presented_documents_by_source[
                        selection.member_name
                    ] += 1
                prepared_microbatch = prepare_task_basis_autoencoding_microbatch(
                    members,
                    sources,
                    model_values,
                    device,
                    selections,
                    selection_preparation,
                    selection_replay_seed,
                    complete_coefficient_row_pdf_runtime(
                        (experiment.complete_coefficient_pdf_runtime,),
                        selection_preparation.complete_coefficient_pdf_producer,
                    ),
                    maximum_rows_per_cover=shape.row_capacity,
                )
                receipt = _train_prepared_microbatch(
                    model,
                    prepared_microbatch.packed.encoder,
                    gradient_accumulator,
                    optimizer_batch_size=shape.batch_size,
                    row_capacity=shape.row_capacity,
                )
                normalized_mse_sum = (
                    normalized_mse_sum
                    + receipt.normalized_document_mse[
                        receipt.defined_documents
                    ].sum()
                )
                for member in members:
                    source_positions = _source_document_positions(
                        prepared_microbatch.document_member_names,
                        member.name,
                        device,
                    )
                    source_defined = (
                        receipt.defined_documents.index_select(
                            0,
                            source_positions,
                        )
                    )
                    task_mse_sums[member.name] = (
                        task_mse_sums[member.name]
                        + receipt.task_document_mse.index_select(
                            0,
                            source_positions,
                        )[source_defined].sum()
                    )
                    sampled_counts[member.name] = (
                        sampled_counts[member.name]
                        + source_defined.sum(dtype=torch.int64)
                    )
                del prepared_microbatch, receipt

            gradient_accumulator.finish()
            gradient_norm, gradient_finite = (
                gradient_accumulator.norm_and_finiteness()
            )
            gradient_scale = torch.where(
                gradient_finite,
                (
                    gradient_norm.new_tensor(
                        float(optimizer_values["maximum_gradient_norm"])
                    )
                    / gradient_norm.clamp_min(1.0e-12)
                ).clamp_max(1.0),
                torch.ones_like(gradient_norm),
            )
            torch._foreach_mul_(
                gradient_accumulator.gradients(),
                gradient_scale,
            )
            optimizer.step(found_inf=(~gradient_finite).to(torch.int32))
            torch.cuda.synchronize(device)
            update_seconds = time.perf_counter() - update_started
            step += 1
            presented_documents += shape.batch_size
            elapsed = time.perf_counter() - started
            loss_value = float(
                (normalized_mse_sum / shape.batch_size).item()
            )
            loss_observation = _LossObservation(elapsed, loss_value)
            record = {
                "format": TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT,
                "step": step,
                "presented_documents": presented_documents,
                "training_seconds": elapsed,
                "documents_per_second": shape.batch_size
                / max(update_seconds, 1.0e-12),
                "loss": loss_value,
                "d_loss_d_second": _loss_derivative(
                    previous_loss,
                    loss_observation,
                ),
                "mse": {
                    "task_coefficient_after_c_out_by_source": (
                        _source_mse_values(
                            members,
                            task_mse_sums,
                            sampled_counts,
                        )
                    )
                },
            }
            previous_loss = loss_observation
            match step % telemetry_every_steps:
                case 0:
                    telemetry.write(json.dumps(record) + "\n")
                    flush_file_durable(telemetry)
                    print(json.dumps(record), flush=True)
                case _:
                    pass
            match middle_saved, elapsed >= maximum_training_seconds * 0.5:
                case False, True:
                    _save_checkpoint(
                        checkpoint_directory / "middle.pt",
                        autoembedding,
                        optimizer,
                        configuration,
                        configuration_reference,
                        retention.source_revision,
                        label="middle",
                        step=step,
                        training_seconds=elapsed,
                        presented_documents=presented_documents,
                        presented_documents_by_source=(
                            presented_documents_by_source
                        ),
                    )
                    middle_saved = True
                case _:
                    pass
    final_path = checkpoint_directory / "final.pt"
    _save_checkpoint(
        final_path,
        autoembedding,
        optimizer,
        configuration,
        configuration_reference,
        retention.source_revision,
        label="final",
        step=step,
        training_seconds=time.perf_counter() - started,
        presented_documents=presented_documents,
        presented_documents_by_source=presented_documents_by_source,
    )
    return final_path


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
    print(train(arguments.configuration), flush=True)


match __name__:
    case "__main__":
        main()
    case _:
        pass
