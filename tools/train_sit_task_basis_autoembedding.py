"""Fit the production coefficient embedding/unembedding modules by themselves.

The configured source population is sampled independently per document. Each
physical microbatch groups those draws only for vectorized source analysis,
then composes every result into one heterogeneous ragged relation. The network
path is exactly ``c_in -> production embedding -> production unembedding ->
c_out``; neither transformer backbone, latent path, metadata path, nor
epsilon-ZTC network executes in this autoembedding path.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import os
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
    DTYPES,
    build_task_basis_codec,
    load_configuration,
)
from codec.task_basis_presentation import task_basis_selection_for_step
from codec.task_basis_source_operations import (
    open_task_basis_source,
    prepare_task_basis_autoencoding_microbatch,
)
from src.data.coefficient_population_preconditioning import (
    coefficient_population_sigmas,
    precondition_coefficient_values,
    restore_coefficient_values,
)
from src.data.task_basis_microbatch_sampling import (
    uniform_task_basis_microbatch_selections,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
    task_basis_source_members_from_mapping,
)
from src.dnn.modules.task_basis_operations import (
    autoembed_normalized_task_basis_row_span,
)
from tools.retention_context import require_retention_invocation


AUTOEMBEDDING_CHECKPOINT_FORMAT = (
    "sit_task_basis_production_autoembedding_v1_fp32_master_population_rms"
)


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


def _production_autoembedding_modules(model) -> torch.nn.ModuleList:
    """Expose only the four shared coefficient modules to the optimizer."""

    model.requires_grad_(False)
    modules = torch.nn.ModuleList(
        (
            model.encoder.coarsest_basis_row_embedding,
            model.encoder.refined_basis_row_embedding,
            model.decoder.coarsest_basis_row_unembedding,
            model.decoder.refined_basis_row_unembedding,
        )
    )
    modules.requires_grad_(True)
    return modules


def _production_autoembedding_state(model) -> dict[str, torch.Tensor]:
    """Retain only the actual production coefficient-module state."""

    retained = {}
    for name, value in model.state_dict().items():
        match name.split("."):
            case [
                "encoder",
                "coarsest_basis_row_embedding"
                | "refined_basis_row_embedding",
                *_,
            ] | [
                "decoder",
                "coarsest_basis_row_unembedding"
                | "refined_basis_row_unembedding",
                *_,
            ]:
                retained[name] = value.detach().cpu().clone()
            case _:
                pass
    return retained


def _save_checkpoint(
    path: Path,
    model,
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
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    with pending.open("wb") as checkpoint_stream:
        torch.save(
            {
                "format": AUTOEMBEDDING_CHECKPOINT_FORMAT,
                "model_state_scope": (
                    "production_coarsest_refined_coefficient_affine_pair"
                ),
                "model_state": _production_autoembedding_state(model),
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
            },
            checkpoint_stream,
        )
        checkpoint_stream.flush()
        os.fsync(checkpoint_stream.fileno())
    os.replace(pending, path)


def _document_scalar_counts(
    document_ids: torch.Tensor,
    valid_counts: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    return torch.zeros(
        document_count,
        dtype=torch.int64,
        device=valid_counts.device,
    ).index_add(0, document_ids, valid_counts.to(torch.int64))


def _document_squared_error_sums(
    squared_error: torch.Tensor,
    live: torch.Tensor,
    document_ids: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    row_sums = torch.where(live, squared_error, 0.0).sum(1)
    return row_sums.new_zeros(document_count).index_add(
        0,
        document_ids,
        row_sums,
    )


def _train_prepared_microbatch(
    model,
    prepared,
    gradient_accumulator: OverlappedGradientAccumulator,
    *,
    optimizer_batch_size: int,
    row_capacity: int,
) -> _MicrobatchTrainingReceipt:
    """Backpropagate the exact production affine pair over bounded row spans."""

    packet = prepared.encoder
    rows = packet.rows
    document_count = rows.document_offsets.shape[0] - 1
    scalar_counts = _document_scalar_counts(
        rows.document_ids,
        rows.valid_counts,
        document_count,
    )
    defined_documents = scalar_counts.gt(0)
    safe_scalar_counts = scalar_counts.clamp_min(1).to(torch.float32)
    normalized_document_mse = rows.values.new_zeros(
        document_count, dtype=torch.float32
    )
    task_document_mse = rows.values.new_zeros(
        document_count, dtype=torch.float32
    )
    lane_positions = torch.arange(
        rows.values.shape[1],
        device=rows.values.device,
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
        valid_counts = rows.valid_counts.index_select(0, row_positions)
        document_ids = rows.document_ids.index_select(0, row_positions)
        sigma_positions = (
            packet.content_layout.population_sigma_positions.index_select(
                0,
                row_positions,
            )
        )
        population_sigmas = coefficient_population_sigmas(
            packet.content_layout.population_sigma,
            sigma_positions,
            target_values,
        )
        normalized_target = precondition_coefficient_values(
            target_values,
            population_sigmas,
        )
        normalized_output = normalized_output_rows.values.to(torch.float32)
        task_output = restore_coefficient_values(
            normalized_output,
            population_sigmas,
        )
        live = (
            lane_positions[None, :] < valid_counts[:, None]
        ) & row_validity[:, None]
        normalized_document_sums = _document_squared_error_sums(
            (normalized_output - normalized_target).square(),
            live,
            document_ids,
            document_count,
        )
        task_document_sums = _document_squared_error_sums(
            (task_output - target_values).square(),
            live,
            document_ids,
            document_count,
        )
        normalized_document_contribution = (
            normalized_document_sums / safe_scalar_counts
        )
        task_document_contribution = task_document_sums / safe_scalar_counts
        objective = (
            normalized_document_contribution[defined_documents].sum()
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
    configuration_file = Path(configuration_path).resolve()
    configuration = load_configuration(configuration_file)
    configuration_reference = str(configuration_file.relative_to(ROOT))
    model_values = configuration["model"]
    training = configuration["training"]
    population = configuration["population"]["training"]
    shape = _training_shape(training, configuration["execution"])
    device = torch.device("cuda", torch.cuda.current_device())
    model = build_task_basis_codec(
        model_values,
        device=device,
        dtype=DTYPES[str(model_values["dtype"])],
    )
    trainable_modules = _production_autoembedding_modules(model)
    model.train()
    members = task_basis_source_members_from_mapping(configuration)
    sources = {
        member.name: open_task_basis_source(
            member.source_case,
            model_configuration=model_values,
            dataset_configuration=member.dataset_configuration,
            source_configuration=member.source_configuration,
            device=device,
        )
        for member in members
    }
    optimizer_values = training["optimizer"]
    gradient_accumulator = OverlappedGradientAccumulator(
        trainable_modules.parameters(),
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
        trainable_modules,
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
        model,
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
            selection_preparation = task_basis_selection_for_step(
                training,
                step,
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
                    members,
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
                )
                receipt = _train_prepared_microbatch(
                    model,
                    prepared_microbatch.autoencoding,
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
                "format": (
                    "sit_task_basis_production_autoembedding_telemetry_v1"
                ),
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
                    telemetry.flush()
                    os.fsync(telemetry.fileno())
                    print(json.dumps(record), flush=True)
                case _:
                    pass
            match middle_saved, elapsed >= maximum_training_seconds * 0.5:
                case False, True:
                    _save_checkpoint(
                        checkpoint_directory / "middle.pt",
                        model,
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
        model,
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
