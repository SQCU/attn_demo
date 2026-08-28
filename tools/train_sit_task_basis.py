"""Train the shared SiT on a source-selected literal task basis."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
import os
import time
from pathlib import Path
import sys
from typing import NamedTuple

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.task_basis_experiment import (
    DTYPES,
    build_task_basis_codec,
    load_configuration,
)
from codec.task_basis_training_contract import (
    task_basis_training_contract,
    task_basis_training_contract_sha256,
)
from codec.task_basis_evaluation import (
    TaskMetricRelationArrivalQueue,
    TaskMetricRelationArrivalQueueStatistics,
    TaskMetricRelationHostReceipt,
    TaskMetricTableHostReceipt,
    append_exhaustive_task_basis_cover_metric_receipts,
    retain_task_basis_cover_metric_receipt,
    task_basis_cover_metric_receipt,
)
from codec.task_basis_formats import TASK_BASIS_CHECKPOINT_FORMAT
from codec.task_basis_presentation import task_basis_policy_for_step
from codec.task_basis_source_operations import (
    open_task_basis_source,
    prepare_task_basis_microbatch_cover,
    retain_task_basis_microbatch_document,
    task_basis_source_metrics,
    conditioned_task_basis_metric_relation,
)
from src.data.task_basis_cover_execution import (
    TaskBasisCoverOutput,
    TaskBasisCoverReceiptRelation,
    accumulate_task_basis_cover_receipt_relation,
    allocate_task_basis_cover_receipt_relation,
    materialize_exhaustive_task_basis_cover_rows,
    task_basis_cover_contribution_population_normalized_coefficient_mse,
    task_basis_cover_contribution_population_normalized_selected_autoembedding_mse,
)
from src.data.task_basis_cover_schedule import (
    uniform_task_basis_microbatch,
)
from src.data.epsilon_ztc_estimator_relation import (
    epsilon_ztc_document_counts,
)
from src.data.task_basis_source_case import (
    task_basis_source_member_by_name,
    task_basis_source_members_from_mapping,
)
from src.data.task_metric_relation import (
    BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES,
    TaskMetricRelation,
    TaskMetricTable,
    concatenate_task_metric_relations,
    task_metric_table,
)
from src.dnn.modules.task_basis_operations import (
    autoencode_task_basis,
    autoembed_normalized_task_basis_rows,
)
from tools.retention_context import require_retention_invocation


def _save_checkpoint(
    path: Path,
    model,
    optimizer,
    configuration,
    configuration_reference: str,
    *,
    step: int,
    training_seconds: float,
    presented_documents: int,
    presented_documents_by_source: Mapping[str, int],
    optimizer_updates_with_source_by_source: Mapping[str, int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    training_contract = task_basis_training_contract(configuration)
    pending = path.with_name(f".{path.name}.pending")
    with pending.open("wb") as checkpoint_stream:
        torch.save(
            {
                "format": TASK_BASIS_CHECKPOINT_FORMAT,
                "model_state_scope": "complete_task_basis_autoencoder",
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "configuration": dict(configuration),
                "configuration_reference": configuration_reference,
                "training_contract": training_contract,
                "training_contract_sha256": (
                    task_basis_training_contract_sha256(training_contract)
                ),
                "training_state": {
                    "step": step,
                    "training_seconds": training_seconds,
                    "presented_documents": presented_documents,
                    "presented_documents_by_source": dict(
                        presented_documents_by_source
                    ),
                    "optimizer_updates_with_source_by_source": dict(
                        optimizer_updates_with_source_by_source
                    ),
                    "next_microbatch_ordinal": presented_documents,
                },
            },
            checkpoint_stream,
        )
        checkpoint_stream.flush()
        os.fsync(checkpoint_stream.fileno())
    os.replace(pending, path)


def _optimizer_parameter_groups(model, optimizer_values):
    """Apply the configured short-run rate to the graph-field codebooks."""

    base_parameters = []
    header_rvq_parameters = []
    for name, parameter in model.named_parameters():
        match name.split("."):
            case [
                "encoder",
                "intrinsic_sparsity_rvq" | "realized_sparsity_rvq",
                "codebook",
                *_,
            ]:
                header_rvq_parameters.append(parameter)
            case _:
                base_parameters.append(parameter)
    learning_rate = float(optimizer_values["learning_rate"])
    return (
        {
            "params": base_parameters,
            "lr": learning_rate,
            "lr_multiplier": 1.0,
        },
        {
            "params": header_rvq_parameters,
            "lr": learning_rate
            * float(optimizer_values["header_rvq_learning_rate_multiplier"]),
            "lr_multiplier": float(
                optimizer_values["header_rvq_learning_rate_multiplier"]
            ),
        },
    )


def _update_learning_rate(optimizer, optimizer_values, step: int) -> float:
    """Apply the accepted finite one-cycle schedule to every rate group."""

    maximum = float(optimizer_values["learning_rate"])
    total = int(optimizer_values["onecycle_total_updates"])
    warmup_fraction = float(optimizer_values["onecycle_pct_start"])
    initial = maximum / float(optimizer_values["onecycle_div_factor"])
    final = initial / float(optimizer_values["onecycle_final_div_factor"])
    coordinate = min(max(step / max(total, 1), 0.0), 1.0)
    match coordinate < warmup_fraction:
        case True:
            progress = coordinate / max(warmup_fraction, 1.0e-12)
            learning_rate = initial + 0.5 * (maximum - initial) * (
                1.0 - math.cos(math.pi * progress)
            )
        case False:
            progress = min(
                (coordinate - warmup_fraction)
                / max(1.0 - warmup_fraction, 1.0e-12),
                1.0,
            )
            learning_rate = final + 0.5 * (maximum - final) * (
                1.0 + math.cos(math.pi * progress)
            )
    for group in optimizer.param_groups:
        group["lr"] = learning_rate * float(group["lr_multiplier"])
    return learning_rate


def _uniform_microbatch_selections(
    population,
    source_members,
    presented_documents_by_source,
    first_microbatch_ordinal: int,
    microbatch_count: int,
):
    """Draw an order-independent uniform source for each microbatch."""

    sampled_counts = dict(presented_documents_by_source)
    selections = []
    for local_ordinal in range(microbatch_count):
        selection = uniform_task_basis_microbatch(
            population,
            source_members,
            sampled_counts,
            first_microbatch_ordinal + local_ordinal,
        )
        selections.append(selection)
        sampled_counts[selection.member_name] += 1
    return tuple(selections)


class _CoverTrainingResult(NamedTuple):
    output: TaskBasisCoverOutput
    metric_receipt: object
    coefficient_normalized_mse: torch.Tensor
    selected_autoembedding_normalized_squared_error: torch.Tensor
    selected_autoembedding_matched_row_counts: torch.Tensor
    selected_autoembedding_matched_scalar_counts: torch.Tensor
    requested_row_capacity: torch.Tensor
    achieved_row_high_water: torch.Tensor


class _PendingDocumentSweep(NamedTuple):
    microbatch_ordinal: int
    member_name: str
    source_identity: int
    source_case: object
    full_prepared: object
    cover_count: int
    output_receipts: TaskBasisCoverReceiptRelation | None
    metric_receipts: tuple[object, ...]
    coefficient_parts: tuple[torch.Tensor, ...]
    autoembedding_squared_error_parts: tuple[torch.Tensor, ...]
    autoembedding_matched_row_count_parts: tuple[torch.Tensor, ...]
    autoembedding_matched_scalar_count_parts: tuple[torch.Tensor, ...]
    requested_row_capacities: tuple[torch.Tensor, ...]
    achieved_row_high_water: tuple[torch.Tensor, ...]


class _DocumentSweepResult(NamedTuple):
    microbatch_ordinal: int
    member_name: str
    source_identity: int
    cover_count: int
    complete_row_count: torch.Tensor
    conditioning_row_count: torch.Tensor
    conditioning_scalar_count: torch.Tensor
    shared_policy_row_budget: torch.Tensor
    relation: TaskMetricRelation
    selected_autoembedding_normalized_mse: torch.Tensor
    selected_autoembedding_matched_row_count: torch.Tensor
    selected_autoembedding_matched_scalar_count: torch.Tensor
    requested_row_capacities: tuple[torch.Tensor, ...]
    achieved_row_high_water: tuple[torch.Tensor, ...]


class _MemberSweepResult(NamedTuple):
    member_name: str
    microbatch_ordinals: tuple[int, ...]
    source_identities: tuple[int, ...]
    cover_counts: tuple[int, ...]
    complete_row_counts: tuple[torch.Tensor, ...]
    conditioning_row_counts: tuple[torch.Tensor, ...]
    conditioning_scalar_counts: tuple[torch.Tensor, ...]
    shared_policy_row_budgets: tuple[torch.Tensor, ...]
    relation: TaskMetricRelation
    selected_autoembedding_normalized_mse: torch.Tensor
    selected_autoembedding_matched_row_counts: torch.Tensor
    selected_autoembedding_matched_scalar_counts: torch.Tensor
    requested_row_capacities: tuple[tuple[torch.Tensor, ...], ...]
    achieved_row_high_water: tuple[tuple[torch.Tensor, ...], ...]


class _LogicalTrainingUpdate(NamedTuple):
    objective: torch.Tensor
    member_relations: tuple[TaskMetricRelation, ...]
    member_loss_coordinate_tables: tuple[TaskMetricTable, ...]
    member_sweeps: tuple[_MemberSweepResult, ...]
    physical_model_call_count: int
    preparation_seconds: float


class _TrainingTelemetryMemberLayout(NamedTuple):
    name: str
    task_table_count: int
    retained_population_tables: tuple[str, ...]
    cover_counts: tuple[int, ...]


class _TrainingTelemetryPublication(NamedTuple):
    relation: TaskMetricRelation
    member_layouts: tuple[_TrainingTelemetryMemberLayout, ...]


class _TrainingTelemetryEnvelope(NamedTuple):
    record: dict[str, object]
    member_layouts: tuple[_TrainingTelemetryMemberLayout, ...]
    publication_backpressure_wait_count: int
    publication_backpressure_wait_seconds: float
    publication_seconds: float


class _TrainingTelemetryMemberReceipt(NamedTuple):
    layout: _TrainingTelemetryMemberLayout
    relation: TaskMetricRelationHostReceipt
    loss_coordinates: TaskMetricTableHostReceipt
    cover_execution: TaskMetricTableHostReceipt
    policy_response: TaskMetricTableHostReceipt


class _TrainingTelemetryWriteState(NamedTuple):
    pending: tuple[_TrainingTelemetryEnvelope, ...]
    terminal_record: dict[str, object] | None
    last_written_step: int | None


def _epsilon_ztc_cover_objective(
    training_relation,
    full_counts: tuple[object, ...],
) -> torch.Tensor:
    """Reduce owned-edge partitions against exact full-document counts."""

    columns = training_relation.metric_columns
    candidate_counts = columns[:, 9]
    rate_counts = columns[:, 10]
    candidate_denominators = torch.cat(
        tuple(counts.candidate_counts for counts in full_counts)
    ).to(columns.dtype)
    rate_denominators = torch.cat(
        tuple(counts.rate_observation_counts for counts in full_counts)
    ).to(columns.dtype)
    field_numerators = (
        columns[:, 0] + columns[:, 2] + columns[:, 3]
    ) * candidate_counts
    rate_numerators = columns[:, 4] * rate_counts
    field = torch.where(
        candidate_denominators > 0,
        field_numerators / candidate_denominators.clamp_min(1),
        torch.zeros_like(field_numerators),
    )
    rate = torch.where(
        rate_denominators > 0,
        rate_numerators / rate_denominators.clamp_min(1),
        torch.zeros_like(rate_numerators),
    )
    return (field + rate).sum()


def _metadata_rvq_owned_objective(metadata, packet) -> torch.Tensor:
    """Sum geometry estimation and exact owned graph-field fit terms."""

    ownership = packet.cover_ownership
    cover_counts = ownership.cover_counts.to(torch.float32)
    geometry_fractions = (
        ownership.metadata_owned_document_offsets.diff().to(torch.float32)
        / ownership.original_complete_metadata_counts.clamp_min(1).to(
            torch.float32
        )
    )
    geometry_estimator_weight = (cover_counts * geometry_fractions).mean()
    tiny = torch.finfo(torch.float32).tiny
    geometry_fit = (
        metadata.geometry_rvq_fit_contribution
        / geometry_estimator_weight.clamp_min(tiny)
        * geometry_estimator_weight.gt(0).to(torch.float32)
    )
    return (
        geometry_fit * geometry_fractions.sum()
        + metadata.graph_field_rvq_owned_fit_contribution
    )


def _microbatch_cover_training_round(
    model,
    prepared,
    gradient_accumulation_microbatch_count: int,
    coefficient_value_weight: float,
    coefficient_autoembedding_weight: float,
    realized_support_weight: float,
    intrinsic_sparsity_field_weight: float,
    epsilon_ztc_estimator_weight: float,
    metadata_rvq_weight: float,
) -> tuple[torch.Tensor, _CoverTrainingResult]:
    """Backpropagate one cover of one sampled ragged microbatch."""

    autoencoding = autoencode_task_basis(model, prepared.encoder)
    normalized_autoembedding = autoembed_normalized_task_basis_rows(
        model,
        prepared.encoder,
    )
    reconstruction = autoencoding.decoder.rows
    normalized_reconstruction = autoencoding.decoder.normalized_rows
    coefficient_part = (
        task_basis_cover_contribution_population_normalized_coefficient_mse(
            prepared.cover_targets.covered_complete_rows,
            normalized_reconstruction,
            prepared.encoder.complete_layout,
            prepared.cover_targets.selection,
        )
        / prepared.cover_targets.selection.cover_counts.to(torch.float32)
    )
    selected_autoembedding_contribution = (
        task_basis_cover_contribution_population_normalized_selected_autoembedding_mse(
            prepared.cover_targets.covered_complete_rows,
            normalized_autoembedding,
            prepared.encoder.complete_layout,
            prepared.cover_targets.selection,
        )
    )
    selected_autoembedding_part = (
        selected_autoembedding_contribution.normalized_objective_contribution
        / prepared.cover_targets.selection.cover_counts.to(torch.float32)
    )
    metadata = autoencoding.encoder.metadata_tokens
    cover_counts = prepared.encoder.cover_ownership.cover_counts.to(
        torch.float32
    )
    intrinsic_loss, realized_loss = (
        metadata.sparsity_metric_columns[:, :2]
        / cover_counts[:, None]
    ).sum(0).unbind(0)
    full_epsilon_ztc_counts = (
        epsilon_ztc_document_counts(prepared.full_prepared.encoder),
    )
    epsilon_ztc_objective = _epsilon_ztc_cover_objective(
        autoencoding.encoder.epsilon_ztc.training,
        full_epsilon_ztc_counts,
    )
    metadata_rvq_objective = _metadata_rvq_owned_objective(
        metadata,
        prepared.encoder,
    )
    objective = (
        coefficient_value_weight * coefficient_part.sum()
        + coefficient_autoembedding_weight
        * selected_autoembedding_part.sum()
        + realized_support_weight * realized_loss
        + intrinsic_sparsity_field_weight * intrinsic_loss
        + epsilon_ztc_estimator_weight * epsilon_ztc_objective
        + metadata_rvq_weight * metadata_rvq_objective
    )
    scaled_objective = objective / float(
        gradient_accumulation_microbatch_count
    )
    metric_receipt = task_basis_cover_metric_receipt(
        prepared.encoder,
        autoencoding.encoder,
        autoencoding.decoder.rows,
        autoencoding.decoder.metadata.geometry,
    )
    scaled_objective.backward()
    ownership = prepared.encoder.cover_ownership
    return scaled_objective.detach(), _CoverTrainingResult(
        output=TaskBasisCoverOutput(
            selection=prepared.cover_targets.selection,
            rows=reconstruction._replace(values=reconstruction.values.detach()),
        ),
        metric_receipt=retain_task_basis_cover_metric_receipt(metric_receipt),
        coefficient_normalized_mse=coefficient_part.detach(),
        selected_autoembedding_normalized_squared_error=(
            selected_autoembedding_contribution
            .matched_normalized_squared_error.detach()
        ),
        selected_autoembedding_matched_row_counts=(
            selected_autoembedding_contribution.matched_row_counts.detach()
        ),
        selected_autoembedding_matched_scalar_counts=(
            selected_autoembedding_contribution.matched_scalar_counts.detach()
        ),
        requested_row_capacity=(
            ownership.requested_row_capacities[0].detach()
        ),
        achieved_row_high_water=(
            ownership.achieved_row_high_water[0].detach()
        ),
    )


def _initialize_pending_document_sweep(
    document,
    microbatch_ordinal: int,
) -> _PendingDocumentSweep:
    return _PendingDocumentSweep(
        microbatch_ordinal=microbatch_ordinal,
        member_name=document.member_name,
        source_identity=document.source_identity,
        source_case=document.source_case,
        full_prepared=document.prepared,
        cover_count=document.cover_count,
        output_receipts=None,
        metric_receipts=(),
        coefficient_parts=(),
        autoembedding_squared_error_parts=(),
        autoembedding_matched_row_count_parts=(),
        autoembedding_matched_scalar_count_parts=(),
        requested_row_capacities=(),
        achieved_row_high_water=(),
    )


def _append_document_cover_result(
    pending: _PendingDocumentSweep,
    result: _CoverTrainingResult,
) -> _PendingDocumentSweep:
    match pending.output_receipts:
        case None:
            output_receipts = allocate_task_basis_cover_receipt_relation(
                result.output,
                pending.full_prepared.encoder.complete_layout,
            )
        case TaskBasisCoverReceiptRelation() as output_receipts:
            pass
    accumulate_task_basis_cover_receipt_relation(
        output_receipts,
        result.output,
    )
    return pending._replace(
        output_receipts=output_receipts,
        metric_receipts=pending.metric_receipts + (result.metric_receipt,),
        coefficient_parts=(
            pending.coefficient_parts + (result.coefficient_normalized_mse,)
        ),
        autoembedding_squared_error_parts=(
            pending.autoembedding_squared_error_parts
            + (result.selected_autoembedding_normalized_squared_error,)
        ),
        autoembedding_matched_row_count_parts=(
            pending.autoembedding_matched_row_count_parts
            + (result.selected_autoembedding_matched_row_counts,)
        ),
        autoembedding_matched_scalar_count_parts=(
            pending.autoembedding_matched_scalar_count_parts
            + (result.selected_autoembedding_matched_scalar_counts,)
        ),
        requested_row_capacities=(
            pending.requested_row_capacities
            + (result.requested_row_capacity,)
        ),
        achieved_row_high_water=(
            pending.achieved_row_high_water
            + (result.achieved_row_high_water,)
        ),
    )


def _finalize_document_sweep(
    pending: _PendingDocumentSweep,
) -> _DocumentSweepResult:
    complete_layout = pending.full_prepared.encoder.complete_layout
    match pending.output_receipts:
        case TaskBasisCoverReceiptRelation() as receipts:
            pass
        case None:
            raise ValueError("an exhaustive cover sweep has no receipts")
    complete_rows = materialize_exhaustive_task_basis_cover_rows(
        receipts,
        complete_layout,
    )
    measured = append_exhaustive_task_basis_cover_metric_receipts(
        conditioned_task_basis_metric_relation(
            pending.source_case,
            pending.full_prepared,
            complete_rows,
        ),
        pending.metric_receipts,
    )
    coefficient_normalized_mse = torch.stack(
        pending.coefficient_parts
    ).sum(0)
    measured_tables = []
    for table in measured.tables:
        match table.name:
            case "document":
                normalized_position = table.metric_names.index(
                    "population_normalized_total_coefficient_mse"
                )
                columns = table.metric_columns.clone()
                columns[:, normalized_position] = (
                    coefficient_normalized_mse.to(columns.dtype)
                )
                measured_tables.append(
                    table._replace(
                        metric_columns=columns,
                    )
                )
            case _:
                measured_tables.append(table)
    measured = measured._replace(tables=tuple(measured_tables))
    retained_tables = []
    for table in measured.tables:
        match table.name in measured.retained_population_tables:
            case True:
                retained_tables.append(table)
            case False:
                pass
    relation = TaskMetricRelation(
        basis_name=measured.basis_name,
        retained_population_tables=measured.retained_population_tables,
        tables=tuple(retained_tables),
    )
    target = pending.full_prepared.target
    conditioning_row_count = target.rows.document_offsets.diff()[0].detach()
    conditioning_scalar_count = target.rows.valid_counts.sum().detach()
    shared_policy_row_budget = pending.full_prepared.policy_row_budgets[
        0
    ].detach()
    autoembedding_squared_error = torch.stack(
        pending.autoembedding_squared_error_parts
    ).sum(0)
    autoembedding_matched_row_count = torch.stack(
        pending.autoembedding_matched_row_count_parts
    ).sum(0)
    autoembedding_matched_scalar_count = torch.stack(
        pending.autoembedding_matched_scalar_count_parts
    ).sum(0)
    selected_autoembedding_normalized_mse = torch.where(
        autoembedding_matched_scalar_count.gt(0),
        autoembedding_squared_error
        / autoembedding_matched_scalar_count.clamp_min(1).to(
            autoembedding_squared_error.dtype
        ),
        autoembedding_squared_error.new_full(
            autoembedding_squared_error.shape,
            torch.nan,
        ),
    )
    result = _DocumentSweepResult(
        microbatch_ordinal=pending.microbatch_ordinal,
        member_name=pending.member_name,
        source_identity=pending.source_identity,
        cover_count=pending.cover_count,
        complete_row_count=(
            complete_layout.document_offsets.diff()[0].detach()
        ),
        conditioning_row_count=conditioning_row_count,
        conditioning_scalar_count=conditioning_scalar_count,
        shared_policy_row_budget=shared_policy_row_budget,
        relation=relation,
        selected_autoembedding_normalized_mse=(
            selected_autoembedding_normalized_mse
        ),
        selected_autoembedding_matched_row_count=(
            autoembedding_matched_row_count
        ),
        selected_autoembedding_matched_scalar_count=(
            autoembedding_matched_scalar_count
        ),
        requested_row_capacities=(pending.requested_row_capacities),
        achieved_row_high_water=(pending.achieved_row_high_water),
    )
    del complete_rows, receipts, measured, pending, complete_layout, target
    return result


def _document_sweeps_for_member(
    documents: tuple[_DocumentSweepResult, ...],
    member_name: str,
) -> tuple[_DocumentSweepResult, ...]:
    selected = []
    for document in documents:
        match document.member_name == member_name:
            case True:
                selected.append(document)
            case False:
                pass
    return tuple(selected)


def _aggregate_member_sweeps(
    source_members,
    documents: tuple[_DocumentSweepResult, ...],
) -> tuple[_MemberSweepResult, ...]:
    sweeps = []
    for member in source_members:
        member_documents = _document_sweeps_for_member(
            documents,
            member.name,
        )
        match member_documents:
            case ():
                pass
            case _:
                sweeps.append(
                    _MemberSweepResult(
                        member_name=member.name,
                        microbatch_ordinals=tuple(
                            document.microbatch_ordinal
                            for document in member_documents
                        ),
                        source_identities=tuple(
                            document.source_identity
                            for document in member_documents
                        ),
                        cover_counts=tuple(
                            document.cover_count
                            for document in member_documents
                        ),
                        complete_row_counts=tuple(
                            document.complete_row_count
                            for document in member_documents
                        ),
                        conditioning_row_counts=tuple(
                            document.conditioning_row_count
                            for document in member_documents
                        ),
                        conditioning_scalar_counts=tuple(
                            document.conditioning_scalar_count
                            for document in member_documents
                        ),
                        shared_policy_row_budgets=tuple(
                            document.shared_policy_row_budget
                            for document in member_documents
                        ),
                        relation=concatenate_task_metric_relations(
                            tuple(
                                document.relation
                                for document in member_documents
                            )
                        ),
                        selected_autoembedding_normalized_mse=torch.cat(
                            tuple(
                                document.selected_autoembedding_normalized_mse
                                for document in member_documents
                            )
                        ),
                        selected_autoembedding_matched_row_counts=torch.cat(
                            tuple(
                                document.selected_autoembedding_matched_row_count
                                for document in member_documents
                            )
                        ),
                        selected_autoembedding_matched_scalar_counts=torch.cat(
                            tuple(
                                document.selected_autoembedding_matched_scalar_count
                                for document in member_documents
                            )
                        ),
                        requested_row_capacities=tuple(
                            document.requested_row_capacities
                            for document in member_documents
                        ),
                        achieved_row_high_water=tuple(
                            document.achieved_row_high_water
                            for document in member_documents
                        ),
                    )
                )
    return tuple(sweeps)


def _member_loss_coordinate_tables(
    sweeps: tuple[_MemberSweepResult, ...],
) -> tuple[TaskMetricTable, ...]:
    tables = []
    for sweep in sweeps:
        row_counts = sweep.selected_autoembedding_matched_row_counts.to(
            torch.float64
        )
        scalar_counts = sweep.selected_autoembedding_matched_scalar_counts.to(
            torch.float64
        )
        autoembedding_mse = sweep.selected_autoembedding_normalized_mse.to(
            torch.float64
        )
        reported_autoembedding_mse = torch.where(
            scalar_counts.gt(0),
            autoembedding_mse,
            autoembedding_mse.new_full(
                autoembedding_mse.shape,
                torch.nan,
            ),
        )
        tables.append(
            TaskMetricTable(
                name=f"{sweep.member_name}.autoembedding_loss_coordinates",
                axis_names=("source_identity",),
                axis_coordinates=(
                    sweep.selected_autoembedding_normalized_mse.new_tensor(
                        sweep.source_identities,
                        dtype=torch.int64,
                    )[:, None]
                ),
                metric_names=(
                    "selected_autoembedding_matched_coefficient_rows",
                    "selected_autoembedding_matched_coefficient_scalars",
                    "selected_autoembedding_population_normalized_coefficient_mse",
                ),
                metric_columns=torch.stack(
                    (
                        row_counts,
                        scalar_counts,
                        reported_autoembedding_mse,
                    ),
                    dim=1,
                ),
            )
        )
    return tuple(tables)


def _gradient_accumulation_update(
    model,
    source_members,
    sources,
    model_values,
    device,
    microbatch_selections,
    policy,
    physical_cover_row_capacity: int,
    coefficient_value_weight: float,
    coefficient_autoembedding_weight: float,
    realized_support_weight: float,
    intrinsic_sparsity_field_weight: float,
    epsilon_ztc_estimator_weight: float,
    metadata_rvq_weight: float,
) -> _LogicalTrainingUpdate:
    """Accumulate independently sampled ragged source microbatches."""

    preparation_seconds = 0.0
    objective_parts = []
    document_sweeps = []
    physical_model_call_count = 0
    microbatch_count = len(microbatch_selections)
    for selection in microbatch_selections:
        source_member = task_basis_source_member_by_name(
            source_members,
            selection.member_name,
        )
        preparation_started = time.perf_counter()
        document = retain_task_basis_microbatch_document(
            source_member,
            sources[source_member.name],
            model_values,
            device,
            selection.source_identity,
            policy,
            physical_cover_row_capacity,
        )
        preparation_seconds += time.perf_counter() - preparation_started
        pending = _initialize_pending_document_sweep(
            document,
            selection.microbatch_ordinal,
        )
        for cover_ordinal in range(document.cover_count):
            preparation_started = time.perf_counter()
            prepared_cover = prepare_task_basis_microbatch_cover(
                document,
                cover_ordinal,
                physical_cover_row_capacity,
            )
            preparation_seconds += time.perf_counter() - preparation_started
            objective_part, cover_result = _microbatch_cover_training_round(
                model,
                prepared_cover,
                microbatch_count,
                coefficient_value_weight,
                coefficient_autoembedding_weight,
                realized_support_weight,
                intrinsic_sparsity_field_weight,
                epsilon_ztc_estimator_weight,
                metadata_rvq_weight,
            )
            objective_parts.append(objective_part)
            pending = _append_document_cover_result(pending, cover_result)
            del prepared_cover, cover_result
            physical_model_call_count += 1
        document_sweeps.append(_finalize_document_sweep(pending))
        del document, pending
    member_sweeps = _aggregate_member_sweeps(
        source_members,
        tuple(document_sweeps),
    )
    return _LogicalTrainingUpdate(
        objective=torch.stack(tuple(objective_parts)).sum(),
        member_relations=tuple(
            sweep.relation for sweep in member_sweeps
        ),
        member_loss_coordinate_tables=_member_loss_coordinate_tables(
            member_sweeps
        ),
        member_sweeps=member_sweeps,
        physical_model_call_count=physical_model_call_count,
        preparation_seconds=preparation_seconds,
    )


def _training_cover_execution_table(
    member_name: str,
    sweep: _MemberSweepResult,
) -> TaskMetricTable:
    requested = torch.stack(
        tuple(
            value
            for document_values in sweep.requested_row_capacities
            for value in document_values
        )
    ).to(torch.int64)
    achieved = torch.stack(
        tuple(
            value
            for document_values in sweep.achieved_row_high_water
            for value in document_values
        )
    ).to(torch.int64)
    complete = torch.stack(sweep.complete_row_counts).to(torch.int64)
    cover_counts = requested.new_tensor(sweep.cover_counts)
    document_ordinals = torch.repeat_interleave(
        torch.arange(
            cover_counts.shape[0],
            dtype=torch.int64,
            device=requested.device,
        ),
        cover_counts,
    )
    cover_ordinals = torch.cat(
        tuple(
            torch.arange(
                cover_count,
                dtype=torch.int64,
                device=requested.device,
            )
            for cover_count in sweep.cover_counts
        )
    )
    return TaskMetricTable(
        name=f"{member_name}.training_cover_execution",
        axis_names=(
            "logical_document_ordinal",
            "cover_ordinal",
            "requested_physical_row_capacity",
            "achieved_physical_row_high_water",
            "complete_document_row_count",
        ),
        axis_coordinates=torch.stack(
            (
                document_ordinals,
                cover_ordinals,
                requested,
                achieved,
                torch.repeat_interleave(complete, cover_counts),
            ),
            dim=1,
        ),
        metric_names=(),
        metric_columns=torch.empty(
            (requested.shape[0], 0),
            dtype=torch.float64,
            device=requested.device,
        ),
    )


def _training_policy_response_table(
    member_name: str,
    sweep: _MemberSweepResult,
) -> TaskMetricTable:
    """Retain same-document shared-policy budgets beside realized rows."""

    conditioning = torch.stack(sweep.conditioning_row_counts).to(torch.float64)
    budget = torch.stack(sweep.shared_policy_row_budgets).to(torch.float64)
    return TaskMetricTable(
        name=f"{member_name}.training_policy_response",
        axis_names=("source_identity",),
        axis_coordinates=conditioning.new_tensor(
            sweep.source_identities,
            dtype=torch.int64,
        )[:, None],
        metric_names=(
            "conditioning_selected_coefficient_rows",
            "shared_policy_row_budget",
            "shared_policy_row_budget_slack",
            "shared_policy_row_budget_violation",
        ),
        metric_columns=torch.stack(
            (
                conditioning,
                budget,
                budget - conditioning,
                (conditioning - budget).clamp_min(0.0),
            ),
            dim=1,
        ),
    )


def _training_telemetry_publication(
    logical_update: _LogicalTrainingUpdate,
    gradient_norm: torch.Tensor,
) -> _TrainingTelemetryPublication:
    tables = []
    retained_population_tables = []
    member_layouts = []
    for relation, loss_coordinates, sweep in (
        zip(
            logical_update.member_relations,
            logical_update.member_loss_coordinate_tables,
            logical_update.member_sweeps,
            strict=True,
        )
    ):
        cover_execution = _training_cover_execution_table(
            sweep.member_name,
            sweep,
        )
        policy_response = _training_policy_response_table(
            sweep.member_name,
            sweep,
        )
        tables.extend(relation.tables)
        tables.append(loss_coordinates)
        tables.append(cover_execution)
        tables.append(policy_response)
        retained_population_tables.append(loss_coordinates.name)
        retained_population_tables.append(cover_execution.name)
        retained_population_tables.append(policy_response.name)
        member_layouts.append(
            _TrainingTelemetryMemberLayout(
                name=sweep.member_name,
                task_table_count=len(relation.tables),
                retained_population_tables=(
                    relation.retained_population_tables
                ),
                cover_counts=sweep.cover_counts,
            )
        )
    optimizer_update = TaskMetricTable(
        name="optimizer_update",
        axis_names=("optimizer_update",),
        axis_coordinates=torch.zeros(
            (1, 1),
            dtype=torch.int64,
            device=logical_update.objective.device,
        ),
        metric_names=("objective", "gradient_norm"),
        metric_columns=torch.stack(
            (
                logical_update.objective.detach().to(torch.float64),
                gradient_norm.detach().to(torch.float64),
            )
        )[None, :],
    )
    tables.append(optimizer_update)
    retained_population_tables.append(optimizer_update.name)
    return _TrainingTelemetryPublication(
        relation=TaskMetricRelation(
            basis_name="joint_task_basis_training_telemetry",
            retained_population_tables=tuple(retained_population_tables),
            tables=tuple(tables),
        ),
        member_layouts=tuple(member_layouts),
    )


def _training_telemetry_member_receipts(
    receipt: TaskMetricRelationHostReceipt,
    layouts: tuple[_TrainingTelemetryMemberLayout, ...],
) -> tuple[
    tuple[_TrainingTelemetryMemberReceipt, ...],
    TaskMetricTableHostReceipt,
]:
    remaining = receipt.tables
    members = []
    for layout in layouts:
        relation_tables = remaining[: layout.task_table_count]
        loss_coordinates = remaining[layout.task_table_count]
        cover_execution = remaining[layout.task_table_count + 1]
        policy_response = remaining[layout.task_table_count + 2]
        remaining = remaining[layout.task_table_count + 3 :]
        members.append(
            _TrainingTelemetryMemberReceipt(
                layout=layout,
                relation=TaskMetricRelationHostReceipt(
                    basis_name=receipt.basis_name,
                    retained_population_tables=(
                        layout.retained_population_tables
                    ),
                    tables=relation_tables,
                ),
                loss_coordinates=loss_coordinates,
                cover_execution=cover_execution,
                policy_response=policy_response,
            )
        )
    return tuple(members), remaining[0]


def _column_distribution(
    tables: tuple[TaskMetricTableHostReceipt, ...],
    metric_name: str,
) -> dict[str, float | int]:
    metric_positions = tuple(
        table.metric_names.index(metric_name) for table in tables
    )
    finite_count = sum(
        int(table.finite_counts[position])
        for table, position in zip(tables, metric_positions, strict=True)
    )
    undefined_count = sum(
        int(table.undefined_counts[position])
        for table, position in zip(tables, metric_positions, strict=True)
    )
    finite_sum = sum(
        float(table.finite_sums[position])
        for table, position in zip(tables, metric_positions, strict=True)
    )
    finite_square_sum = sum(
        float(table.finite_square_sums[position])
        for table, position in zip(tables, metric_positions, strict=True)
    )
    match finite_count:
        case 0:
            mean = math.nan
            variance = math.nan
        case _:
            mean = finite_sum / finite_count
            variance = max(
                finite_square_sum / finite_count - mean * mean,
                0.0,
            )
    return {
        "finite_count": finite_count,
        "undefined_count": undefined_count,
        "mean": mean,
        "variance": variance,
    }


def _column_distributions(
    tables: tuple[TaskMetricTableHostReceipt, ...],
) -> dict[str, object]:
    return _selected_column_distributions(tables, tables[0].metric_names)


def _selected_column_distributions(
    tables: tuple[TaskMetricTableHostReceipt, ...],
    metric_names: tuple[str, ...],
) -> dict[str, object]:
    return {
        name: _column_distribution(tables, name) for name in metric_names
    }


def _retained_table_distributions(
    relation: TaskMetricRelationHostReceipt,
) -> dict[str, object]:
    retained = {}
    for table in relation.tables:
        match table.name in relation.retained_population_tables:
            case True:
                retained[table.name] = _column_distributions((table,))
            case False:
                pass
    return retained


def _ragged_cover_execution_values(
    table: TaskMetricTableHostReceipt,
    cover_counts: tuple[int, ...],
    coordinate_position: int,
) -> list[list[int]]:
    values = table.axis_coordinates[:, coordinate_position]
    return [
        values[
            sum(cover_counts[:document_ordinal])
            : sum(cover_counts[: document_ordinal + 1])
        ].tolist()
        for document_ordinal, _cover_count in enumerate(cover_counts)
    ]


def _document_cover_execution_values(
    table: TaskMetricTableHostReceipt,
    cover_counts: tuple[int, ...],
    coordinate_position: int,
) -> list[int]:
    values = table.axis_coordinates[:, coordinate_position]
    return [
        int(values[sum(cover_counts[:document_ordinal])])
        for document_ordinal, _cover_count in enumerate(cover_counts)
    ]


def _telemetry_envelope(
    step,
    presented,
    training_seconds,
    policy,
    logical_update,
    source_members,
    learning_rate,
    update_seconds,
    source_data_relations,
    presented_documents_by_source,
    optimizer_updates_with_source_by_source,
    member_layouts,
    publication_before: TaskMetricRelationArrivalQueueStatistics,
    publication_after: TaskMetricRelationArrivalQueueStatistics,
    publication_seconds: float,
) -> _TrainingTelemetryEnvelope:
    source_receipts = []
    for sweep in logical_update.member_sweeps:
        source_receipts.append(
            {
                "name": sweep.member_name,
                "microbatch_ordinals": list(sweep.microbatch_ordinals),
                "source_identities": list(sweep.source_identities),
                "metadata_header_execution": (
                    "complete_header_repeated_per_physical_cover"
                ),
                "logical_source_preparation": (
                    "once_per_uniformly_sampled_ragged_microbatch"
                ),
                "cover_counts": list(sweep.cover_counts),
                "full_document_receipts": "exactly_once",
            }
        )
    preparation_seconds = logical_update.preparation_seconds
    return _TrainingTelemetryEnvelope(
        record={
            "step": step,
            "training_seconds": training_seconds,
            "presented_documents": presented,
            "training_objective_semantics": (
                "population_normalized_coefficient_and_autoembedding_error_"
                "before_c_out_with_exhaustive_owned_cover_reduction"
            ),
            "coefficient_task_metric_semantics": (
                "raw_task_coefficient_units_after_population_c_out"
            ),
            "complete_document_metric_materialization": (
                "exactly_once_full_document_receipts_before_optimizer_step"
            ),
            "logical_update": {
                "declared_member_count": len(source_members),
                "full_document_count": sum(
                    len(sweep.source_identities)
                    for sweep in logical_update.member_sweeps
                ),
                "gradient_accumulation_microbatch_count": sum(
                    len(sweep.source_identities)
                    for sweep in logical_update.member_sweeps
                ),
                "physical_cover_execution_count": sum(
                    sum(sweep.cover_counts)
                    for sweep in logical_update.member_sweeps
                ),
                "physical_model_call_count": (
                    logical_update.physical_model_call_count
                ),
                "physical_forward_semantics": (
                    "one_sampled_ragged_document_exhausted_before_next_microbatch"
                ),
                "optimizer_step_count": 1,
                "shared_policy_count": 1,
            },
            "complete_document_task_metric_names": list(
                BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES
            ),
            "source_members": source_receipts,
            "presented_documents_by_source": dict(
                presented_documents_by_source
            ),
            "optimizer_updates_with_source_by_source": dict(
                optimizer_updates_with_source_by_source
            ),
            "policy": policy.name,
            "critical_epsilon": policy.critical_epsilon,
            "child_logit_tail_mass": policy.child_logit_tail_mass,
            "learning_rate": learning_rate,
            "preparation_seconds": preparation_seconds,
            "epsilon_ztc_execution_cost": {
                "wallclock_semantics": (
                    "inclusive_shared_model_update_with_required_censored_pass"
                ),
                "inclusive_model_update_seconds": max(
                    update_seconds - preparation_seconds,
                    0.0,
                ),
            },
            "source_data_relations": source_data_relations,
        },
        member_layouts=member_layouts,
        publication_backpressure_wait_count=(
            publication_after.backpressure_wait_count
            - publication_before.backpressure_wait_count
        ),
        publication_backpressure_wait_seconds=(
            publication_after.backpressure_wait_seconds
            - publication_before.backpressure_wait_seconds
        ),
        publication_seconds=publication_seconds,
    )


def _telemetry_record(
    envelope: _TrainingTelemetryEnvelope,
    receipt: TaskMetricRelationHostReceipt,
    transport: TaskMetricRelationArrivalQueueStatistics,
) -> dict[str, object]:
    members, optimizer_update = _training_telemetry_member_receipts(
        receipt,
        envelope.member_layouts,
    )
    document_tables = tuple(
        task_metric_table(member.relation, "document") for member in members
    )
    sequence_rate_tables = tuple(
        task_metric_table(member.relation, "sequence_rate")
        for member in members
    )
    objective = float(optimizer_update.metric_columns[0, 0])
    gradient_norm = float(optimizer_update.metric_columns[0, 1])
    source_receipts = [
        source_receipt
        | {
            "requested_physical_row_capacities": (
                _ragged_cover_execution_values(
                    member.cover_execution,
                    member.layout.cover_counts,
                    2,
                )
            ),
            "achieved_physical_row_high_water": (
                _ragged_cover_execution_values(
                    member.cover_execution,
                    member.layout.cover_counts,
                    3,
                )
            ),
            "complete_row_counts": _document_cover_execution_values(
                member.cover_execution,
                member.layout.cover_counts,
                4,
            ),
            "selected_autoembedding_matched_coefficient_rows": (
                member.loss_coordinates.metric_columns[:, 0]
                .to(torch.int64)
                .tolist()
            ),
            "selected_autoembedding_matched_coefficient_scalars": (
                member.loss_coordinates.metric_columns[:, 1]
                .to(torch.int64)
                .tolist()
            ),
            "policy_response": {
                "source_identities": (
                    member.policy_response.axis_coordinates[:, 0]
                    .to(torch.int64)
                    .tolist()
                ),
                **{
                    metric_name: (
                        member.policy_response.metric_columns[
                            :, metric_position
                        ]
                        .to(torch.int64)
                        .tolist()
                    )
                    for metric_position, metric_name in enumerate(
                        member.policy_response.metric_names
                    )
                },
            },
        }
        for source_receipt, member in zip(
            envelope.record["source_members"],
            members,
            strict=True,
        )
    ]
    return envelope.record | {
        "source_members": source_receipts,
        "objective": objective,
        "gradient_norm": gradient_norm,
        "task_columns": _selected_column_distributions(
            document_tables,
            BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES,
        ),
        "task_columns_by_source": {
            member.layout.name: _column_distributions((table,))
            for member, table in zip(members, document_tables, strict=True)
        },
        "coefficient_autoembedding_loss_coordinate_columns": _column_distributions(
            tuple(member.loss_coordinates for member in members)
        ),
        "coefficient_autoembedding_loss_coordinate_columns_by_source": {
            member.layout.name: _column_distributions(
                (member.loss_coordinates,)
            )
            for member in members
        },
        "sequence_rate_columns": _column_distributions(sequence_rate_tables),
        "sequence_rate_columns_by_source": {
            member.layout.name: _column_distributions((table,))
            for member, table in zip(
                members,
                sequence_rate_tables,
                strict=True,
            )
        },
        "policy_response_columns_by_source": {
            member.layout.name: _column_distributions(
                (member.policy_response,)
            )
            for member in members
        },
        "retained_task_tables_by_source": {
            member.layout.name: _retained_table_distributions(member.relation)
            for member in members
        },
        "metric_arrival_transport": {
            "transport": "paired_int64_float64_cuda_double_buffered_arrival",
            "maximum_live_arrivals": 2,
            "task_population_rows_retained": False,
            "exact_cover_execution_axes_retained": True,
            "publication_seconds": envelope.publication_seconds,
            "publication_backpressure_wait_count": (
                envelope.publication_backpressure_wait_count
            ),
            "publication_backpressure_wait_seconds": (
                envelope.publication_backpressure_wait_seconds
            ),
            "cumulative_publication_count": transport.publication_count,
            "cumulative_backpressure_wait_count": (
                transport.backpressure_wait_count
            ),
            "cumulative_backpressure_wait_seconds": (
                transport.backpressure_wait_seconds
            ),
            "cumulative_terminal_drain_count": (
                transport.terminal_drain_count
            ),
            "cumulative_terminal_drain_seconds": (
                transport.terminal_drain_seconds
            ),
            "pending_arrival_count": transport.pending_arrival_count,
        },
        "numerically_finite": math.isfinite(objective),
    }


def _write_ready_training_telemetry(
    telemetry,
    telemetry_every_steps: int,
    state: _TrainingTelemetryWriteState,
    receipts: tuple[TaskMetricRelationHostReceipt, ...],
    transport: TaskMetricRelationArrivalQueueStatistics,
) -> _TrainingTelemetryWriteState:
    pending = list(state.pending)
    terminal_record = state.terminal_record
    last_written_step = state.last_written_step
    for receipt in receipts:
        envelope = pending.pop(0)
        record = _telemetry_record(envelope, receipt, transport)
        terminal_record = record
        match record["step"] % telemetry_every_steps:
            case 0:
                telemetry.write(json.dumps(record) + "\n")
                telemetry.flush()
                last_written_step = record["step"]
            case _:
                pass
    return _TrainingTelemetryWriteState(
        pending=tuple(pending),
        terminal_record=terminal_record,
        last_written_step=last_written_step,
    )


def _source_data_relation(before, after, update_seconds):
    cumulative_names = (
        "range_count",
        "range_retry_count",
        "bytes_received",
        "range_wait_seconds",
        "range_cpu_seconds",
        "donor_range_count",
        "donor_range_retry_count",
        "donor_bytes_received",
        "donor_range_wait_seconds",
        "donor_range_cpu_seconds",
    )
    match before, after:
        case (
            {
                "reachable_replica_count": _,
                "desired_replica_count": _,
                "donor_reachable_replica_count": _,
                "donor_desired_replica_count": _,
                "range_count": _,
                "range_retry_count": _,
                "bytes_received": _,
                "range_wait_seconds": _,
                "range_cpu_seconds": _,
                "donor_range_count": _,
                "donor_range_retry_count": _,
                "donor_bytes_received": _,
                "donor_range_wait_seconds": _,
                "donor_range_cpu_seconds": _,
                **before_remaining,
            } as before_values,
            {
                "reachable_replica_count": _,
                "desired_replica_count": _,
                "donor_reachable_replica_count": _,
                "donor_desired_replica_count": _,
                "range_count": _,
                "range_retry_count": _,
                "bytes_received": _,
                "range_wait_seconds": _,
                "range_cpu_seconds": _,
                "donor_range_count": _,
                "donor_range_retry_count": _,
                "donor_bytes_received": _,
                "donor_range_wait_seconds": _,
                "donor_range_cpu_seconds": _,
                **after_remaining,
            } as after_values,
        ):
            match tuple(before_remaining), tuple(after_remaining):
                case (), ():
                    pass
                case malformed:
                    raise TypeError(
                        "source data metric schema contains undeclared keys "
                        f"{malformed!r}"
                    )
            elapsed_floor = max(
                update_seconds,
                torch.finfo(torch.float32).tiny,
            )
            return {
                "reachable_replica_count": int(
                    after_values["reachable_replica_count"]
                ),
                "desired_replica_count": int(
                    after_values["desired_replica_count"]
                ),
                "donor_reachable_replica_count": int(
                    after_values["donor_reachable_replica_count"]
                ),
                "donor_desired_replica_count": int(
                    after_values["donor_desired_replica_count"]
                ),
                "update_seconds": update_seconds,
                **{
                    name: float(after_values[name])
                    - float(before_values[name])
                    for name in cumulative_names
                },
                "dataset_wait_fraction": (
                    float(after_values["range_wait_seconds"])
                    - float(before_values["range_wait_seconds"])
                )
                / elapsed_floor,
                "donor_dataset_wait_fraction": (
                    float(after_values["donor_range_wait_seconds"])
                    - float(before_values["donor_range_wait_seconds"])
                )
                / elapsed_floor,
            }
        case (Mapping() as before_values, Mapping() as after_values):
            match tuple(before_values), tuple(after_values):
                case (), ():
                    return {
                        "reachable_replica_count": 0,
                        "desired_replica_count": 0,
                        "donor_reachable_replica_count": 0,
                        "donor_desired_replica_count": 0,
                        "update_seconds": update_seconds,
                        **{name: 0.0 for name in cumulative_names},
                        "dataset_wait_fraction": 0.0,
                        "donor_dataset_wait_fraction": 0.0,
                    }
                case malformed:
                    raise TypeError(
                        f"unsupported source data metric pair {malformed!r}"
                    )
        case malformed:
            raise TypeError(f"unsupported source data relation {malformed!r}")


def train(configuration_path: str | Path) -> Path:
    require_retention_invocation()
    configuration_file = Path(configuration_path).resolve()
    configuration = load_configuration(configuration_file)
    configuration_reference = str(configuration_file.relative_to(ROOT))
    model_values = configuration["model"]
    training = configuration["training"]
    training_population = configuration["population"]["training"]
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = DTYPES[str(model_values["dtype"])]
    model = build_task_basis_codec(model_values, device=device, dtype=dtype)
    source_members = task_basis_source_members_from_mapping(configuration)
    sources = {
        member.name: open_task_basis_source(
            member.source_case,
            model_configuration=model_values,
            dataset_configuration=member.dataset_configuration,
            source_configuration=member.source_configuration,
            device=device,
        )
        for member in source_members
    }
    cover_execution = configuration["execution"]["task_basis_covers"]
    match cover_execution["backbone_activation_recomputation"]:
        case True:
            model.encoder.backbone.enable_layer_recomputation_()
            model.decoder.backbone.enable_layer_recomputation_()
        case False:
            pass
    optimizer_values = training["optimizer"]
    coefficient_value_weight = float(
        model_values["task_basis_loss"]["coefficient_value"]
    )
    coefficient_autoembedding_weight = float(
        model_values["task_basis_loss"]["coefficient_autoembedding"]
    )
    realized_support_weight = float(
        model_values["task_basis_loss"]["realized_support"]
    )
    intrinsic_sparsity_field_weight = float(
        model_values["task_basis_loss"]["intrinsic_sparsity_field"]
    )
    metadata_rvq_weight = float(
        model_values["task_basis_loss"]["metadata_rvq"]
    )
    epsilon_ztc_estimator_weight = float(
        model_values["task_basis_loss"]["epsilon_ztc_estimator"]
    )
    optimizer = torch.optim.AdamW(
        _optimizer_parameter_groups(model, optimizer_values),
        betas=tuple(float(value) for value in optimizer_values["betas"]),
        eps=float(optimizer_values["epsilon"]),
        weight_decay=float(optimizer_values["weight_decay"]),
    )
    maximum_seconds = float(training["maximum_training_seconds"])
    telemetry_every_steps = int(training["telemetry_every_steps"])
    physical_cover_row_capacity = int(
        cover_execution["physical_row_capacity"]
    )
    gradient_accumulation_microbatch_count = int(
        training_population["microbatches_per_optimizer_update"]
    )
    checkpoint_directory = ROOT / str(configuration["checkpoint"]["directory"])
    telemetry_path = ROOT / str(configuration["telemetry"]["path"])
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    step = 0
    presented = 0
    presented_documents_by_source = {
        member.name: 0 for member in source_members
    }
    optimizer_updates_with_source_by_source = {
        member.name: 0 for member in source_members
    }
    saved_middle = False
    metric_arrivals = TaskMetricRelationArrivalQueue(device)
    telemetry_state = _TrainingTelemetryWriteState(
        pending=(),
        terminal_record=None,
        last_written_step=None,
    )
    _save_checkpoint(
        checkpoint_directory / "initial.pt",
        model,
        optimizer,
        configuration,
        configuration_reference,
        step=0,
        training_seconds=0.0,
        presented_documents=0,
        presented_documents_by_source=presented_documents_by_source,
        optimizer_updates_with_source_by_source=(
            optimizer_updates_with_source_by_source
        ),
    )
    with telemetry_path.open("w") as telemetry:
        while True:
            elapsed = time.perf_counter() - started
            match elapsed >= maximum_seconds:
                case True:
                    break
                case False:
                    pass
            policy = task_basis_policy_for_step(training, step)
            microbatch_selections = _uniform_microbatch_selections(
                training_population,
                source_members,
                presented_documents_by_source,
                presented,
                gradient_accumulation_microbatch_count,
            )
            update_started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            source_before = tuple(
                task_basis_source_metrics(
                    member.source_case,
                    sources[member.name],
                )
                for member in source_members
            )
            logical_update = _gradient_accumulation_update(
                model,
                source_members,
                sources,
                model_values,
                device,
                microbatch_selections,
                policy,
                physical_cover_row_capacity,
                coefficient_value_weight,
                coefficient_autoembedding_weight,
                realized_support_weight,
                intrinsic_sparsity_field_weight,
                epsilon_ztc_estimator_weight,
                metadata_rvq_weight,
            )
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(optimizer_values["maximum_gradient_norm"]),
            )
            learning_rate = _update_learning_rate(
                optimizer,
                optimizer_values,
                step,
            )
            # Every document above has already passed the public exactly-once
            # receipt materializer. This is the sole optimizer boundary.
            optimizer.step()
            update_seconds = time.perf_counter() - update_started
            step += 1
            source_after = tuple(
                task_basis_source_metrics(
                    member.source_case,
                    sources[member.name],
                )
                for member in source_members
            )
            completed_documents_by_source = {
                member.name: sum(
                    selection.member_name == member.name
                    for selection in microbatch_selections
                )
                for member in source_members
            }
            presented += len(microbatch_selections)
            for member in source_members:
                completed = completed_documents_by_source[member.name]
                presented_documents_by_source[member.name] += completed
                match completed:
                    case 0:
                        pass
                    case _:
                        optimizer_updates_with_source_by_source[
                            member.name
                        ] += 1
            source_data_relations = {
                member.name: _source_data_relation(
                    before,
                    after,
                    update_seconds,
                )
                for member, before, after in zip(
                    source_members,
                    source_before,
                    source_after,
                    strict=True,
                )
            }
            publication = _training_telemetry_publication(
                logical_update,
                gradient_norm,
            )
            publication_before = metric_arrivals.statistics()
            publication_started = time.perf_counter()
            metric_arrivals.publish(publication.relation)
            publication_seconds = time.perf_counter() - publication_started
            publication_after = metric_arrivals.statistics()
            envelope = _telemetry_envelope(
                step,
                presented,
                time.perf_counter() - started,
                policy,
                logical_update,
                source_members,
                learning_rate,
                update_seconds,
                source_data_relations,
                presented_documents_by_source,
                optimizer_updates_with_source_by_source,
                publication.member_layouts,
                publication_before,
                publication_after,
                publication_seconds,
            )
            telemetry_state = telemetry_state._replace(
                pending=telemetry_state.pending + (envelope,)
            )
            telemetry_state = _write_ready_training_telemetry(
                telemetry,
                telemetry_every_steps,
                telemetry_state,
                metric_arrivals.take_ready_receipts(),
                publication_after,
            )
            elapsed = time.perf_counter() - started
            match saved_middle, elapsed >= maximum_seconds * 0.5:
                case False, True:
                    _save_checkpoint(
                        checkpoint_directory / "middle.pt",
                        model,
                        optimizer,
                        configuration,
                        configuration_reference,
                        step=step,
                        training_seconds=elapsed,
                        presented_documents=presented,
                        presented_documents_by_source=(
                            presented_documents_by_source
                        ),
                        optimizer_updates_with_source_by_source=(
                            optimizer_updates_with_source_by_source
                        ),
                    )
                    saved_middle = True
                case _:
                    pass
        telemetry_state = _write_ready_training_telemetry(
            telemetry,
            telemetry_every_steps,
            telemetry_state,
            metric_arrivals.finish(),
            metric_arrivals.statistics(),
        )
        match telemetry_state.terminal_record:
            case None:
                pass
            case final_record:
                match telemetry_state.last_written_step == final_record["step"]:
                    case True:
                        pass
                    case False:
                        telemetry.write(json.dumps(final_record) + "\n")
                        telemetry.flush()
    final_path = checkpoint_directory / "final.pt"
    _save_checkpoint(
        final_path,
        model,
        optimizer,
        configuration,
        configuration_reference,
        step=step,
        training_seconds=time.perf_counter() - started,
        presented_documents=presented,
        presented_documents_by_source=presented_documents_by_source,
        optimizer_updates_with_source_by_source=(
            optimizer_updates_with_source_by_source
        ),
    )
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configuration", type=Path)
    arguments = parser.parse_args()
    print(train(arguments.configuration))


match __name__:
    case "__main__":
        main()
    case _:
        pass
