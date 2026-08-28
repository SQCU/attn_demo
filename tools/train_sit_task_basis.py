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
    reindex_task_basis_cover_metric_receipt,
    retain_task_basis_cover_metric_receipt,
    task_basis_cover_metric_receipt,
)
from codec.task_basis_formats import TASK_BASIS_CHECKPOINT_FORMAT
from codec.task_basis_presentation import task_basis_policy_for_step
from codec.task_basis_source_operations import (
    open_task_basis_source,
    prepare_joint_task_basis_cover_tranche,
    retain_joint_task_basis_documents,
    task_basis_retained_cover_visits,
    task_basis_source_metrics,
    conditioned_task_basis_metric_relation,
)
from src.data.task_basis_cover_execution import (
    TaskBasisCoverOutput,
    materialize_exhaustive_task_basis_cover_rows,
    task_basis_cover_receipt_relation,
    task_basis_cover_contribution_coefficient_mse,
    task_basis_cover_contribution_selected_autoembedding_mse,
)
from src.data.task_basis_cover_schedule import (
    TaskBasisMemberPreparedCoverCounts,
    advance_task_basis_cover_cursors,
    initial_task_basis_cover_cursors,
)
from src.data.epsilon_ztc_estimator_relation import (
    epsilon_ztc_document_counts,
)
from src.data.model_tensor_packets import (
    slice_complete_packed_basis_rows,
    slice_selected_packed_basis_rows,
)
from src.data.task_basis_source_case import (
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
    autoembed_task_basis_rows,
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
    updates_by_source: Mapping[str, int],
    cover_cursors,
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
                    "updates_by_source": dict(updates_by_source),
                    "cover_cursors": [
                        {
                            "member_ordinal": member.member_ordinal,
                            "member_name": member.member_name,
                            "lanes": [
                                {
                                    "source_identity": cursor.source_identity,
                                    "visit_ordinal": cursor.visit_ordinal,
                                    "cover_ordinal": cursor.cover_ordinal,
                                }
                                for cursor in member.cursors
                            ],
                        }
                        for member in cover_cursors
                    ],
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


class _CoverTrainingResult(NamedTuple):
    document_ordinal: int
    member_ordinal: int
    lane_ordinal: int
    output: TaskBasisCoverOutput
    metric_receipt: object
    selected_autoembedding_mse: torch.Tensor
    requested_row_capacity: torch.Tensor
    achieved_row_high_water: torch.Tensor


class _MixedCoverTrainingResult(NamedTuple):
    objective: torch.Tensor
    covers: tuple[_CoverTrainingResult, ...]


class _PendingDocumentSweep(NamedTuple):
    document_ordinal: int
    member_ordinal: int
    member_name: str
    lane_ordinal: int
    source_identity: int
    source_case: object
    full_prepared: object
    cover_count: int
    outputs: tuple[TaskBasisCoverOutput, ...]
    metric_receipts: tuple[object, ...]
    autoembedding_parts: tuple[torch.Tensor, ...]
    requested_row_capacities: tuple[torch.Tensor, ...]
    achieved_row_high_water: tuple[torch.Tensor, ...]


class _DocumentSweepResult(NamedTuple):
    document_ordinal: int
    member_ordinal: int
    member_name: str
    lane_ordinal: int
    source_identity: int
    cover_count: int
    complete_row_count: torch.Tensor
    conditioning_row_count: torch.Tensor
    conditioning_scalar_count: torch.Tensor
    shared_policy_row_budget: torch.Tensor
    relation: TaskMetricRelation
    selected_autoembedding_mse: torch.Tensor
    requested_row_capacities: tuple[torch.Tensor, ...]
    achieved_row_high_water: tuple[torch.Tensor, ...]


class _MemberSweepResult(NamedTuple):
    member_ordinal: int
    member_name: str
    source_identities: tuple[int, ...]
    cover_counts: tuple[int, ...]
    complete_row_counts: tuple[torch.Tensor, ...]
    conditioning_row_counts: tuple[torch.Tensor, ...]
    conditioning_scalar_counts: tuple[torch.Tensor, ...]
    shared_policy_row_budgets: tuple[torch.Tensor, ...]
    relation: TaskMetricRelation
    selected_autoembedding_mse: torch.Tensor
    requested_row_capacities: tuple[tuple[torch.Tensor, ...], ...]
    achieved_row_high_water: tuple[tuple[torch.Tensor, ...], ...]


class _LogicalTrainingUpdate(NamedTuple):
    objective: torch.Tensor
    member_relations: tuple[TaskMetricRelation, ...]
    member_autoembedding_tables: tuple[TaskMetricTable, ...]
    member_sweeps: tuple[_MemberSweepResult, ...]
    prepared_cover_counts: tuple[TaskBasisMemberPreparedCoverCounts, ...]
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
    autoembedding: TaskMetricTableHostReceipt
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


def _mixed_cover_training_round(
    model,
    prepared,
    logical_document_count: int,
    coefficient_value_weight: float,
    coefficient_autoembedding_weight: float,
    realized_support_weight: float,
    intrinsic_sparsity_field_weight: float,
    epsilon_ztc_estimator_weight: float,
    metadata_rvq_weight: float,
) -> _MixedCoverTrainingResult:
    """Backpropagate one bounded tranche of independent ragged covers."""

    packets = tuple(cover.encoder for cover in prepared.covers)
    autoencoding = autoencode_task_basis(model, prepared.encoder)
    autoembedding = autoembed_task_basis_rows(model, prepared.encoder)
    reconstruction_parts = tuple(
        slice_complete_packed_basis_rows(
            autoencoding.decoder.rows,
            packets,
            local_cover_ordinal,
        )
        for local_cover_ordinal, _ in enumerate(prepared.covers)
    )
    autoembedding_parts = tuple(
        slice_selected_packed_basis_rows(
            autoembedding,
            packets,
            local_cover_ordinal,
        )
        for local_cover_ordinal, _ in enumerate(prepared.covers)
    )
    coefficient_parts = tuple(
        task_basis_cover_contribution_coefficient_mse(
            cover.cover_targets.covered_complete_rows,
            reconstruction,
            cover.cover_targets.selection,
        )
        / cover.cover_targets.selection.cover_counts.to(torch.float32)
        for cover, reconstruction in zip(
            prepared.covers,
            reconstruction_parts,
            strict=True,
        )
    )
    selected_autoembedding_parts = tuple(
        task_basis_cover_contribution_selected_autoembedding_mse(
            cover.cover_targets.covered_complete_rows,
            selected_rows,
            cover.cover_targets.selection,
        )
        / cover.cover_targets.selection.cover_counts.to(torch.float32)
        for cover, selected_rows in zip(
            prepared.covers,
            autoembedding_parts,
            strict=True,
        )
    )
    metadata = autoencoding.encoder.metadata_tokens
    cover_counts = prepared.encoder.cover_ownership.cover_counts.to(
        torch.float32
    )
    intrinsic_loss, realized_loss = (
        metadata.sparsity_metric_columns[:, :2]
        / cover_counts[:, None]
    ).sum(0).unbind(0)
    full_epsilon_ztc_counts = tuple(
        epsilon_ztc_document_counts(cover.full_prepared.encoder)
        for cover in prepared.covers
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
        coefficient_value_weight
        * torch.cat(coefficient_parts).sum()
        + coefficient_autoembedding_weight
        * torch.cat(selected_autoembedding_parts).sum()
        + realized_support_weight * realized_loss
        + intrinsic_sparsity_field_weight * intrinsic_loss
        + epsilon_ztc_estimator_weight * epsilon_ztc_objective
        + metadata_rvq_weight * metadata_rvq_objective
    ) / float(logical_document_count)
    joint_metric_receipt = task_basis_cover_metric_receipt(
        prepared.encoder,
        autoencoding.encoder,
        autoencoding.decoder.rows,
        autoencoding.decoder.metadata.geometry,
    )
    objective.backward()
    ownership = prepared.encoder.cover_ownership
    results = []
    for local_cover_ordinal, (
        cover,
        reconstruction,
        selected_autoembedding,
    ) in enumerate(
        zip(
            prepared.covers,
            reconstruction_parts,
            selected_autoembedding_parts,
            strict=True,
        )
    ):
        joint_document_position = ownership.cover_counts.new_tensor(
            (local_cover_ordinal,)
        )
        local_document_position = ownership.cover_counts.new_zeros(1)
        results.append(
            _CoverTrainingResult(
                document_ordinal=cover.document_ordinal,
                member_ordinal=cover.member_ordinal,
                lane_ordinal=cover.lane_ordinal,
                output=TaskBasisCoverOutput(
                    selection=cover.cover_targets.selection,
                    rows=reconstruction._replace(
                        values=reconstruction.values.detach()
                    ),
                ),
                metric_receipt=retain_task_basis_cover_metric_receipt(
                    reindex_task_basis_cover_metric_receipt(
                        joint_metric_receipt,
                        joint_document_position,
                        local_document_position,
                        1,
                    )
                ),
                selected_autoembedding_mse=(
                    selected_autoembedding.detach()
                ),
                requested_row_capacity=(
                    ownership.requested_row_capacities[
                        local_cover_ordinal
                    ].detach()
                ),
                achieved_row_high_water=(
                    ownership.achieved_row_high_water[
                        local_cover_ordinal
                    ].detach()
                ),
            )
        )
    return _MixedCoverTrainingResult(
        objective=objective.detach(),
        covers=tuple(results),
    )


def _cover_visit_tranches(
    visits,
    maximum_physical_documents_per_model_call: int,
) -> tuple[tuple[object, ...], ...]:
    """Partition execution only; every retained cover remains present."""

    return tuple(
        tuple(
            visits[
                start : start + maximum_physical_documents_per_model_call
            ]
        )
        for start in range(
            0,
            len(visits),
            maximum_physical_documents_per_model_call,
        )
    )


def _initialize_pending_document_sweeps(
    documents,
) -> tuple[_PendingDocumentSweep, ...]:
    return tuple(
        _PendingDocumentSweep(
            document_ordinal=document.document_ordinal,
            member_ordinal=document.member_ordinal,
            member_name=document.member_name,
            lane_ordinal=document.lane_ordinal,
            source_identity=document.source_identity,
            source_case=document.source_case,
            full_prepared=document.prepared,
            cover_count=document.cover_count,
            outputs=(),
            metric_receipts=(),
            autoembedding_parts=(),
            requested_row_capacities=(),
            achieved_row_high_water=(),
        )
        for document in documents
    )


def _append_document_cover_result(
    pending: _PendingDocumentSweep,
    result: _CoverTrainingResult,
) -> _PendingDocumentSweep:
    return pending._replace(
        outputs=pending.outputs + (result.output,),
        metric_receipts=pending.metric_receipts + (result.metric_receipt,),
        autoembedding_parts=(
            pending.autoembedding_parts + (result.selected_autoembedding_mse,)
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
    receipts = task_basis_cover_receipt_relation(
        pending.outputs,
        complete_layout,
    )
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
    return _DocumentSweepResult(
        document_ordinal=pending.document_ordinal,
        member_ordinal=pending.member_ordinal,
        member_name=pending.member_name,
        lane_ordinal=pending.lane_ordinal,
        source_identity=pending.source_identity,
        cover_count=pending.cover_count,
        complete_row_count=(
            complete_layout.document_offsets.diff()[0].detach()
        ),
        conditioning_row_count=conditioning_row_count,
        conditioning_scalar_count=conditioning_scalar_count,
        shared_policy_row_budget=shared_policy_row_budget,
        relation=relation,
        selected_autoembedding_mse=torch.stack(
            pending.autoembedding_parts
        ).sum(0),
        requested_row_capacities=(pending.requested_row_capacities),
        achieved_row_high_water=(pending.achieved_row_high_water),
    )


def _document_sweeps_for_member(
    documents: tuple[_DocumentSweepResult, ...],
    member_ordinal: int,
) -> tuple[_DocumentSweepResult, ...]:
    selected = []
    for document in documents:
        match document.member_ordinal == member_ordinal:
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
    for member_ordinal, member in enumerate(source_members):
        member_documents = _document_sweeps_for_member(
            documents,
            member_ordinal,
        )
        sweeps.append(
            _MemberSweepResult(
                member_ordinal=member_ordinal,
                member_name=member.name,
                source_identities=tuple(
                    document.source_identity for document in member_documents
                ),
                cover_counts=tuple(
                    document.cover_count for document in member_documents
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
                        document.relation for document in member_documents
                    )
                ),
                selected_autoembedding_mse=torch.cat(
                    tuple(
                        document.selected_autoembedding_mse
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


def _member_autoembedding_tables(
    source_members,
    sweeps: tuple[_MemberSweepResult, ...],
) -> tuple[TaskMetricTable, ...]:
    tables = []
    for member, sweep in zip(source_members, sweeps, strict=True):
        row_counts = torch.stack(sweep.conditioning_row_counts).to(
            sweep.selected_autoembedding_mse.dtype
        )
        scalar_counts = torch.stack(sweep.conditioning_scalar_counts).to(
            sweep.selected_autoembedding_mse.dtype
        )
        reported_mse = torch.where(
            scalar_counts.gt(0),
            sweep.selected_autoembedding_mse,
            sweep.selected_autoembedding_mse.new_full(
                sweep.selected_autoembedding_mse.shape,
                torch.nan,
            ),
        )
        tables.append(
            TaskMetricTable(
                name=f"{member.name}.document",
                axis_names=("source_identity",),
                axis_coordinates=sweep.selected_autoembedding_mse.new_tensor(
                    sweep.source_identities,
                    dtype=torch.int64,
                )[:, None],
                metric_names=(
                    "selected_autoembedding_coefficient_rows",
                    "selected_autoembedding_coefficient_scalars",
                    "selected_autoembedding_coefficient_mse",
                ),
                metric_columns=torch.stack(
                    (row_counts, scalar_counts, reported_mse),
                    dim=1,
                ),
            )
        )
    return tuple(tables)


def _prepared_cover_counts(
    sweeps: tuple[_MemberSweepResult, ...],
) -> tuple[TaskBasisMemberPreparedCoverCounts, ...]:
    return tuple(
        TaskBasisMemberPreparedCoverCounts(
            member_ordinal=sweep.member_ordinal,
            member_name=sweep.member_name,
            cover_counts=sweep.cover_counts,
        )
        for sweep in sweeps
    )


def _logical_training_update(
    model,
    source_members,
    sources,
    model_values,
    device,
    cover_cursors,
    policy,
    physical_cover_row_capacity: int,
    maximum_physical_documents_per_model_call: int,
    coefficient_value_weight: float,
    coefficient_autoembedding_weight: float,
    realized_support_weight: float,
    intrinsic_sparsity_field_weight: float,
    epsilon_ztc_estimator_weight: float,
    metadata_rvq_weight: float,
) -> _LogicalTrainingUpdate:
    """Run retained same-identity covers before one shared optimizer step."""

    preparation_started = time.perf_counter()
    documents = retain_joint_task_basis_documents(
        source_members,
        sources,
        model_values,
        device,
        cover_cursors,
        policy,
        physical_cover_row_capacity,
    )
    preparation_seconds = time.perf_counter() - preparation_started
    logical_document_count = len(documents)
    pending_sweeps = _initialize_pending_document_sweeps(documents)
    visit_tranches = _cover_visit_tranches(
        task_basis_retained_cover_visits(documents),
        maximum_physical_documents_per_model_call,
    )
    objective_parts = []
    for visits in visit_tranches:
        preparation_started = time.perf_counter()
        prepared = prepare_joint_task_basis_cover_tranche(
            documents,
            visits,
            policy,
            physical_cover_row_capacity,
        )
        preparation_seconds += time.perf_counter() - preparation_started
        result = _mixed_cover_training_round(
            model,
            prepared,
            logical_document_count,
            coefficient_value_weight,
            coefficient_autoembedding_weight,
            realized_support_weight,
            intrinsic_sparsity_field_weight,
            epsilon_ztc_estimator_weight,
            metadata_rvq_weight,
        )
        objective_parts.append(result.objective)
        next_pending_sweeps = list(pending_sweeps)
        for cover_result in result.covers:
            next_pending_sweeps[cover_result.document_ordinal] = (
                _append_document_cover_result(
                    next_pending_sweeps[cover_result.document_ordinal],
                    cover_result,
                )
            )
        pending_sweeps = tuple(next_pending_sweeps)
    document_sweeps = tuple(
        _finalize_document_sweep(pending) for pending in pending_sweeps
    )
    member_sweeps = _aggregate_member_sweeps(
        source_members,
        document_sweeps,
    )
    return _LogicalTrainingUpdate(
        objective=torch.stack(tuple(objective_parts)).sum(),
        member_relations=tuple(
            sweep.relation for sweep in member_sweeps
        ),
        member_autoembedding_tables=_member_autoembedding_tables(
            source_members,
            member_sweeps,
        ),
        member_sweeps=member_sweeps,
        prepared_cover_counts=_prepared_cover_counts(member_sweeps),
        physical_model_call_count=len(visit_tranches),
        preparation_seconds=preparation_seconds,
    )


def _exhausted_cover_cursors(
    cover_cursors,
    prepared_cover_counts,
):
    """Place every fixed identity on its final receipt before advancing."""

    return tuple(
        member._replace(
            cursors=tuple(
                cursor._replace(
                    visit_ordinal=cursor.visit_ordinal + cover_count - 1,
                    cover_ordinal=cover_count - 1,
                )
                for cursor, cover_count in zip(
                    member.cursors,
                    counts.cover_counts,
                    strict=True,
                )
            )
        )
        for member, counts in zip(
            cover_cursors,
            prepared_cover_counts,
            strict=True,
        )
    )


def _training_cover_execution_table(
    member_ordinal: int,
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
        name=f"training_cover_execution_{member_ordinal}",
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
    member_ordinal: int,
    sweep: _MemberSweepResult,
) -> TaskMetricTable:
    """Retain same-document shared-policy budgets beside realized rows."""

    conditioning = torch.stack(sweep.conditioning_row_counts).to(torch.float64)
    budget = torch.stack(sweep.shared_policy_row_budgets).to(torch.float64)
    return TaskMetricTable(
        name=f"training_policy_response_{member_ordinal}",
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
    for member_ordinal, (relation, autoembedding, sweep) in enumerate(
        zip(
            logical_update.member_relations,
            logical_update.member_autoembedding_tables,
            logical_update.member_sweeps,
            strict=True,
        )
    ):
        cover_execution = _training_cover_execution_table(
            member_ordinal,
            sweep,
        )
        policy_response = _training_policy_response_table(
            member_ordinal,
            sweep,
        )
        tables.extend(relation.tables)
        tables.append(autoembedding)
        tables.append(cover_execution)
        tables.append(policy_response)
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
        autoembedding = remaining[layout.task_table_count]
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
                autoembedding=autoembedding,
                cover_execution=cover_execution,
                policy_response=policy_response,
            )
        )
    return tuple(members), remaining[0]


def _column_distribution(
    tables: tuple[TaskMetricTableHostReceipt, ...],
    metric_position: int,
) -> dict[str, float]:
    finite_count = sum(
        int(table.finite_counts[metric_position]) for table in tables
    )
    undefined_count = sum(
        int(table.undefined_counts[metric_position]) for table in tables
    )
    finite_sum = sum(
        float(table.finite_sums[metric_position]) for table in tables
    )
    finite_square_sum = sum(
        float(table.finite_square_sums[metric_position]) for table in tables
    )
    match finite_count, undefined_count:
        case 0, _:
            mean = math.nan
            variance = math.nan
        case _, 0:
            mean = finite_sum / finite_count
            variance = max(
                finite_square_sum / finite_count - mean * mean,
                0.0,
            )
        case _:
            mean = math.nan
            variance = math.nan
    return {"mean": mean, "variance": variance}


def _column_distributions(
    tables: tuple[TaskMetricTableHostReceipt, ...],
) -> dict[str, object]:
    return {
        name: _column_distribution(tables, metric_position)
        for metric_position, name in enumerate(tables[0].metric_names)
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
    updates_by_source,
    member_layouts,
    publication_before: TaskMetricRelationArrivalQueueStatistics,
    publication_after: TaskMetricRelationArrivalQueueStatistics,
    publication_seconds: float,
) -> _TrainingTelemetryEnvelope:
    source_receipts = []
    for member_ordinal, (member, sweep) in enumerate(
        zip(
            source_members,
            logical_update.member_sweeps,
            strict=True,
        )
    ):
        source_receipts.append(
            {
                "name": member.name,
                "ordinal": member_ordinal,
                "source_identities": list(sweep.source_identities),
                "metadata_header_execution": (
                    "complete_header_repeated_per_physical_cover"
                ),
                "logical_source_preparation": (
                    "once_per_retained_document_per_optimizer_update"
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
                "exhaustive_owned_cover_objective_over_complete_document_rows"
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
                "physical_cover_execution_count": sum(
                    sum(sweep.cover_counts)
                    for sweep in logical_update.member_sweeps
                ),
                "physical_model_call_count": (
                    logical_update.physical_model_call_count
                ),
                "physical_forward_semantics": (
                    "bounded_independent_ragged_covers_from_retained_documents"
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
            "updates_by_source": dict(updates_by_source),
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
        "task_columns": _column_distributions(document_tables),
        "task_columns_by_source": {
            member.layout.name: _column_distributions((table,))
            for member, table in zip(members, document_tables, strict=True)
        },
        "coefficient_autoembedding_task_columns": _column_distributions(
            tuple(member.autoembedding for member in members)
        ),
        "coefficient_autoembedding_task_columns_by_source": {
            member.layout.name: _column_distributions(
                (member.autoembedding,)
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
    sources = tuple(
        open_task_basis_source(
            member.source_case,
            model_configuration=model_values,
            dataset_configuration=member.dataset_configuration,
            source_configuration=member.source_configuration,
            device=device,
        )
        for member in source_members
    )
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
    maximum_physical_documents_per_model_call = int(
        cover_execution["maximum_physical_documents_per_model_call"]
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
    updates_by_source = {member.name: 0 for member in source_members}
    cover_cursors = initial_task_basis_cover_cursors(
        training_population,
        source_members,
    )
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
        updates_by_source=updates_by_source,
        cover_cursors=cover_cursors,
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
            update_started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            source_before = tuple(
                task_basis_source_metrics(member.source_case, source)
                for member, source in zip(
                    source_members,
                    sources,
                    strict=True,
                )
            )
            logical_update = _logical_training_update(
                model,
                source_members,
                sources,
                model_values,
                device,
                cover_cursors,
                policy,
                physical_cover_row_capacity,
                maximum_physical_documents_per_model_call,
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
                task_basis_source_metrics(member.source_case, source)
                for member, source in zip(
                    source_members,
                    sources,
                    strict=True,
                )
            )
            prepared_cover_counts = logical_update.prepared_cover_counts
            exhausted_cursors = _exhausted_cover_cursors(
                cover_cursors,
                prepared_cover_counts,
            )
            cover_cursors = advance_task_basis_cover_cursors(
                training_population,
                exhausted_cursors,
                prepared_cover_counts,
            )
            completed_documents_by_source = {
                member.member_name: len(member.cursors)
                for member in exhausted_cursors
            }
            presented += sum(
                completed_documents_by_source.values()
            )
            for member in source_members:
                presented_documents_by_source[member.name] += (
                    completed_documents_by_source[member.name]
                )
                updates_by_source[member.name] += 1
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
                updates_by_source,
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
                        updates_by_source=updates_by_source,
                        cover_cursors=cover_cursors,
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
        updates_by_source=updates_by_source,
        cover_cursors=cover_cursors,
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
