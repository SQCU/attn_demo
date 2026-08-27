"""Train the shared SiT on a source-selected literal task basis."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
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
    task_basis_training_contract,
    task_basis_training_contract_sha256,
)
from codec.task_basis_evaluation import (
    append_exhaustive_task_basis_cover_metric_receipts,
    concatenate_task_metric_relations,
    reindex_task_basis_cover_metric_receipt,
    retain_task_basis_cover_metric_receipt,
    task_basis_cover_metric_receipt,
)
from codec.task_basis_formats import TASK_BASIS_CHECKPOINT_FORMAT
from codec.task_basis_source_operations import (
    complete_task_basis_metric_relation,
    open_task_basis_source,
    prepare_joint_task_basis_cover_tranche,
    retain_joint_task_basis_documents,
    task_basis_retained_cover_visits,
    task_basis_source_metrics,
)
from src.data.basis_rows import BasisRejectionPolicy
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
)
from src.dnn.modules.task_basis_operations import (
    autoencode_task_basis,
    autoembed_task_basis_rows,
)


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
        path,
    )


def _sample_policy(training, step: int) -> BasisRejectionPolicy:
    values = training["policy_distribution"]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(values["sampling_seed"]) + step)
    critical_epsilon = torch.exp(
        torch.randn((), generator=generator)
        * float(values["critical_epsilon_log_std"])
        + float(values["critical_epsilon_log_mean"])
    ).clamp(
        float(values["critical_epsilon_minimum"]),
        float(values["critical_epsilon_maximum"]),
    )
    tail_minimum = float(values["child_logit_tail_mass_minimum"])
    tail_maximum = float(values["child_logit_tail_mass_maximum"])
    tail_mass = tail_minimum + float(torch.rand((), generator=generator)) * (
        tail_maximum - tail_minimum
    )
    return BasisRejectionPolicy(
        str(values["name"]),
        float(critical_epsilon),
        tail_mass,
    )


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
    requested_row_capacity: int
    achieved_row_high_water: int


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
    requested_row_capacities: tuple[int, ...]
    achieved_row_high_water: tuple[int, ...]


class _DocumentSweepResult(NamedTuple):
    document_ordinal: int
    member_ordinal: int
    member_name: str
    lane_ordinal: int
    source_identity: int
    cover_count: int
    complete_row_count: int
    relation: TaskMetricRelation
    selected_autoembedding_mse: torch.Tensor
    requested_row_capacities: tuple[int, ...]
    achieved_row_high_water: tuple[int, ...]


class _MemberSweepResult(NamedTuple):
    member_ordinal: int
    member_name: str
    source_identities: tuple[int, ...]
    cover_counts: tuple[int, ...]
    complete_row_counts: tuple[int, ...]
    relation: TaskMetricRelation
    selected_autoembedding_mse: torch.Tensor
    requested_row_capacities: tuple[tuple[int, ...], ...]
    achieved_row_high_water: tuple[tuple[int, ...], ...]


class _LogicalTrainingUpdate(NamedTuple):
    objective: torch.Tensor
    member_relations: tuple[TaskMetricRelation, ...]
    member_autoembedding_tables: tuple[TaskMetricTable, ...]
    member_sweeps: tuple[_MemberSweepResult, ...]
    prepared_cover_counts: tuple[TaskBasisMemberPreparedCoverCounts, ...]
    physical_model_call_count: int
    preparation_seconds: float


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
                requested_row_capacity=int(
                    ownership.requested_row_capacities[
                        local_cover_ordinal
                    ]
                    .detach()
                    .to("cpu")
                ),
                achieved_row_high_water=int(
                    ownership.achieved_row_high_water[
                        local_cover_ordinal
                    ]
                    .detach()
                    .to("cpu")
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
        complete_task_basis_metric_relation(
            pending.source_case,
            pending.full_prepared,
            complete_rows,
        ),
        pending.metric_receipts,
    )
    retained_tables = []
    for table in measured.tables:
        match table.name:
            case "document" | "sequence_rate":
                retained_tables.append(table)
            case _:
                pass
    relation = TaskMetricRelation(
        basis_name=measured.basis_name,
        retained_population_tables=("document", "sequence_rate"),
        tables=tuple(retained_tables),
    )
    return _DocumentSweepResult(
        document_ordinal=pending.document_ordinal,
        member_ordinal=pending.member_ordinal,
        member_name=pending.member_name,
        lane_ordinal=pending.lane_ordinal,
        source_identity=pending.source_identity,
        cover_count=pending.cover_count,
        complete_row_count=int(
            complete_layout.document_offsets.diff()[0]
            .detach()
            .to("cpu")
        ),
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
    return tuple(
        TaskMetricTable(
            name=f"{member.name}.document",
            axis_names=("source_identity",),
            axis_coordinates=sweep.selected_autoembedding_mse.new_tensor(
                sweep.source_identities,
                dtype=torch.int64,
            )[:, None],
            metric_names=("selected_autoencoding_coefficient_mse",),
            metric_columns=sweep.selected_autoembedding_mse[:, None],
        )
        for member, sweep in zip(source_members, sweeps, strict=True)
    )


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


def _joint_distribution_table(
    tables: tuple[TaskMetricTable, ...],
    metric_names: tuple[str, ...] | None = None,
) -> TaskMetricTable:
    match metric_names:
        case None:
            selected_names = tables[0].metric_names
        case tuple() as names:
            selected_names = names
    selected_columns = tuple(
        table.metric_columns.index_select(
            1,
            torch.tensor(
                tuple(table.metric_names.index(name) for name in selected_names),
                dtype=torch.int64,
                device=table.metric_columns.device,
            ),
        )
        for table in tables
    )
    columns = torch.cat(selected_columns)
    return TaskMetricTable(
        name="joint_document_population",
        axis_names=("logical_document_ordinal",),
        axis_coordinates=torch.arange(
            columns.shape[0],
            dtype=torch.int64,
            device=columns.device,
        )[:, None],
        metric_names=selected_names,
        metric_columns=columns,
    )


def _table_by_name(relation, name):
    selected = []
    for table in relation.tables:
        match table.name == name:
            case True:
                selected.append(table)
            case False:
                pass
    match tuple(selected):
        case (table,):
            return table
        case unsupported:
            raise KeyError(f"metric table {name!r} is not unique: {unsupported!r}")


def _column_distributions(table) -> dict[str, object]:
    columns = table.metric_columns.detach().float()
    return {
        name: {
            "mean": float(columns[:, index].mean()),
            "variance": float(columns[:, index].var(unbiased=False)),
        }
        for index, name in enumerate(table.metric_names)
    }


def _telemetry_record(
    step,
    presented,
    started,
    policy,
    logical_update,
    source_members,
    learning_rate,
    gradient_norm,
    update_seconds,
    source_data_relations,
    presented_documents_by_source,
    updates_by_source,
):
    document_tables = tuple(
        _table_by_name(relation, "document")
        for relation in logical_update.member_relations
    )
    sequence_rate_tables = tuple(
        _table_by_name(relation, "sequence_rate")
        for relation in logical_update.member_relations
    )
    document = _joint_distribution_table(document_tables)
    autoembedding_document = _joint_distribution_table(
        logical_update.member_autoembedding_tables
    )
    sequence_rate = _joint_distribution_table(sequence_rate_tables)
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
                "complete_row_counts": list(sweep.complete_row_counts),
                "full_document_receipts": "exactly_once",
                "requested_physical_row_capacities": [
                    list(document_values)
                    for document_values in sweep.requested_row_capacities
                ],
                "achieved_physical_row_high_water": [
                    list(document_values)
                    for document_values in sweep.achieved_row_high_water
                ],
            }
        )
    objective = logical_update.objective
    preparation_seconds = logical_update.preparation_seconds
    return {
        "step": step,
        "training_seconds": time.perf_counter() - started,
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
        "objective": float(objective.detach()),
        "learning_rate": learning_rate,
        "gradient_norm": float(gradient_norm),
        "task_columns": _column_distributions(document),
        "task_columns_by_source": {
            member.name: _column_distributions(table)
            for member, table in zip(
                source_members,
                document_tables,
                strict=True,
            )
        },
        "coefficient_autoembedding_task_columns": _column_distributions(
            autoembedding_document
        ),
        "coefficient_autoembedding_task_columns_by_source": {
            member.name: _column_distributions(table)
            for member, table in zip(
                source_members,
                logical_update.member_autoembedding_tables,
                strict=True,
            )
        },
        "sequence_rate_columns": _column_distributions(sequence_rate),
        "sequence_rate_columns_by_source": {
            member.name: _column_distributions(table)
            for member, table in zip(
                source_members,
                sequence_rate_tables,
                strict=True,
            )
        },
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
        "numerically_finite": bool(torch.isfinite(objective)),
    }


def _source_data_relation(before, after, update_seconds):
    cumulative_names = (
        "range_count",
        "range_retry_count",
        "bytes_received",
        "range_wait_seconds",
        "range_cpu_seconds",
    )
    return {
        "reachable_replica_count": int(
            after.get("reachable_replica_count", 0)
        ),
        "desired_replica_count": int(after.get("desired_replica_count", 0)),
        "update_seconds": update_seconds,
        **{
            name: float(after.get(name, 0)) - float(before.get(name, 0))
            for name in cumulative_names
        },
        "dataset_wait_fraction": (
            (
                float(after.get("range_wait_seconds", 0.0))
                - float(before.get("range_wait_seconds", 0.0))
            )
            / max(update_seconds, torch.finfo(torch.float32).tiny)
        ),
    }


def train(configuration_path: str | Path) -> Path:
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
    terminal_record = None
    last_written_step = None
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
            policy = _sample_policy(training, step)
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
            record = _telemetry_record(
                step,
                presented,
                started,
                policy,
                logical_update,
                source_members,
                learning_rate,
                gradient_norm,
                update_seconds,
                source_data_relations,
                presented_documents_by_source,
                updates_by_source,
            )
            terminal_record = record
            match step % telemetry_every_steps:
                case 0:
                    telemetry.write(json.dumps(record) + "\n")
                    telemetry.flush()
                    last_written_step = step
                case _:
                    pass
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
        match terminal_record:
            case None:
                pass
            case final_record:
                match last_written_step == final_record["step"]:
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
