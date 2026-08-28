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
from de_fault_transformer.optimizer import FP32MasterAdamW
from de_fault_transformer.train import OverlappedGradientAccumulator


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
    append_task_sequence_rate_relation,
)
from codec.task_basis_formats import (
    TASK_BASIS_CHECKPOINT_FORMAT,
    TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
)
from codec.task_basis_presentation import task_basis_policy_for_step
from codec.task_basis_source_operations import (
    open_task_basis_source,
    retain_task_basis_microbatch_document,
    task_basis_source_metrics,
    conditioned_task_basis_metric_relation,
)
from src.data.task_basis_document_execution import (
    TaskBasisNormalizedRowError,
    accumulate_task_basis_document_span_receipt_relation,
    allocate_task_basis_document_receipt_relation,
    materialize_task_basis_document_rows,
    task_basis_complete_population_normalized_span_error,
    task_basis_document_continuation_schedule,
    task_basis_document_continuation_span,
    task_basis_population_normalized_row_error_at_positions,
)
from src.data.task_basis_microbatch_sampling import (
    uniform_task_basis_microbatch,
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
    TaskBasisOptimizerRouterLoadCounts,
    accumulate_task_basis_optimizer_router_load_counts_,
    allocate_task_basis_optimizer_router_load_counts,
    autoembed_normalized_task_basis_row_span,
    decode_task_basis_document_span,
    encode_deep_epsilon_ztc_candidate_span,
    encode_task_basis_content_dependencies,
    epsilon_ztc_candidate_execution_spans,
    estimate_deep_epsilon_ztc_candidate_span,
    execute_epsilon_ztc_encoder_logical_receipt,
    execute_shallow_epsilon_ztc_candidate_span,
    execute_task_basis_encoder_logical_receipt,
    finalize_task_basis_document_encoding,
    prepare_task_basis_document_decoding,
    prepare_task_basis_document_encoding,
    reset_task_basis_execution_router_load_counts_,
    task_basis_document_execution_workspace,
    task_basis_decoder_encoder_dependency_spans,
    install_task_basis_optimizer_router_loads_,
)
from src.dnn.modules.epsilon_ztc_estimator import (
    ContinuousEpsilonZTCField,
    epsilon_ztc_deep_span_objective,
    epsilon_ztc_shallow_span_objective,
)
from src.dnn.modules.packed_causal_transformer import (
    packed_causal_recompute_span,
)
from tools.retention_context import require_retention_invocation


_EXECUTION_STREAM_NAMES = (
    "encoder",
    "epsilon_ztc_encoder",
    "decoder",
    "encoder_dependency_replay",
    "epsilon_ztc_dependency_replay",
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


def _update_wallclock_learning_rate(
    optimizer,
    optimizer_values,
    wallclock_fraction: float,
) -> float:
    """Apply the finite wallclock one-cycle schedule to every rate group."""

    maximum = float(optimizer_values["learning_rate"])
    schedule = optimizer_values["wallclock_onecycle"]
    warmup_fraction = float(schedule["warmup_fraction"])
    initial = maximum / float(schedule["initial_divisor"])
    final = initial / float(schedule["final_divisor"])
    coordinate = min(max(wallclock_fraction, 0.0), 1.0)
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


class _DocumentSweepResult(NamedTuple):
    microbatch_ordinal: int
    member_name: str
    source_identity: int
    decoder_span_count: int
    complete_row_count: torch.Tensor
    conditioning_row_count: torch.Tensor
    conditioning_scalar_count: torch.Tensor
    shared_policy_row_budget: torch.Tensor
    relation: TaskMetricRelation
    autoembedding_error: TaskBasisNormalizedRowError
    execution_stream_ordinals: tuple[torch.Tensor, ...]
    execution_stream_span_ordinals: tuple[torch.Tensor, ...]
    requested_row_capacities: tuple[torch.Tensor, ...]
    physical_input_row_counts: tuple[torch.Tensor, ...]


class _MemberSweepResult(NamedTuple):
    member_name: str
    microbatch_ordinals: tuple[int, ...]
    source_identities: tuple[int, ...]
    decoder_span_counts: tuple[int, ...]
    complete_row_counts: tuple[torch.Tensor, ...]
    conditioning_row_counts: tuple[torch.Tensor, ...]
    conditioning_scalar_counts: tuple[torch.Tensor, ...]
    shared_policy_row_budgets: tuple[torch.Tensor, ...]
    relation: TaskMetricRelation
    autoembedding_error: TaskBasisNormalizedRowError
    execution_stream_ordinals: tuple[tuple[torch.Tensor, ...], ...]
    execution_stream_span_ordinals: tuple[tuple[torch.Tensor, ...], ...]
    requested_row_capacities: tuple[tuple[torch.Tensor, ...], ...]
    physical_input_row_counts: tuple[tuple[torch.Tensor, ...], ...]


class _LogicalTrainingUpdate(NamedTuple):
    objective: torch.Tensor
    member_relations: tuple[TaskMetricRelation, ...]
    member_loss_coordinate_tables: tuple[TaskMetricTable, ...]
    member_sweeps: tuple[_MemberSweepResult, ...]
    physical_backbone_call_count: int
    preparation_seconds: float
    optimizer_router_load_counts: TaskBasisOptimizerRouterLoadCounts


class _TrainingTelemetryMemberLayout(NamedTuple):
    name: str
    task_table_count: int
    retained_population_tables: tuple[str, ...]
    physical_span_counts: tuple[int, ...]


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
    document_execution: TaskMetricTableHostReceipt
    policy_response: TaskMetricTableHostReceipt


class _TrainingTelemetryWriteState(NamedTuple):
    pending: tuple[_TrainingTelemetryEnvelope, ...]
    terminal_record: dict[str, object] | None
    last_written_step: int | None


def _retained_document_metric_relation(
    source_case,
    prepared,
    encoder_output,
    decoder_metadata,
    reconstruction,
) -> TaskMetricRelation:
    """Retain the source-owned complete task and header metric relation."""

    measured = append_task_sequence_rate_relation(
        conditioned_task_basis_metric_relation(
            source_case,
            prepared,
            reconstruction,
        ),
        prepared.encoder,
        encoder_output,
        reconstruction,
        decoder_metadata.geometry,
    )
    retained_tables = []
    for table in measured.tables:
        retained = table._replace(
            metric_columns=table.metric_columns.detach(),
        )
        match table.name in measured.retained_population_tables:
            case True:
                retained_tables.append(retained)
            case False:
                pass
    return TaskMetricRelation(
        basis_name=measured.basis_name,
        retained_population_tables=measured.retained_population_tables,
        tables=tuple(retained_tables),
    )


class _BoundedAutoembeddingTraining(NamedTuple):
    error: TaskBasisNormalizedRowError
    scaled_objective_parts: tuple[torch.Tensor, ...]


class _BoundedEpsilonZTCTraining(NamedTuple):
    shallow: ContinuousEpsilonZTCField
    deep: ContinuousEpsilonZTCField
    scaled_objective_parts: tuple[torch.Tensor, ...]
    dependency_replay_physical_row_counts: tuple[int, ...]


def _train_bounded_production_autoembedding(
    model,
    packet,
    gradient_accumulator,
    *,
    row_capacity: int,
    objective_scale: float,
) -> _BoundedAutoembeddingTraining:
    """Backpropagate and reduce each production C-to-H-to-C span immediately."""

    document_count = packet.rows.document_offsets.shape[0] - 1
    target_row_counts = torch.bincount(
        packet.rows.document_ids,
        minlength=document_count,
    )
    target_scalar_counts = packet.rows.document_offsets.new_zeros(
        document_count
    ).index_add(
        0,
        packet.rows.document_ids,
        packet.rows.valid_counts,
    )
    scaled_objective_parts = []
    error_parts = []
    row_count = packet.rows.values.shape[0]
    for row_start in range(0, row_count, row_capacity):
        row_stop = min(row_count, row_start + row_capacity)
        row_positions = torch.arange(
            row_start,
            row_stop,
            dtype=torch.int64,
            device=packet.rows.values.device,
        )
        normalized_span = autoembed_normalized_task_basis_row_span(
            model,
            packet,
            row_positions,
        )
        reconstruction_positions = torch.arange(
            row_positions.shape[0],
            dtype=torch.int64,
            device=row_positions.device,
        )
        span_error = task_basis_population_normalized_row_error_at_positions(
            packet.rows,
            normalized_span,
            packet.content_layout,
            row_positions,
            reconstruction_positions,
            target_row_counts,
            target_scalar_counts,
        )
        span_objective = (
            span_error.differentiable_normalized_squared_error
            / span_error.target_scalar_counts.clamp_min(1).to(
                span_error.differentiable_normalized_squared_error.dtype
            )
        ).sum()
        scaled_span_objective = objective_scale * span_objective
        scaled_span_objective.backward()
        gradient_accumulator.accumulate()
        scaled_objective_parts.append(scaled_span_objective.detach())
        error_parts.append(
            TaskBasisNormalizedRowError(
                normalized_target_squared_sum=(
                    span_error.normalized_target_squared_sum.detach()
                ),
                normalized_reconstruction_squared_sum=(
                    span_error.normalized_reconstruction_squared_sum.detach()
                ),
                normalized_squared_error=(
                    span_error.normalized_squared_error.detach()
                ),
                differentiable_normalized_squared_error=(
                    span_error.differentiable_normalized_squared_error.detach()
                ),
                matched_row_counts=span_error.matched_row_counts.detach(),
                matched_scalar_counts=(
                    span_error.matched_scalar_counts.detach()
                ),
                target_row_counts=span_error.target_row_counts.detach(),
                target_scalar_counts=(
                    span_error.target_scalar_counts.detach()
                ),
                reconstruction_row_counts=(
                    span_error.reconstruction_row_counts.detach()
                ),
                reconstruction_scalar_counts=(
                    span_error.reconstruction_scalar_counts.detach()
                ),
            )
        )
        del normalized_span, span_error, span_objective
        del scaled_span_objective
    match tuple(error_parts):
        case ():
            zero_float = packet.rows.values.new_zeros(
                document_count,
                dtype=torch.float32,
            )
            zero_energy = packet.rows.values.new_zeros(
                document_count,
                dtype=torch.float64,
            )
            zero_count = packet.rows.document_offsets.new_zeros(
                document_count
            )
            error = TaskBasisNormalizedRowError(
                normalized_target_squared_sum=zero_energy,
                normalized_reconstruction_squared_sum=zero_energy.clone(),
                normalized_squared_error=zero_energy.clone(),
                differentiable_normalized_squared_error=zero_float,
                matched_row_counts=zero_count,
                matched_scalar_counts=zero_count.clone(),
                target_row_counts=target_row_counts,
                target_scalar_counts=target_scalar_counts,
                reconstruction_row_counts=zero_count.clone(),
                reconstruction_scalar_counts=zero_count.clone(),
            )
        case parts:
            error = TaskBasisNormalizedRowError(
                normalized_target_squared_sum=torch.stack(
                    tuple(
                        part.normalized_target_squared_sum for part in parts
                    )
                ).sum(0),
                normalized_reconstruction_squared_sum=torch.stack(
                    tuple(
                        part.normalized_reconstruction_squared_sum
                        for part in parts
                    )
                ).sum(0),
                normalized_squared_error=torch.stack(
                    tuple(part.normalized_squared_error for part in parts)
                ).sum(0),
                differentiable_normalized_squared_error=torch.stack(
                    tuple(
                        part.differentiable_normalized_squared_error
                        for part in parts
                    )
                ).sum(0),
                matched_row_counts=torch.stack(
                    tuple(part.matched_row_counts for part in parts)
                ).sum(0),
                matched_scalar_counts=torch.stack(
                    tuple(part.matched_scalar_counts for part in parts)
                ).sum(0),
                target_row_counts=target_row_counts,
                target_scalar_counts=target_scalar_counts,
                reconstruction_row_counts=torch.stack(
                    tuple(part.reconstruction_row_counts for part in parts)
                ).sum(0),
                reconstruction_scalar_counts=torch.stack(
                    tuple(
                        part.reconstruction_scalar_counts for part in parts
                    )
                ).sum(0),
            )
    return _BoundedAutoembeddingTraining(
        error=error,
        scaled_objective_parts=tuple(scaled_objective_parts),
    )


def _train_bounded_epsilon_ztc(
    model,
    prepared_encoding,
    workspace,
    gradient_accumulator,
    *,
    physical_row_capacity: int,
    objective_scale: float,
) -> _BoundedEpsilonZTCTraining:
    """Backpropagate each candidate/KV carrier and release every H graph."""

    relation = prepared_encoding.epsilon_ztc.relation
    candidate_count = relation.sequence.candidates.edge_positions.shape[0]
    field_reference = relation.targets.log_critical_epsilon
    shallow_log_critical = field_reference.new_empty(candidate_count)
    shallow_precision = field_reference.new_empty(candidate_count)
    deep_log_critical = field_reference.new_empty(candidate_count)
    deep_precision = field_reference.new_empty(candidate_count)
    scaled_objective_parts = []
    dependency_replay_physical_row_counts = []
    spans = epsilon_ztc_candidate_execution_spans(
        model,
        prepared_encoding,
        physical_row_capacity=physical_row_capacity,
    )
    for span in spans:
        with torch.no_grad():
            deep_states = encode_deep_epsilon_ztc_candidate_span(
                model,
                prepared_encoding,
                span,
                workspace,
            )
        dependency_row_count = (
            span.deep_recompute_span.input_logical_positions.shape[0]
        )
        dependency_replay_physical_row_counts.append(dependency_row_count)
        deep_state_leaf = deep_states.detach().requires_grad_(True)
        deep = estimate_deep_epsilon_ztc_candidate_span(
            model,
            prepared_encoding,
            span,
            deep_state_leaf,
        )
        deep_objective = epsilon_ztc_deep_span_objective(
            deep,
            relation,
            span.candidate_positions,
        )
        scaled_deep_objective = objective_scale * deep_objective
        scaled_deep_objective.backward()
        gradient_accumulator.accumulate()
        match deep_state_leaf.grad:
            case None:
                deep_state_cotangent = torch.zeros_like(deep_state_leaf)
            case gradient:
                deep_state_cotangent = gradient.detach()
        deep_detached = ContinuousEpsilonZTCField(
            deep.log_critical_epsilon.detach(),
            deep.positive_precision.detach(),
        )
        deep_log_critical.index_copy_(
            0,
            span.candidate_positions,
            deep_detached.log_critical_epsilon,
        )
        deep_precision.index_copy_(
            0,
            span.candidate_positions,
            deep_detached.positive_precision,
        )
        scaled_objective_parts.append(scaled_deep_objective.detach())
        del deep_states, deep_state_leaf, deep, deep_objective
        del scaled_deep_objective

        replayed_deep_states = encode_deep_epsilon_ztc_candidate_span(
            model,
            prepared_encoding,
            span,
            workspace,
        )
        dependency_replay_physical_row_counts.append(dependency_row_count)
        torch.autograd.backward(
            replayed_deep_states,
            deep_state_cotangent,
        )
        gradient_accumulator.accumulate()
        del replayed_deep_states, deep_state_cotangent

        shallow = execute_shallow_epsilon_ztc_candidate_span(
            model,
            prepared_encoding,
            span,
        )
        shallow_objective = epsilon_ztc_shallow_span_objective(
            shallow,
            deep_detached,
            relation,
            span.candidate_positions,
        )
        scaled_shallow_objective = objective_scale * shallow_objective
        scaled_shallow_objective.backward()
        gradient_accumulator.accumulate()
        shallow_log_critical.index_copy_(
            0,
            span.candidate_positions,
            shallow.log_critical_epsilon.detach(),
        )
        shallow_precision.index_copy_(
            0,
            span.candidate_positions,
            shallow.positive_precision.detach(),
        )
        scaled_objective_parts.append(scaled_shallow_objective.detach())
        del shallow, shallow_objective, scaled_shallow_objective
        del deep_detached
    return _BoundedEpsilonZTCTraining(
        shallow=ContinuousEpsilonZTCField(
            shallow_log_critical,
            shallow_precision,
        ),
        deep=ContinuousEpsilonZTCField(
            deep_log_critical,
            deep_precision,
        ),
        scaled_objective_parts=tuple(scaled_objective_parts),
        dependency_replay_physical_row_counts=tuple(
            dependency_replay_physical_row_counts
        ),
    )


def _microbatch_document_training_round(
    model,
    document,
    gradient_accumulator,
    microbatch_ordinal: int,
    gradient_accumulation_microbatch_count: int,
    physical_row_capacity: int,
    optimizer_router_load_counts: TaskBasisOptimizerRouterLoadCounts,
    coefficient_value_weight: float,
    coefficient_autoembedding_weight: float,
    realized_support_weight: float,
    intrinsic_sparsity_field_weight: float,
    epsilon_ztc_estimator_weight: float,
    metadata_rvq_weight: float,
) -> tuple[torch.Tensor, _DocumentSweepResult, int]:
    """Run one header-once document and its bounded complete decoder stream."""

    full = document.prepared
    packet = full.encoder
    prepared_encoding = prepare_task_basis_document_encoding(model, packet)
    workspace = task_basis_document_execution_workspace(
        model,
        prepared_encoding,
        physical_row_capacity=physical_row_capacity,
    )
    reset_task_basis_execution_router_load_counts_(workspace)
    objective_parts = []
    objective_denominator = float(gradient_accumulation_microbatch_count)
    metadata = prepared_encoding.metadata_tokens
    intrinsic_loss, realized_loss = (
        metadata.sparsity_metric_columns[:, :2].sum(0).unbind(0)
    )
    metadata_objective = (
        realized_support_weight * realized_loss
        + intrinsic_sparsity_field_weight * intrinsic_loss
        + metadata_rvq_weight
        * (
            metadata.geometry_rvq_fit_contribution
            + metadata.graph_field_rvq_fit_contribution
        )
    )
    scaled_metadata_objective = metadata_objective / objective_denominator
    scaled_metadata_objective.backward()
    gradient_accumulator.accumulate()
    objective_parts.append(scaled_metadata_objective.detach())
    del metadata_objective, scaled_metadata_objective

    with torch.no_grad():
        encoder_physical_row_counts = (
            execute_task_basis_encoder_logical_receipt(
                model,
                prepared_encoding,
                physical_row_capacity=physical_row_capacity,
                workspace=workspace.encoder,
            )
        )
        epsilon_ztc_encoder_physical_row_counts = (
            execute_epsilon_ztc_encoder_logical_receipt(
                model,
                prepared_encoding,
                physical_row_capacity=physical_row_capacity,
                workspace=workspace.epsilon_ztc_encoder,
            )
        )
    bounded_epsilon_ztc = _train_bounded_epsilon_ztc(
        model,
        prepared_encoding,
        workspace.epsilon_ztc_encoder,
        gradient_accumulator,
        physical_row_capacity=physical_row_capacity,
        objective_scale=(
            epsilon_ztc_estimator_weight / objective_denominator
        ),
    )
    objective_parts.extend(bounded_epsilon_ztc.scaled_objective_parts)
    encoding_execution = finalize_task_basis_document_encoding(
        model,
        prepared_encoding,
        bounded_epsilon_ztc.shallow,
        bounded_epsilon_ztc.deep,
        encoder_physical_row_counts=encoder_physical_row_counts,
        epsilon_ztc_encoder_physical_row_counts=(
            epsilon_ztc_encoder_physical_row_counts
        ),
    )
    encoder_output = encoding_execution.encoder
    execution_stream_ordinals = [
        packet.rows.document_offsets.new_tensor(stream_ordinal)
        for stream_ordinal, row_counts in enumerate(
            (
                encoding_execution.encoder_physical_row_counts,
                encoding_execution.epsilon_ztc_encoder_physical_row_counts,
            )
        )
        for _ in row_counts
    ]
    execution_stream_span_ordinals = [
        packet.rows.document_offsets.new_tensor(span_ordinal)
        for row_counts in (
            encoding_execution.encoder_physical_row_counts,
            encoding_execution.epsilon_ztc_encoder_physical_row_counts,
        )
        for span_ordinal in range(len(row_counts))
    ]
    requested_row_capacities = [
        packet.rows.document_offsets.new_tensor(physical_row_capacity)
        for row_counts in (
            encoding_execution.encoder_physical_row_counts,
            encoding_execution.epsilon_ztc_encoder_physical_row_counts,
        )
        for _ in row_counts
    ]
    physical_input_row_counts = [
        packet.rows.document_offsets.new_tensor(row_count)
        for row_counts in (
            encoding_execution.encoder_physical_row_counts,
            encoding_execution.epsilon_ztc_encoder_physical_row_counts,
        )
        for row_count in row_counts
    ]
    for replay_span_ordinal, row_count in enumerate(
        bounded_epsilon_ztc.dependency_replay_physical_row_counts
    ):
        execution_stream_ordinals.append(
            packet.rows.document_offsets.new_tensor(
                _EXECUTION_STREAM_NAMES.index(
                    "epsilon_ztc_dependency_replay"
                )
            )
        )
        execution_stream_span_ordinals.append(
            packet.rows.document_offsets.new_tensor(replay_span_ordinal)
        )
        requested_row_capacities.append(
            packet.rows.document_offsets.new_tensor(physical_row_capacity)
        )
        physical_input_row_counts.append(
            packet.rows.document_offsets.new_tensor(row_count)
        )

    bounded_autoembedding = _train_bounded_production_autoembedding(
        model,
        packet,
        gradient_accumulator,
        row_capacity=physical_row_capacity,
        objective_scale=(
            coefficient_autoembedding_weight / objective_denominator
        ),
    )
    objective_parts.extend(bounded_autoembedding.scaled_objective_parts)
    autoembedding_error = bounded_autoembedding.error
    autoembedding_exact = (
        autoembedding_error.matched_row_counts.eq(
            autoembedding_error.target_row_counts
        )
        & autoembedding_error.matched_row_counts.eq(
            autoembedding_error.reconstruction_row_counts
        )
        & autoembedding_error.matched_scalar_counts.eq(
            autoembedding_error.target_scalar_counts
        )
        & autoembedding_error.matched_scalar_counts.eq(
            autoembedding_error.reconstruction_scalar_counts
        )
    )
    match bool(autoembedding_exact.all().detach().to("cpu")):
        case True:
            pass
        case False:
            raise ValueError(
                "production autoembedding did not retain the exact selected "
                "coefficient relation: "
                f"matched rows={autoembedding_error.matched_row_counts.tolist()}, "
                f"target rows={autoembedding_error.target_row_counts.tolist()}, "
                "reconstruction rows="
                f"{autoembedding_error.reconstruction_row_counts.tolist()}, "
                "matched scalars="
                f"{autoembedding_error.matched_scalar_counts.tolist()}, "
                "target scalars="
                f"{autoembedding_error.target_scalar_counts.tolist()}, "
                "reconstruction scalars="
                f"{autoembedding_error.reconstruction_scalar_counts.tolist()}"
            )
    prepared_decoding = prepare_task_basis_document_decoding(
        encoder_output,
    )
    header_token_count = int(
        prepared_decoding.header_document_offsets.diff()[0]
        .detach()
        .to("cpu")
    )
    complete_row_count = prepared_decoding.complete_layout.addresses.shape[0]
    decoder_logical_positions = torch.arange(
        header_token_count + complete_row_count,
        dtype=torch.int64,
        device=packet.rows.values.device,
    )
    schedule = task_basis_document_continuation_schedule(
        decoder_logical_positions,
        header_token_count=header_token_count,
        body_row_count=complete_row_count,
        physical_row_capacity=physical_row_capacity,
        layer_count=model.decoder.backbone.config.num_layers,
        local_window=model.decoder.backbone.config.context_length,
    )
    decoder_span_count = schedule.owned_body_starts.shape[0]
    receipts = allocate_task_basis_document_receipt_relation(
        full.target.complete_rows.values,
        prepared_decoding.complete_layout,
        decoder_span_count,
    )
    complete_document_row_counts = (
        full.target.complete_rows.document_offsets.diff()
    )
    complete_document_scalar_counts = (
        complete_document_row_counts.new_zeros(
            complete_document_row_counts.shape
        ).index_add(
            0,
            full.target.complete_rows.document_ids,
            full.target.complete_rows.valid_counts,
        )
    )
    encoder_dependency_execution_ordinal = 0
    for span_ordinal in range(decoder_span_count):
        continuation = task_basis_document_continuation_span(
            decoder_logical_positions,
            schedule,
            span_ordinal,
        )
        causal_span = packed_causal_recompute_span(
            continuation.available_logical_positions,
            continuation.owned_logical_positions,
            layer_count=model.decoder.backbone.config.num_layers,
            local_window=model.decoder.backbone.config.context_length,
        )
        dependency_spans = task_basis_decoder_encoder_dependency_spans(
            model,
            prepared_encoding,
            prepared_decoding,
            causal_span,
            physical_row_capacity=physical_row_capacity,
        )
        dependency_latent_parts = []
        dependency_body_position_parts = []
        with torch.no_grad():
            for dependency_span in dependency_spans:
                encoded_dependency = encode_task_basis_content_dependencies(
                    model,
                    prepared_encoding,
                    dependency_span.encoder_content_row_positions,
                    workspace.encoder,
                )
                dependency_latent_parts.append(
                    encoded_dependency.content_latents.detach()
                )
                dependency_body_position_parts.append(
                    dependency_span.decoder_body_positions
                )
                execution_stream_ordinals.append(
                    packet.rows.document_offsets.new_tensor(
                        _EXECUTION_STREAM_NAMES.index(
                            "encoder_dependency_replay"
                        )
                    )
                )
                execution_stream_span_ordinals.append(
                    packet.rows.document_offsets.new_tensor(
                        encoder_dependency_execution_ordinal
                    )
                )
                requested_row_capacities.append(
                    packet.rows.document_offsets.new_tensor(
                        physical_row_capacity
                    )
                )
                physical_input_row_counts.append(
                    packet.rows.document_offsets.new_tensor(
                        encoded_dependency.physical_input_row_count
                    )
                )
                encoder_dependency_execution_ordinal += 1
        match tuple(dependency_latent_parts):
            case ():
                selected_content_latents = (
                    model.decoder.metadata_embedding.embedding.weight.new_empty(
                        (0, model.config.latent_dim)
                    )
                )
                selected_decoder_body_positions = (
                    causal_span.input_logical_positions.new_empty(0)
                )
            case latent_parts:
                selected_content_latents = torch.cat(latent_parts)
                selected_decoder_body_positions = torch.cat(
                    tuple(dependency_body_position_parts)
                )
        decoder_content_leaf = (
            selected_content_latents.detach().requires_grad_(True)
        )
        decoder_output = decode_task_basis_document_span(
            model,
            prepared_decoding,
            causal_span,
            workspace.decoder,
            decoder_content_leaf,
            selected_decoder_body_positions,
        )
        coefficient_error = task_basis_complete_population_normalized_span_error(
            full.target.complete_rows,
            decoder_output.normalized_rows,
            prepared_decoding.complete_layout,
            complete_document_row_counts,
            complete_document_scalar_counts,
        )
        coefficient_objective = (
            coefficient_error.differentiable_normalized_squared_error
            / coefficient_error.target_scalar_counts.clamp_min(1).to(
                coefficient_error.differentiable_normalized_squared_error.dtype
            )
        ).sum()
        scaled_coefficient_objective = (
            coefficient_value_weight * coefficient_objective
        ) / float(
            gradient_accumulation_microbatch_count
        )
        scaled_coefficient_objective.backward()
        gradient_accumulator.accumulate()
        objective_parts.append(scaled_coefficient_objective.detach())
        match decoder_content_leaf.grad:
            case None:
                decoder_content_cotangent = torch.zeros_like(
                    decoder_content_leaf
                )
            case gradient:
                decoder_content_cotangent = gradient.detach()
        accumulate_task_basis_document_span_receipt_relation(
            receipts,
            span_ordinal,
            continuation.owned_body_row_positions,
            decoder_output.rows._replace(
                values=decoder_output.rows.values.detach()
            ),
        )
        requested_row_capacities.append(
            packet.rows.document_offsets.new_tensor(physical_row_capacity)
        )
        physical_input_row_counts.append(
            packet.rows.document_offsets.new_tensor(
                causal_span.input_logical_positions.shape[0]
            )
        )
        execution_stream_ordinals.append(
            packet.rows.document_offsets.new_tensor(
                _EXECUTION_STREAM_NAMES.index("decoder")
            )
        )
        execution_stream_span_ordinals.append(
            packet.rows.document_offsets.new_tensor(span_ordinal)
        )
        dependency_start = 0
        for dependency_span in dependency_spans:
            dependency_stop = (
                dependency_start
                + dependency_span.encoder_content_row_positions.shape[0]
            )
            encoded_dependency = encode_task_basis_content_dependencies(
                model,
                prepared_encoding,
                dependency_span.encoder_content_row_positions,
                workspace.encoder,
            )
            torch.autograd.backward(
                encoded_dependency.content_latents,
                decoder_content_cotangent[
                    dependency_start:dependency_stop
                ],
            )
            gradient_accumulator.accumulate()
            execution_stream_ordinals.append(
                packet.rows.document_offsets.new_tensor(
                    _EXECUTION_STREAM_NAMES.index(
                        "encoder_dependency_replay"
                    )
                )
            )
            execution_stream_span_ordinals.append(
                packet.rows.document_offsets.new_tensor(
                    encoder_dependency_execution_ordinal
                )
            )
            requested_row_capacities.append(
                packet.rows.document_offsets.new_tensor(
                    physical_row_capacity
                )
            )
            physical_input_row_counts.append(
                packet.rows.document_offsets.new_tensor(
                    encoded_dependency.physical_input_row_count
                )
            )
            encoder_dependency_execution_ordinal += 1
            dependency_start = dependency_stop
            del encoded_dependency
        del continuation, causal_span, decoder_output, coefficient_error
        del coefficient_objective, scaled_coefficient_objective
        del dependency_spans, dependency_latent_parts
        del dependency_body_position_parts, selected_content_latents
        del selected_decoder_body_positions, decoder_content_leaf
        del decoder_content_cotangent
    accumulate_task_basis_optimizer_router_load_counts_(
        optimizer_router_load_counts,
        workspace,
    )
    reconstruction = materialize_task_basis_document_rows(
        receipts,
        prepared_decoding.complete_layout,
    )
    relation = _retained_document_metric_relation(
        document.source_case,
        full,
        encoder_output,
        prepared_decoding.metadata,
        reconstruction,
    )
    result = _DocumentSweepResult(
        microbatch_ordinal=microbatch_ordinal,
        member_name=document.member_name,
        source_identity=document.source_identity,
        decoder_span_count=decoder_span_count,
        complete_row_count=(
            prepared_decoding.complete_layout.document_offsets.diff()[0]
            .detach()
        ),
        conditioning_row_count=packet.rows.document_offsets.diff()[0].detach(),
        conditioning_scalar_count=packet.rows.valid_counts.sum().detach(),
        shared_policy_row_budget=full.policy_row_budgets[0].detach(),
        relation=relation,
        autoembedding_error=autoembedding_error,
        execution_stream_ordinals=tuple(execution_stream_ordinals),
        execution_stream_span_ordinals=tuple(
            execution_stream_span_ordinals
        ),
        requested_row_capacities=tuple(requested_row_capacities),
        physical_input_row_counts=tuple(physical_input_row_counts),
    )
    return (
        torch.stack(tuple(objective_parts)).sum(),
        result,
        len(physical_input_row_counts),
    )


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


def _concatenate_normalized_row_errors(
    errors: tuple[TaskBasisNormalizedRowError, ...],
) -> TaskBasisNormalizedRowError:
    """Concatenate compact per-document autoembedding sufficient statistics."""

    match errors:
        case ():
            raise ValueError("cannot concatenate an empty row-error relation")
        case _:
            return TaskBasisNormalizedRowError(
                normalized_target_squared_sum=torch.cat(
                    tuple(
                        error.normalized_target_squared_sum for error in errors
                    )
                ),
                normalized_reconstruction_squared_sum=torch.cat(
                    tuple(
                        error.normalized_reconstruction_squared_sum
                        for error in errors
                    )
                ),
                normalized_squared_error=torch.cat(
                    tuple(error.normalized_squared_error for error in errors)
                ),
                differentiable_normalized_squared_error=torch.cat(
                    tuple(
                        error.differentiable_normalized_squared_error
                        for error in errors
                    )
                ),
                matched_row_counts=torch.cat(
                    tuple(error.matched_row_counts for error in errors)
                ),
                matched_scalar_counts=torch.cat(
                    tuple(error.matched_scalar_counts for error in errors)
                ),
                target_row_counts=torch.cat(
                    tuple(error.target_row_counts for error in errors)
                ),
                target_scalar_counts=torch.cat(
                    tuple(error.target_scalar_counts for error in errors)
                ),
                reconstruction_row_counts=torch.cat(
                    tuple(
                        error.reconstruction_row_counts for error in errors
                    )
                ),
                reconstruction_scalar_counts=torch.cat(
                    tuple(
                        error.reconstruction_scalar_counts
                        for error in errors
                    )
                ),
            )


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
                        decoder_span_counts=tuple(
                            document.decoder_span_count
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
                        autoembedding_error=_concatenate_normalized_row_errors(
                            tuple(
                                document.autoembedding_error
                                for document in member_documents
                            )
                        ),
                        execution_stream_ordinals=tuple(
                            document.execution_stream_ordinals
                            for document in member_documents
                        ),
                        execution_stream_span_ordinals=tuple(
                            document.execution_stream_span_ordinals
                            for document in member_documents
                        ),
                        requested_row_capacities=tuple(
                            document.requested_row_capacities
                            for document in member_documents
                        ),
                        physical_input_row_counts=tuple(
                            document.physical_input_row_counts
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
        error = sweep.autoembedding_error
        row_counts = error.matched_row_counts.to(torch.float64)
        scalar_counts = error.matched_scalar_counts.to(torch.float64)
        target_squared_sum = error.normalized_target_squared_sum.to(
            torch.float64
        )
        output_squared_sum = (
            error.normalized_reconstruction_squared_sum.to(torch.float64)
        )
        squared_error_sum = error.normalized_squared_error.to(torch.float64)
        denominator = scalar_counts.clamp_min(1.0)
        defined = scalar_counts.gt(0)
        undefined = scalar_counts.new_full(scalar_counts.shape, torch.nan)
        target_rms = torch.where(
            defined,
            torch.sqrt(target_squared_sum / denominator),
            undefined,
        )
        output_rms = torch.where(
            defined,
            torch.sqrt(output_squared_sum / denominator),
            undefined,
        )
        autoembedding_mse = squared_error_sum / denominator
        reported_autoembedding_mse = torch.where(
            defined,
            autoembedding_mse,
            undefined,
        )
        error_to_target_energy = torch.where(
            defined & target_squared_sum.gt(0),
            squared_error_sum / target_squared_sum.clamp_min(
                torch.finfo(torch.float64).tiny
            ),
            undefined,
        )
        tables.append(
            TaskMetricTable(
                name=f"{sweep.member_name}.autoembedding_loss_coordinates",
                axis_names=("source_identity",),
                axis_coordinates=(
                    error.normalized_squared_error.new_tensor(
                        sweep.source_identities,
                        dtype=torch.int64,
                    )[:, None]
                ),
                metric_names=(
                    "selected_autoembedding_matched_coefficient_rows",
                    "selected_autoembedding_matched_coefficient_scalars",
                    "selected_autoembedding_target_normalized_coefficient_squared_sum_before_c_out",
                    "selected_autoembedding_output_normalized_coefficient_squared_sum_before_c_out",
                    "selected_autoembedding_normalized_coefficient_squared_error_sum_before_c_out",
                    "selected_autoembedding_target_normalized_coefficient_rms_before_c_out",
                    "selected_autoembedding_output_normalized_coefficient_rms_before_c_out",
                    "selected_autoembedding_normalized_coefficient_mse_before_c_out",
                    "selected_autoembedding_normalized_coefficient_error_to_target_energy_ratio_before_c_out",
                ),
                metric_columns=torch.stack(
                    (
                        row_counts,
                        scalar_counts,
                        target_squared_sum,
                        output_squared_sum,
                        squared_error_sum,
                        target_rms,
                        output_rms,
                        reported_autoembedding_mse,
                        error_to_target_energy,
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
    gradient_accumulator,
    microbatch_selections,
    policy,
    physical_row_capacity: int,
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
    physical_backbone_call_count = 0
    microbatch_count = len(microbatch_selections)
    optimizer_router_load_counts = (
        allocate_task_basis_optimizer_router_load_counts(
            model,
            device,
        )
    )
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
        )
        preparation_seconds += time.perf_counter() - preparation_started
        objective_part, document_sweep, model_call_count = (
            _microbatch_document_training_round(
                model,
                document,
                gradient_accumulator,
                selection.microbatch_ordinal,
                microbatch_count,
                physical_row_capacity,
                optimizer_router_load_counts,
                coefficient_value_weight,
                coefficient_autoembedding_weight,
                realized_support_weight,
                intrinsic_sparsity_field_weight,
                epsilon_ztc_estimator_weight,
                metadata_rvq_weight,
            )
        )
        objective_parts.append(objective_part)
        document_sweeps.append(document_sweep)
        physical_backbone_call_count += model_call_count
        del document, document_sweep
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
        physical_backbone_call_count=physical_backbone_call_count,
        preparation_seconds=preparation_seconds,
        optimizer_router_load_counts=optimizer_router_load_counts,
    )


def _training_document_execution_table(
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
    physical_input_row_counts = torch.stack(
        tuple(
            value
            for document_values in sweep.physical_input_row_counts
            for value in document_values
        )
    ).to(torch.int64)
    complete = torch.stack(sweep.complete_row_counts).to(torch.int64)
    span_counts = requested.new_tensor(
        tuple(len(values) for values in sweep.requested_row_capacities)
    )
    document_ordinals = torch.repeat_interleave(
        torch.arange(
            span_counts.shape[0],
            dtype=torch.int64,
            device=requested.device,
        ),
        span_counts,
    )
    stream_ordinals = torch.stack(
        tuple(
            value
            for document_values in sweep.execution_stream_ordinals
            for value in document_values
        )
    ).to(torch.int64)
    stream_span_ordinals = torch.stack(
        tuple(
            value
            for document_values in sweep.execution_stream_span_ordinals
            for value in document_values
        )
    ).to(torch.int64)
    return TaskMetricTable(
        name=f"{member_name}.training_document_continuation",
        axis_names=(
            "logical_document_ordinal",
            "stream_ordinal",
            "stream_span_ordinal",
            "requested_physical_row_capacity",
            "physical_input_row_count",
            "complete_document_row_count",
        ),
        axis_coordinates=torch.stack(
            (
                document_ordinals,
                stream_ordinals,
                stream_span_ordinals,
                requested,
                physical_input_row_counts,
                torch.repeat_interleave(complete, span_counts),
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
        document_execution = _training_document_execution_table(
            sweep.member_name,
            sweep,
        )
        policy_response = _training_policy_response_table(
            sweep.member_name,
            sweep,
        )
        tables.extend(relation.tables)
        tables.append(loss_coordinates)
        tables.append(document_execution)
        tables.append(policy_response)
        retained_population_tables.append(loss_coordinates.name)
        retained_population_tables.append(document_execution.name)
        retained_population_tables.append(policy_response.name)
        member_layouts.append(
            _TrainingTelemetryMemberLayout(
                name=sweep.member_name,
                task_table_count=len(relation.tables),
                retained_population_tables=(
                    relation.retained_population_tables
                ),
                physical_span_counts=tuple(
                    len(values) for values in sweep.requested_row_capacities
                ),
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
        document_execution = remaining[layout.task_table_count + 1]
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
                document_execution=document_execution,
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


def _ragged_document_execution_values(
    table: TaskMetricTableHostReceipt,
    span_counts: tuple[int, ...],
    coordinate_position: int,
) -> list[list[int]]:
    values = table.axis_coordinates[:, coordinate_position]
    return [
        values[
            sum(span_counts[:document_ordinal])
            : sum(span_counts[: document_ordinal + 1])
        ].tolist()
        for document_ordinal, _span_count in enumerate(span_counts)
    ]


def _document_execution_values(
    table: TaskMetricTableHostReceipt,
    span_counts: tuple[int, ...],
    coordinate_position: int,
) -> list[int]:
    values = table.axis_coordinates[:, coordinate_position]
    return [
        int(values[sum(span_counts[:document_ordinal])])
        for document_ordinal, _span_count in enumerate(span_counts)
    ]


def _physical_continuation_work(
    physical_input_row_counts: tuple[int, ...],
) -> dict[str, int]:
    match physical_input_row_counts:
        case ():
            return {
                "span_count": 0,
                "physical_input_row_total": 0,
                "physical_input_row_high_water": 0,
            }
        case counts:
            return {
                "span_count": len(counts),
                "physical_input_row_total": sum(counts),
                "physical_input_row_high_water": max(counts),
            }


def _physical_continuation_receipts(
    table: TaskMetricTableHostReceipt,
    span_counts: tuple[int, ...],
    source_identities: tuple[int, ...],
) -> list[dict[str, object]]:
    stream_position = table.axis_names.index("stream_ordinal")
    input_row_position = table.axis_names.index("physical_input_row_count")
    stream_ordinals = table.axis_coordinates[:, stream_position]
    physical_input_row_counts = table.axis_coordinates[:, input_row_position]
    receipts = []
    span_begin = 0
    for source_identity, span_count in zip(
        source_identities,
        span_counts,
        strict=True,
    ):
        span_end = span_begin + span_count
        document_stream_ordinals = stream_ordinals[span_begin:span_end]
        document_physical_input_row_counts = physical_input_row_counts[
            span_begin:span_end
        ]
        continuations = {}
        for stream_ordinal, stream_name in enumerate(_EXECUTION_STREAM_NAMES):
            selected = document_physical_input_row_counts[
                document_stream_ordinals.eq(stream_ordinal)
            ]
            continuations[stream_name] = _physical_continuation_work(
                tuple(int(value) for value in selected.tolist())
            )
        receipts.append(
            {
                "source_identity": source_identity,
                "physical_continuations": continuations,
            }
        )
        span_begin = span_end
    return receipts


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
                    "complete_header_once_per_logical_document"
                ),
                "logical_source_preparation": (
                    "once_per_uniformly_sampled_ragged_microbatch"
                ),
                "decoder_span_counts": list(sweep.decoder_span_counts),
                "physical_span_counts": [
                    len(values) for values in sweep.requested_row_capacities
                ],
                "full_document_receipts": "exactly_once",
            }
        )
    preparation_seconds = logical_update.preparation_seconds
    return _TrainingTelemetryEnvelope(
        record={
            "format": TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
            "step": step,
            "training_seconds": training_seconds,
            "presented_documents": presented,
            "training_objective_semantics": (
                "population_normalized_coefficient_and_autoembedding_error_"
                "before_c_out_with_exhaustive_owned_span_reduction"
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
                "decoder_continuation_span_count": sum(
                    sum(sweep.decoder_span_counts)
                    for sweep in logical_update.member_sweeps
                ),
                "physical_backbone_call_count": (
                    logical_update.physical_backbone_call_count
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


def _host_metric_column(
    table: TaskMetricTableHostReceipt,
    metric_name: str,
) -> torch.Tensor:
    """Select one declared compact host-arrival metric column by name."""

    return table.metric_columns[:, table.metric_names.index(metric_name)]


def _autoembedding_energy_receipt(
    table: TaskMetricTableHostReceipt,
) -> dict[str, float | int | None]:
    """Reduce per-document normalized moments to one source receipt."""

    scalar_counts = _host_metric_column(
        table,
        "selected_autoembedding_matched_coefficient_scalars",
    ).to(torch.float64)
    target_squared_sum = _host_metric_column(
        table,
        "selected_autoembedding_target_normalized_coefficient_squared_sum_before_c_out",
    ).to(torch.float64)
    output_squared_sum = _host_metric_column(
        table,
        "selected_autoembedding_output_normalized_coefficient_squared_sum_before_c_out",
    ).to(torch.float64)
    squared_error_sum = _host_metric_column(
        table,
        "selected_autoembedding_normalized_coefficient_squared_error_sum_before_c_out",
    ).to(torch.float64)
    nonempty = scalar_counts.gt(0)
    finite = (
        torch.isfinite(target_squared_sum[nonempty]).all()
        & torch.isfinite(output_squared_sum[nonempty]).all()
        & torch.isfinite(squared_error_sum[nonempty]).all()
    )
    total_scalar_count = int(scalar_counts.sum())
    match int(nonempty.sum()), bool(finite):
        case 0, _:
            return {
                "selected_autoembedding_matched_coefficient_scalars": 0,
                "selected_autoembedding_target_normalized_coefficient_squared_sum_before_c_out": None,
                "selected_autoembedding_output_normalized_coefficient_squared_sum_before_c_out": None,
                "selected_autoembedding_normalized_coefficient_squared_error_sum_before_c_out": None,
                "selected_autoembedding_target_normalized_coefficient_rms_before_c_out": None,
                "selected_autoembedding_output_normalized_coefficient_rms_before_c_out": None,
                "selected_autoembedding_normalized_coefficient_mse_before_c_out": None,
                "selected_autoembedding_normalized_coefficient_error_to_target_energy_ratio_before_c_out": None,
            }
        case _, True:
            total_target_squared_sum = target_squared_sum[nonempty].sum()
            total_output_squared_sum = output_squared_sum[nonempty].sum()
            total_squared_error_sum = squared_error_sum[nonempty].sum()
            denominator = scalar_counts.new_tensor(total_scalar_count)
            match bool(total_target_squared_sum.gt(0)):
                case True:
                    error_to_target_energy = float(
                        total_squared_error_sum / total_target_squared_sum
                    )
                case False:
                    error_to_target_energy = None
            return {
                "selected_autoembedding_matched_coefficient_scalars": total_scalar_count,
                "selected_autoembedding_target_normalized_coefficient_squared_sum_before_c_out": float(
                    total_target_squared_sum
                ),
                "selected_autoembedding_output_normalized_coefficient_squared_sum_before_c_out": float(
                    total_output_squared_sum
                ),
                "selected_autoembedding_normalized_coefficient_squared_error_sum_before_c_out": float(
                    total_squared_error_sum
                ),
                "selected_autoembedding_target_normalized_coefficient_rms_before_c_out": float(
                    torch.sqrt(total_target_squared_sum / denominator)
                ),
                "selected_autoembedding_output_normalized_coefficient_rms_before_c_out": float(
                    torch.sqrt(total_output_squared_sum / denominator)
                ),
                "selected_autoembedding_normalized_coefficient_mse_before_c_out": float(
                    total_squared_error_sum / denominator
                ),
                "selected_autoembedding_normalized_coefficient_error_to_target_energy_ratio_before_c_out": (
                    error_to_target_energy
                ),
            }
        case _, False:
            return {
                "selected_autoembedding_matched_coefficient_scalars": total_scalar_count,
                "selected_autoembedding_target_normalized_coefficient_squared_sum_before_c_out": None,
                "selected_autoembedding_output_normalized_coefficient_squared_sum_before_c_out": None,
                "selected_autoembedding_normalized_coefficient_squared_error_sum_before_c_out": None,
                "selected_autoembedding_target_normalized_coefficient_rms_before_c_out": None,
                "selected_autoembedding_output_normalized_coefficient_rms_before_c_out": None,
                "selected_autoembedding_normalized_coefficient_mse_before_c_out": None,
                "selected_autoembedding_normalized_coefficient_error_to_target_energy_ratio_before_c_out": None,
            }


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
                _ragged_document_execution_values(
                    member.document_execution,
                    member.layout.physical_span_counts,
                    member.document_execution.axis_names.index(
                        "requested_physical_row_capacity"
                    ),
                )
            ),
            "physical_input_row_counts": (
                _ragged_document_execution_values(
                    member.document_execution,
                    member.layout.physical_span_counts,
                    member.document_execution.axis_names.index(
                        "physical_input_row_count"
                    ),
                )
            ),
            "document_continuation": {
                "stream_names_by_ordinal": {
                    str(stream_ordinal): stream_name
                    for stream_ordinal, stream_name in enumerate(
                        _EXECUTION_STREAM_NAMES
                    )
                },
                "source_identity_receipts": _physical_continuation_receipts(
                    member.document_execution,
                    member.layout.physical_span_counts,
                    tuple(source_receipt["source_identities"]),
                ),
            },
            "complete_row_counts": _document_execution_values(
                member.document_execution,
                member.layout.physical_span_counts,
                member.document_execution.axis_names.index(
                    "complete_document_row_count"
                ),
            ),
            "selected_autoembedding_matched_coefficient_rows": (
                _host_metric_column(
                    member.loss_coordinates,
                    "selected_autoembedding_matched_coefficient_rows",
                )
                .to(torch.int64)
                .tolist()
            ),
            "selected_autoembedding_matched_coefficient_scalars": (
                _host_metric_column(
                    member.loss_coordinates,
                    "selected_autoembedding_matched_coefficient_scalars",
                )
                .to(torch.int64)
                .tolist()
            ),
            "selected_autoembedding_target_normalized_coefficient_squared_sum_before_c_out": (
                _host_metric_column(
                    member.loss_coordinates,
                    "selected_autoembedding_target_normalized_coefficient_squared_sum_before_c_out",
                ).tolist()
            ),
            "selected_autoembedding_output_normalized_coefficient_squared_sum_before_c_out": (
                _host_metric_column(
                    member.loss_coordinates,
                    "selected_autoembedding_output_normalized_coefficient_squared_sum_before_c_out",
                ).tolist()
            ),
            "selected_autoembedding_normalized_coefficient_squared_error_sum_before_c_out": (
                _host_metric_column(
                    member.loss_coordinates,
                    "selected_autoembedding_normalized_coefficient_squared_error_sum_before_c_out",
                ).tolist()
            ),
            "selected_autoembedding_target_normalized_coefficient_rms_before_c_out": (
                _host_metric_column(
                    member.loss_coordinates,
                    "selected_autoembedding_target_normalized_coefficient_rms_before_c_out",
                ).tolist()
            ),
            "selected_autoembedding_output_normalized_coefficient_rms_before_c_out": (
                _host_metric_column(
                    member.loss_coordinates,
                    "selected_autoembedding_output_normalized_coefficient_rms_before_c_out",
                ).tolist()
            ),
            "selected_autoembedding_normalized_coefficient_mse_before_c_out": (
                _host_metric_column(
                    member.loss_coordinates,
                    "selected_autoembedding_normalized_coefficient_mse_before_c_out",
                ).tolist()
            ),
            "selected_autoembedding_normalized_coefficient_error_to_target_energy_ratio_before_c_out": (
                _host_metric_column(
                    member.loss_coordinates,
                    "selected_autoembedding_normalized_coefficient_error_to_target_energy_ratio_before_c_out",
                ).tolist()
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
        "coefficient_autoembedding_energy_by_source": {
            member.layout.name: _autoembedding_energy_receipt(
                member.loss_coordinates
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
            "exact_document_continuation_axes_retained": True,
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
    document_execution = configuration["execution"][
        "task_basis_document_continuation"
    ]
    match document_execution["backbone_activation_recomputation"]:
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
    gradient_accumulator = OverlappedGradientAccumulator(
        model.parameters(),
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
        model,
        gradient_accumulator.gradients(),
        parameter_groups=_optimizer_parameter_groups(
            model,
            optimizer_values,
        ),
        lr=float(optimizer_values["learning_rate"]),
        betas=tuple(float(value) for value in optimizer_values["betas"]),
        eps=float(optimizer_values["epsilon"]),
        weight_decay=float(optimizer_values["weight_decay"]),
    )
    maximum_seconds = float(training["maximum_training_seconds"])
    telemetry_every_steps = int(training["telemetry_every_steps"])
    physical_row_capacity = int(
        document_execution["physical_row_capacity"]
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
            gradient_accumulator.zero()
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
                gradient_accumulator,
                microbatch_selections,
                policy,
                physical_row_capacity,
                coefficient_value_weight,
                coefficient_autoembedding_weight,
                realized_support_weight,
                intrinsic_sparsity_field_weight,
                epsilon_ztc_estimator_weight,
                metadata_rvq_weight,
            )
            gradient_accumulator.finish()
            gradient_norm, gradient_finite = (
                gradient_accumulator.norm_and_finiteness()
            )
            finite_gradient_scale = (
                gradient_norm.new_tensor(
                    float(optimizer_values["maximum_gradient_norm"])
                )
                / gradient_norm.clamp_min(1.0e-12)
            ).clamp_max(1.0)
            gradient_scale = torch.where(
                gradient_finite,
                finite_gradient_scale,
                torch.ones_like(finite_gradient_scale),
            )
            torch._foreach_mul_(
                gradient_accumulator.gradients(),
                gradient_scale,
            )
            learning_rate = _update_wallclock_learning_rate(
                optimizer,
                optimizer_values,
                (time.perf_counter() - started) / maximum_seconds,
            )
            # Every document above has already passed the public exactly-once
            # receipt materializer. This is the sole optimizer boundary.
            install_task_basis_optimizer_router_loads_(
                model,
                logical_update.optimizer_router_load_counts,
            )
            optimizer.step(
                found_inf=(~gradient_finite).to(torch.int32),
            )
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
