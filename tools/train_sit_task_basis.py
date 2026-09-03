"""Train the shared SiT on a source-selected literal task basis."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
import sys
from typing import NamedTuple

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.task_basis_experiment import (
    complete_coefficient_row_pdf_runtime,
    open_task_basis_training_experiment,
)
from codec.sit_configuration_io import LoadedConfiguration, load_configuration
from codec.repository_paths import repository_reference
from codec.task_basis_checkpoint_state import (
    publish_task_basis_checkpoint,
    task_basis_checkpoint_publication,
)
from codec.task_basis_formats import (
    TASK_BASIS_CHECKPOINT_FORMAT,
    TASK_BASIS_MODEL_STATE_SCOPE,
    TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
)
from codec.task_basis_presentation import task_basis_selection_for_step
from codec.task_basis_source_operations import (
    materialize_task_basis_values,
    prepare_task_basis_autoencoding_microbatch,
)
from src.data.header import (
    PackedBasisRows,
    PackedCoefficientPreconditioning,
    coefficient_row_document_scalar_counts,
    task_basis_autoembedding_packet,
    task_basis_population_normalized_span_error,
)
from src.dnn.modules.task_basis_operations import (
    EpsilonZTCFieldExecution,
    TaskBasisPackedForwardSpan,
    TaskBasisOptimizerRouterLoadCounts,
    accumulate_task_basis_optimizer_router_load_counts_,
    allocate_task_basis_optimizer_router_load_counts,
    encode_deep_epsilon_ztc_candidate_span,
    encode_task_basis_content_dependencies,
    epsilon_ztc_candidate_execution_spans,
    estimate_deep_epsilon_ztc_candidate_span,
    execute_packed_task_basis_forward,
    execute_shallow_epsilon_ztc_candidate_span,
    prepare_task_basis_document_encoding,
    install_task_basis_optimizer_router_loads_,
    task_basis_normalized_span_execution,
)
from src.dnn.modules.epsilon_ztc_estimator import (
    ContinuousEpsilonZTCField,
    epsilon_ztc_deep_span_objective,
    epsilon_ztc_shallow_span_objective,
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


class _PackedLogicalTrainingUpdate(NamedTuple):
    objective: torch.Tensor
    physical_backbone_call_count: int
    optimizer_router_load_counts: TaskBasisOptimizerRouterLoadCounts


class _BoundedEpsilonZTCTraining(NamedTuple):
    shallow: ContinuousEpsilonZTCField
    deep: ContinuousEpsilonZTCField
    scaled_objective_parts: tuple[torch.Tensor, ...]
    dependency_replay_physical_row_counts: tuple[int, ...]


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
            *(value.detach() for value in deep)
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


def _packed_training_cover_round(
    model,
    prepared_microbatch,
    gradient_accumulator,
    optimizer_batch_size: int,
    physical_row_capacity: int,
    optimizer_router_load_counts: TaskBasisOptimizerRouterLoadCounts,
    coefficient_value_weight: float,
    realized_support_weight: float,
    intrinsic_sparsity_field_weight: float,
    epsilon_ztc_estimator_weight: float,
    metadata_rvq_weight: float,
) -> tuple[torch.Tensor, int]:
    """Run one heterogeneous ragged physical document microbatch."""

    packet = prepared_microbatch.materialization.packed.encoder
    prepared_encoding = prepare_task_basis_document_encoding(model, packet)
    objective_parts = []
    objective_denominator = float(optimizer_batch_size)
    metadata = prepared_encoding.metadata_tokens
    intrinsic_loss, realized_loss = (
        metadata.sparsity_metric_columns[:, :2].sum(0).unbind(0)
    )
    sparsity_objective = (
        realized_support_weight * realized_loss
        + intrinsic_sparsity_field_weight * intrinsic_loss
    )
    metadata_rvq_objective = metadata_rvq_weight * (
        metadata.geometry_rvq_fit_contribution
        + metadata.graph_field_rvq_fit_contribution
    ) / objective_denominator
    scaled_metadata_objective = (
        sparsity_objective / objective_denominator
        + metadata_rvq_objective
    )
    scaled_metadata_objective.backward()
    gradient_accumulator.accumulate()
    objective_parts.append(scaled_metadata_objective.detach())
    del sparsity_objective, metadata_rvq_objective
    del scaled_metadata_objective

    def epsilon_ztc_policy(
        model,
        prepared,
        epsilon_ztc_workspace,
        row_capacity,
    ) -> EpsilonZTCFieldExecution:
        bounded = _train_bounded_epsilon_ztc(
            model,
            prepared,
            epsilon_ztc_workspace,
            gradient_accumulator,
            physical_row_capacity=row_capacity,
            objective_scale=(
                epsilon_ztc_estimator_weight / objective_denominator
            ),
        )
        objective_parts.extend(bounded.scaled_objective_parts)
        return EpsilonZTCFieldExecution(
            bounded.shallow,
            bounded.deep,
            bounded.dependency_replay_physical_row_counts,
        )

    def train_terminal(span: TaskBasisPackedForwardSpan) -> int:
        decoder_output = span.output
        target_values = materialize_task_basis_values(
            prepared_microbatch.materialization,
            decoder_output.layout.complete_row_storage_positions,
        )
        metric_packet = task_basis_autoembedding_packet(
            PackedBasisRows(target_values, decoder_output.layout.rows),
            PackedCoefficientPreconditioning(
                population=decoder_output.layout.population_sigma,
                complete_row_sigma_positions=(
                    decoder_output.layout.population_sigma_positions
                ),
            ),
        )
        coefficient_error = task_basis_population_normalized_span_error(
            task_basis_normalized_span_execution(
                metric_packet,
                decoder_output.normalized_values,
            ),
        )
        complete_rows = (
            span.prepared_encoding.decoded_metadata.complete_layout.rows
        )
        target_scalar_counts = coefficient_row_document_scalar_counts(
            complete_rows.valid_counts,
            complete_rows.document_ids,
            complete_rows.document_offsets.shape[0] - 1,
        )
        coefficient_objective = (
            coefficient_error.differentiable_normalized_squared_error
            / target_scalar_counts.clamp_min(1).to(
                coefficient_error.differentiable_normalized_squared_error.dtype
            )
        ).sum()
        scaled_coefficient_objective = (
            coefficient_value_weight * coefficient_objective
        ) / objective_denominator
        scaled_coefficient_objective.backward()
        gradient_accumulator.accumulate()
        objective_parts.append(scaled_coefficient_objective.detach())
        match span.decoder_content_leaf.grad:
            case None:
                decoder_content_cotangent = torch.zeros_like(
                    span.decoder_content_leaf
                )
            case gradient:
                decoder_content_cotangent = gradient.detach()
        dependency_start = 0
        for dependency_span in span.dependency_spans:
            dependency_stop = (
                dependency_start
                + dependency_span.encoder_content_row_positions.shape[0]
            )
            encoded_dependency = encode_task_basis_content_dependencies(
                model,
                span.prepared_encoding,
                dependency_span.encoder_content_row_positions,
                span.workspace.encoder,
            )
            torch.autograd.backward(
                encoded_dependency.content_latents,
                decoder_content_cotangent[
                    dependency_start:dependency_stop
                ],
            )
            gradient_accumulator.accumulate()
            dependency_start = dependency_stop
            del encoded_dependency
        return len(span.dependency_spans)

    execution = execute_packed_task_basis_forward(
        model,
        prepared_encoding,
        epsilon_ztc_policy,
        train_terminal,
        physical_row_capacity=physical_row_capacity,
    )
    accumulate_task_basis_optimizer_router_load_counts_(
        optimizer_router_load_counts,
        execution.workspace,
    )
    return (
        torch.stack(tuple(objective_parts)).sum(),
        execution.physical_backbone_call_count,
    )


def _gradient_accumulation_update(
    model,
    source_members,
    sources,
    model_values,
    device,
    gradient_accumulator,
    training_batch,
    optimizer_batch_size: int,
    selection_preparation,
    selection_replay_seed: int,
    complete_coefficient_pdf_runtime,
    physical_row_capacity: int,
    coefficient_value_weight: float,
    realized_support_weight: float,
    intrinsic_sparsity_field_weight: float,
    epsilon_ztc_estimator_weight: float,
    metadata_rvq_weight: float,
) -> _PackedLogicalTrainingUpdate:
    """Accumulate ragged physical covers from independent source draws."""

    objective_parts = []
    physical_backbone_call_count = 0
    optimizer_router_load_counts = (
        allocate_task_basis_optimizer_router_load_counts(
            model,
            device,
        )
    )
    for cover in training_batch.physical_microbatches:
        packed_cover = prepare_task_basis_autoencoding_microbatch(
            source_members,
            sources,
            model_values,
            device,
            cover,
            selection_preparation,
            selection_replay_seed,
            complete_coefficient_pdf_runtime,
            maximum_rows_per_cover=physical_row_capacity,
        )
        objective_part, model_call_count = _packed_training_cover_round(
            model,
            packed_cover,
            gradient_accumulator,
            optimizer_batch_size,
            physical_row_capacity,
            optimizer_router_load_counts,
            coefficient_value_weight,
            realized_support_weight,
            intrinsic_sparsity_field_weight,
            epsilon_ztc_estimator_weight,
            metadata_rvq_weight,
        )
        objective_parts.append(objective_part)
        physical_backbone_call_count += model_call_count
        del packed_cover
    return _PackedLogicalTrainingUpdate(
        objective=torch.stack(tuple(objective_parts)).sum(),
        physical_backbone_call_count=physical_backbone_call_count,
        optimizer_router_load_counts=optimizer_router_load_counts,
    )


def train(loaded_configuration: LoadedConfiguration) -> Path:
    experiment = open_task_basis_training_experiment(loaded_configuration)
    configuration = experiment.configuration.values
    configuration_reference = repository_reference(
        experiment.configuration.path
    )
    model_values = configuration["model"]
    training = configuration["training"]
    training_population = configuration["population"]["training"]
    device = experiment.device
    model = experiment.model
    model.train()
    source_members = experiment.source_members
    sources = experiment.sources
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
    batch_geometry = training_batch_geometry(
        training,
        configuration["execution"],
    )
    coefficient_value_weight = float(
        model_values["task_basis_loss"]["coefficient_value"]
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
    training_optimizer = bind_fp32_training_optimizer(
        model,
        model.parameters(),
        optimizer_values,
        parameter_groups=_optimizer_parameter_groups(
            model,
            optimizer_values,
        ),
    )
    gradient_accumulator = training_optimizer.gradient_accumulator
    optimizer = training_optimizer.optimizer
    maximum_seconds = float(training["maximum_training_seconds"])
    output_paths = prepare_training_output_paths(ROOT, configuration)
    checkpoint_publication = task_basis_checkpoint_publication(
        output_paths.checkpoint_directory,
        TASK_BASIS_CHECKPOINT_FORMAT,
        TASK_BASIS_MODEL_STATE_SCOPE,
        configuration,
        configuration_reference,
    )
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
    previous_loss = None
    checkpoint_progress = {
        "step": 0,
        "training_seconds": 0.0,
        "presented_documents": 0,
        "presented_documents_by_source": presented_documents_by_source,
    }
    publish_task_basis_checkpoint(
        checkpoint_publication,
        "initial",
        model.state_dict(),
        optimizer.state_dict(),
        **checkpoint_progress,
        optimizer_updates_with_source_by_source=dict(
            optimizer_updates_with_source_by_source
        ),
        next_microbatch_ordinal=0,
    )
    with output_paths.telemetry_path.open("w") as telemetry:
        while True:
            elapsed = time.perf_counter() - started
            match elapsed >= maximum_seconds:
                case True:
                    break
                case False:
                    pass
            selection_preparation, selection_replay_seed = (
                task_basis_selection_for_step(
                    training,
                    step,
                )
            )
            training_batch = draw_task_basis_training_batch(
                training_population,
                tuple(member.name for member in source_members),
                presented_documents_by_source,
                presented,
                batch_geometry,
            )
            torch.cuda.synchronize(device)
            update_started = time.perf_counter()
            gradient_accumulator.zero()
            logical_update = _gradient_accumulation_update(
                model,
                source_members,
                sources,
                model_values,
                device,
                gradient_accumulator,
                training_batch,
                batch_geometry.batch_size,
                selection_preparation,
                selection_replay_seed,
                complete_coefficient_row_pdf_runtime(
                    (experiment.complete_coefficient_pdf_runtime,),
                    selection_preparation.complete_coefficient_pdf_producer,
                ),
                batch_geometry.physical_row_capacity,
                coefficient_value_weight,
                realized_support_weight,
                intrinsic_sparsity_field_weight,
                epsilon_ztc_estimator_weight,
                metadata_rvq_weight,
            )
            found_inf = finalize_fp32_training_gradients_(
                training_optimizer
            )
            _update_wallclock_learning_rate(
                optimizer,
                optimizer_values,
                (time.perf_counter() - started) / maximum_seconds,
            )
            install_task_basis_optimizer_router_loads_(
                model,
                logical_update.optimizer_router_load_counts,
            )
            apply_fp32_training_optimizer_step_(
                training_optimizer,
                found_inf,
            )
            torch.cuda.synchronize(device)
            update_seconds = time.perf_counter() - update_started
            step += 1
            presented += batch_geometry.batch_size
            for member in source_members:
                completed = training_batch.document_counts_by_source[
                    member.name
                ]
                presented_documents_by_source[member.name] += completed
                match completed:
                    case 0:
                        pass
                    case _:
                        optimizer_updates_with_source_by_source[
                            member.name
                        ] += 1
            loss = float(logical_update.objective)
            elapsed = time.perf_counter() - started
            checkpoint_progress.update(
                step=step,
                training_seconds=elapsed,
                presented_documents=presented,
            )
            record, previous_loss = training_telemetry_record(
                TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
                step=step,
                training_seconds=elapsed,
                presented_documents=presented,
                completed_documents=batch_geometry.batch_size,
                update_seconds=update_seconds,
                loss=loss,
                previous=previous_loss,
            )
            emit_training_telemetry(telemetry, record, echo=False)
            match middle_checkpoint_due(saved_middle, elapsed, maximum_seconds):
                case True:
                    publish_task_basis_checkpoint(
                        checkpoint_publication,
                        "middle",
                        model.state_dict(),
                        optimizer.state_dict(),
                        **checkpoint_progress,
                        optimizer_updates_with_source_by_source=dict(
                            optimizer_updates_with_source_by_source
                        ),
                        next_microbatch_ordinal=presented,
                    )
                    saved_middle = True
                case False:
                    pass
    checkpoint_progress["training_seconds"] = time.perf_counter() - started
    return publish_task_basis_checkpoint(
        checkpoint_publication,
        "final",
        model.state_dict(),
        optimizer.state_dict(),
        **checkpoint_progress,
        optimizer_updates_with_source_by_source=dict(
            optimizer_updates_with_source_by_source
        ),
        next_microbatch_ordinal=presented,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configuration", type=Path)
    arguments = parser.parse_args()
    print(train(load_configuration(arguments.configuration)))


match __name__:
    case "__main__":
        main()
    case _:
        pass
