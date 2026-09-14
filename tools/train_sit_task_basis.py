"""Train the shared SiT on a source-selected literal task basis."""

from __future__ import annotations

from copy import deepcopy

import math
import time
from pathlib import Path
import sys
from typing import NamedTuple

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.task_basis_experiment import (
    open_task_basis_training_experiment,
    resolve_pdf_runtime,
)
from codec.sit_configuration_io import LoadedConfiguration
from codec.repository_paths import repository_reference
from codec.task_basis_checkpoint_state import (
    TaskBasisCheckpointTensorState,
    TaskBasisCheckpointSnapshot,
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
    plan_covers,
    prepare_task_basis_autoencoding_microbatch,
    release_task_basis_acquisition_workspace_,
    task_basis_acquisition_workspace,
)
from src.data.header import (
    TaskBasisDocumentLayoutTemplateCache,
    coefficient_row_document_scalar_counts,
    task_basis_population_normalized_span_error,
    task_basis_support_energy_span_objective,
)
from src.dnn.modules.task_basis_operations import (
    TaskBasisOptimizerRouterLoadCounts,
    accumulate_task_basis_optimizer_router_load_counts_,
    allocate_task_basis_optimizer_router_load_counts,
    encode_epsilon_ztc_span,
    epsilon_ztc_candidate_spans,
    execute_packed_task_basis_forward,
    execute_shallow_epsilon_ztc_span,
    prepare_task_basis_document_encoding,
    reset_task_basis_execution_router_load_counts_,
    install_task_basis_optimizer_router_loads_,
    task_basis_document_execution_workspace,
    task_basis_decoder_span_execution,
)
from src.dnn.modules.task_basis_decoder import TaskBasisDecoderSpanOutput
from src.dnn.modules.epsilon_ztc_estimator import (
    ContinuousEpsilonZTCField,
    epsilon_ztc_deep_span_objective,
    epsilon_ztc_objective_rows,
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
    telemetry_due,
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


class _EpsilonZTCTraining(NamedTuple):
    scaled_objective: torch.Tensor
    backbone_call_count: int


def _train_epsilon_ztc(
    model,
    encoding,
    workspace,
    *,
    objective_scale: float,
) -> _EpsilonZTCTraining:
    """Backpropagate bounded covers of one packed present-edge field."""

    relation = encoding.epsilon_ztc.relation
    scaled_objective = relation.targets.log_critical_epsilon.new_zeros(())
    backbone_call_count = 0
    spans = epsilon_ztc_candidate_spans(encoding)
    for span in spans:
        encoded = encode_epsilon_ztc_span(
            model, encoding, span, workspace, record_router_loads=True,
        )
        backbone_call_count += 1
        deep = model.encoder.epsilon_ztc_deep(
            encoded.deep_rows, encoded.sequence, encoded.block_mask,
        )
        objective_rows = epsilon_ztc_objective_rows(
            relation,
            span.candidate_positions,
        )
        deep_objective = epsilon_ztc_deep_span_objective(
            deep,
            objective_rows,
        )
        scaled_deep_objective = objective_scale * deep_objective
        deep_detached = ContinuousEpsilonZTCField(
            *(value.detach() for value in deep)
        )
        scaled_objective = scaled_objective + scaled_deep_objective.detach()
        del deep, deep_objective

        shallow = execute_shallow_epsilon_ztc_span(
            model, span, encoded,
        )
        shallow_objective = epsilon_ztc_shallow_span_objective(
            shallow,
            deep_detached,
            objective_rows,
        )
        scaled_shallow_objective = objective_scale * shallow_objective
        (scaled_deep_objective + scaled_shallow_objective).backward()
        scaled_objective = scaled_objective + scaled_shallow_objective.detach()
        del shallow, shallow_objective, scaled_shallow_objective
        del scaled_deep_objective, encoded
        del deep_detached, objective_rows
    return _EpsilonZTCTraining(
        scaled_objective=scaled_objective,
        backbone_call_count=backbone_call_count,
    )


def _packed_training_cover_round(
    model,
    prepared_microbatch,
    optimizer_batch_size: int,
    physical_row_capacity: int,
    optimizer_router_load_counts: TaskBasisOptimizerRouterLoadCounts,
    coefficient_value_weight: float,
    realized_support_weight: float,
    intrinsic_sparsity_field_weight: float,
    epsilon_ztc_estimator_weight: float,
    metadata_rvq_weight: float,
    support_energy_configuration,
) -> tuple[torch.Tensor, int]:
    """Run one heterogeneous ragged physical document microbatch."""

    packed = prepared_microbatch.packed
    packet = packed.encoder
    encoding = prepare_task_basis_document_encoding(
        model,
        packed,
        physical_row_capacity=physical_row_capacity,
    )
    prepared_encoding = encoding.document
    objective_parts = []
    objective_denominator = float(optimizer_batch_size)
    metadata = prepared_encoding.metadata_tokens
    intrinsic_loss = metadata.intrinsic_sparsity_fit_contribution.sum()
    realized_loss = metadata.realized_sparsity_fit_contribution.sum()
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
    objective_parts.append(scaled_metadata_objective.detach())
    del sparsity_objective, metadata_rvq_objective
    del scaled_metadata_objective

    workspace = task_basis_document_execution_workspace(
        model,
        prepared_encoding,
        physical_row_capacity=physical_row_capacity,
    )
    reset_task_basis_execution_router_load_counts_(workspace)
    field = _train_epsilon_ztc(
        model,
        encoding,
        workspace.epsilon_ztc_encoder,
        objective_scale=epsilon_ztc_estimator_weight / objective_denominator,
    )
    objective_parts.append(field.scaled_objective)
    complete_rows = prepared_encoding.complete_layout.rows
    target_scalar_counts = coefficient_row_document_scalar_counts(
        complete_rows.valid_counts,
        complete_rows.document_ids,
        complete_rows.document_offsets.shape[0] - 1,
    )
    acquisition_workspace = task_basis_acquisition_workspace(
        prepared_microbatch,
    )

    def train_terminal(decoder_output: TaskBasisDecoderSpanOutput) -> None:
        target_values = materialize_task_basis_values(
            prepared_microbatch,
            acquisition_workspace,
            decoder_output.layout.complete_row_storage_positions,
        )
        span_execution = task_basis_decoder_span_execution(target_values, decoder_output)
        coefficient_error = task_basis_population_normalized_span_error(span_execution)
        complete_patches = prepared_encoding.complete_patches
        support_energy_objective = task_basis_support_energy_span_objective(
            span_execution,
            decoder_output.patch_owners,
            complete_patches.document_ids.index_select(0, decoder_output.patch_positions),
            complete_patches.document_offsets.diff(),
            support_energy_configuration,
        )
        coefficient_objective = (
            coefficient_error.differentiable_normalized_squared_error
            / target_scalar_counts.clamp_min(1).to(
                coefficient_error.differentiable_normalized_squared_error.dtype
            )
        ).sum() + float(support_energy_configuration["weight"]) * support_energy_objective.sum()
        scaled_coefficient_objective = (
            coefficient_value_weight * coefficient_objective
        ) / objective_denominator
        scaled_coefficient_objective.backward()
        objective_parts.append(scaled_coefficient_objective.detach())

    execution = execute_packed_task_basis_forward(
        model,
        encoding,
        workspace,
        train_terminal,
        physical_row_capacity=physical_row_capacity,
    )
    accumulate_task_basis_optimizer_router_load_counts_(
        optimizer_router_load_counts,
        execution.workspace,
    )
    release_task_basis_acquisition_workspace_(acquisition_workspace)
    return (
        torch.stack(tuple(objective_parts)).sum(),
        field.backbone_call_count + execution.physical_backbone_call_count,
    )


def _gradient_accumulation_update(
    model,
    device,
    cover_plans,
    optimizer_batch_size: int,
    selection,
    selection_replay_seed: int,
    pdf_runtime,
    value_acquisition_byte_capacity: int,
    physical_row_capacity: int,
    coefficient_value_weight: float,
    realized_support_weight: float,
    intrinsic_sparsity_field_weight: float,
    epsilon_ztc_estimator_weight: float,
    metadata_rvq_weight: float,
    support_energy_configuration,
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
    for cover_plan in cover_plans:
        packed_cover = prepare_task_basis_autoencoding_microbatch(
            cover_plan,
            device,
            selection,
            selection_replay_seed,
            pdf_runtime,
            maximum_rows_per_cover=physical_row_capacity,
            value_acquisition_byte_capacity=value_acquisition_byte_capacity,
        )
        objective_part, model_call_count = _packed_training_cover_round(
            model,
            packed_cover,
            optimizer_batch_size,
            physical_row_capacity,
            optimizer_router_load_counts,
            coefficient_value_weight,
            realized_support_weight,
            intrinsic_sparsity_field_weight,
            epsilon_ztc_estimator_weight,
            metadata_rvq_weight,
            support_energy_configuration,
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
    telemetry_every_steps = int(training["telemetry_every_steps"])
    output_paths = prepare_training_output_paths(ROOT, configuration)
    with task_basis_checkpoint_publication(
        output_paths.checkpoint_directory,
        TASK_BASIS_CHECKPOINT_FORMAT,
        TASK_BASIS_MODEL_STATE_SCOPE,
        configuration,
        configuration_reference,
    ) as checkpoint_publication:
        step = 0
        presented = 0
        observation_presented = 0
        presented_documents_by_source = {
            member.name: 0 for member in source_members
        }
        optimizer_updates_with_source_by_source = {
            member.name: 0 for member in source_members
        }
        saved_middle = False
        budget_snapshot = None
        budget_progress = None
        previous_loss = None
        last_telemetry_step = None
        layout_template_cache = TaskBasisDocumentLayoutTemplateCache(
            int(
                configuration["execution"]
                ["task_basis_document_continuation"]
                ["layout_template_capacity"]
            )
        )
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
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        observation_started = started
        elapsed = 0.0
        with output_paths.telemetry_path.open("w") as telemetry:
            while True:
                match elapsed >= maximum_seconds:
                    case True:
                        break
                    case False:
                        pass
                selection, selection_replay_seed = (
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
                value_acquisition_byte_capacity = int(
                    configuration["execution"]
                    ["task_basis_document_continuation"]
                    ["value_acquisition_byte_capacity"]
                )
                cover_plans = plan_covers(
                    source_members,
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
                gradient_accumulator.zero()
                logical_update = _gradient_accumulation_update(
                    model,
                    device,
                    cover_plans,
                    batch_geometry.batch_size,
                    selection,
                    selection_replay_seed,
                    pdf_runtime,
                    value_acquisition_byte_capacity,
                    batch_geometry.physical_row_capacity,
                    coefficient_value_weight,
                    realized_support_weight,
                    intrinsic_sparsity_field_weight,
                    epsilon_ztc_estimator_weight,
                    metadata_rvq_weight,
                    model_values["coefficient_support_energy"],
                )
                del cover_plans
                found_inf = finalize_fp32_training_gradients_(
                    training_optimizer
                )
                _update_wallclock_learning_rate(
                    optimizer.optimizer,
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
                step += 1
                presented += batch_geometry.batch_size
                for member in source_members:
                    completed = document_counts_by_source[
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
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                checkpoint_progress.update(
                    step=step,
                    training_seconds=elapsed,
                    presented_documents=presented,
                )
                if elapsed <= maximum_seconds:
                    state = TaskBasisCheckpointTensorState(
                        model.state_dict(), optimizer.state_dict(),
                    )
                    if budget_snapshot is None:
                        budget_snapshot = TaskBasisCheckpointSnapshot(state)
                    else:
                        budget_snapshot.capture(state)
                    budget_progress = deepcopy({
                        **checkpoint_progress,
                        "optimizer_updates_with_source_by_source": optimizer_updates_with_source_by_source,
                        "next_microbatch_ordinal": presented,
                    })
                match middle_checkpoint_due(
                    saved_middle, elapsed, maximum_seconds
                ):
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
                        elapsed = time.perf_counter() - started
                    case False:
                        pass
                publish_telemetry = telemetry_due(
                    step,
                    telemetry_every_steps,
                    elapsed >= maximum_seconds,
                    last_telemetry_step,
                )
                match publish_telemetry:
                    case True:
                        torch.cuda.synchronize(device)
                        observed = time.perf_counter()
                        elapsed = observed - started
                        record, previous_loss = training_telemetry_record(
                            TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
                            step=step,
                            training_seconds=elapsed,
                            presented_documents=presented,
                            completed_documents=presented - observation_presented,
                            update_seconds=observed - observation_started,
                            loss=float(logical_update.objective),
                            previous=previous_loss,
                        )
                        emit_training_telemetry(telemetry, record, echo=False)
                        observation_started = observed
                        observation_presented = presented
                        last_telemetry_step = step
                    case False:
                        pass
                checkpoint_progress.update(
                    step=step,
                    training_seconds=elapsed,
                    presented_documents=presented,
                )
        checkpoint_progress["training_seconds"] = time.perf_counter() - started
        if budget_snapshot is not None:
            publish_task_basis_checkpoint(
                checkpoint_publication, "budget", *budget_snapshot.state, **budget_progress,
            )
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
