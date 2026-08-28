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
from codec.task_basis_formats import (
    TASK_BASIS_CHECKPOINT_FORMAT,
    TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
)
from codec.task_basis_presentation import task_basis_policy_for_step
from codec.task_basis_source_operations import (
    open_task_basis_source,
    prepare_task_basis_source_autoencoding,
)
from src.data.task_basis_document_execution import (
    task_basis_complete_population_normalized_span_error,
    task_basis_document_continuation_schedule,
    task_basis_document_continuation_span,
)
from src.data.task_basis_microbatch_sampling import (
    uniform_task_basis_microbatch,
)
from src.data.model_tensor_packets import pack_task_basis_training_cover
from src.data.task_basis_source_case import (
    task_basis_source_members_from_mapping,
)
from src.dnn.modules.task_basis_operations import (
    TaskBasisOptimizerRouterLoadCounts,
    accumulate_task_basis_optimizer_router_load_counts_,
    allocate_task_basis_optimizer_router_load_counts,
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


class _PackedLogicalTrainingUpdate(NamedTuple):
    objective: torch.Tensor
    physical_backbone_call_count: int
    preparation_seconds: float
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


def _packed_training_cover_round(
    model,
    prepared,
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

    full = prepared
    packet = full.encoder
    prepared_encoding = prepare_task_basis_document_encoding(model, packet)
    workspace = task_basis_document_execution_workspace(
        model,
        prepared_encoding,
        physical_row_capacity=physical_row_capacity,
    )
    reset_task_basis_execution_router_load_counts_(workspace)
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
    physical_backbone_call_count = (
        len(encoding_execution.encoder_physical_row_counts)
        + len(encoding_execution.epsilon_ztc_encoder_physical_row_counts)
        + len(bounded_epsilon_ztc.dependency_replay_physical_row_counts)
    )

    prepared_decoding = prepare_task_basis_document_decoding(
        encoder_output,
    )
    decoder_layout = prepared_decoding.sequence_layout
    schedule = task_basis_document_continuation_schedule(
        decoder_layout.document_ids,
        decoder_layout.document_offsets,
        decoder_layout.local_ordinals,
        decoder_layout.continuous_positions,
        physical_row_capacity=physical_row_capacity,
        layer_count=model.decoder.backbone.config.num_layers,
        local_window=model.decoder.backbone.config.context_length,
    )
    decoder_span_count = schedule.owned_body_starts.shape[0]
    complete_document_row_counts = (
        full.complete_rows.document_offsets.diff()
    )
    complete_document_scalar_counts = (
        complete_document_row_counts.new_zeros(
            complete_document_row_counts.shape
        ).index_add(
            0,
            full.complete_rows.document_ids,
            full.complete_rows.valid_counts,
        )
    )
    for span_ordinal in range(decoder_span_count):
        continuation = task_basis_document_continuation_span(
            decoder_layout.document_ids,
            decoder_layout.document_offsets,
            decoder_layout.local_ordinals,
            decoder_layout.continuous_positions,
            schedule,
            span_ordinal,
        )
        causal_span = packed_causal_recompute_span(
            continuation.available_document_ids,
            continuation.available_document_offsets,
            continuation.available_logical_positions,
            continuation.owned_physical_positions,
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
                physical_backbone_call_count += 1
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
            full.complete_rows,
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
        ) / objective_denominator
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
        physical_backbone_call_count += 1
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
            physical_backbone_call_count += 1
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
    return (
        torch.stack(tuple(objective_parts)).sum(),
        physical_backbone_call_count,
    )


def _gradient_accumulation_update(
    model,
    source_members,
    sources,
    model_values,
    device,
    gradient_accumulator,
    microbatch_selections,
    physical_microbatch_size: int,
    optimizer_batch_size: int,
    policy,
    physical_row_capacity: int,
    coefficient_value_weight: float,
    realized_support_weight: float,
    intrinsic_sparsity_field_weight: float,
    epsilon_ztc_estimator_weight: float,
    metadata_rvq_weight: float,
) -> _PackedLogicalTrainingUpdate:
    """Accumulate ragged physical covers from independent source draws."""

    preparation_seconds = 0.0
    objective_parts = []
    physical_backbone_call_count = 0
    optimizer_router_load_counts = (
        allocate_task_basis_optimizer_router_load_counts(
            model,
            device,
        )
    )
    source_members_by_name = {
        member.name: member for member in source_members
    }
    for cover_start in range(
        0,
        len(microbatch_selections),
        physical_microbatch_size,
    ):
        cover = microbatch_selections[
            cover_start : cover_start + physical_microbatch_size
        ]
        cover_member_names = []
        for selection in cover:
            match selection.member_name in cover_member_names:
                case True:
                    pass
                case False:
                    cover_member_names.append(selection.member_name)
        prepared_groups = []
        for member_name in cover_member_names:
            source_member = source_members_by_name[member_name]
            source_identities = []
            for selection in cover:
                match selection.member_name == source_member.name:
                    case True:
                        source_identities.append(selection.source_identity)
                    case False:
                        pass
            match tuple(source_identities):
                case ():
                    pass
                case identities:
                    preparation_started = time.perf_counter()
                    prepared = prepare_task_basis_source_autoencoding(
                        source_member.source_case,
                        sources[source_member.name],
                        model_values,
                        source_member.source_configuration,
                        device,
                        identities,
                        policy,
                        source_member.coefficient_preconditioning,
                    )
                    preparation_seconds += (
                        time.perf_counter() - preparation_started
                    )
                    prepared_groups.append(prepared)
        packed_cover = pack_task_basis_training_cover(
            tuple(group.target.complete_rows for group in prepared_groups),
            tuple(group.encoder for group in prepared_groups),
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
        del packed_cover, prepared_groups
    return _PackedLogicalTrainingUpdate(
        objective=torch.stack(tuple(objective_parts)).sum(),
        physical_backbone_call_count=physical_backbone_call_count,
        preparation_seconds=preparation_seconds,
        optimizer_router_load_counts=optimizer_router_load_counts,
    )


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
    model.train()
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
    physical_row_capacity = int(
        document_execution["physical_row_capacity"]
    )
    physical_microbatch_size = int(training_population["microbatch_size"])
    optimizer_batch_size = int(training_population["batch_size"])
    match (
        physical_microbatch_size > 0,
        optimizer_batch_size > 0,
        optimizer_batch_size % physical_microbatch_size,
    ):
        case True, True, 0:
            pass
        case malformed:
            raise ValueError(
                "training requires positive batch sizes and a batch_size "
                "divisible by microbatch_size: "
                f"{malformed!r}"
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
    previous_loss = None
    previous_loss_time = None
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
                optimizer_batch_size,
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
                microbatch_selections,
                physical_microbatch_size,
                optimizer_batch_size,
                policy,
                physical_row_capacity,
                coefficient_value_weight,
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
            _update_wallclock_learning_rate(
                optimizer,
                optimizer_values,
                (time.perf_counter() - started) / maximum_seconds,
            )
            install_task_basis_optimizer_router_loads_(
                model,
                logical_update.optimizer_router_load_counts,
            )
            optimizer.step(
                found_inf=(~gradient_finite).to(torch.int32),
            )
            torch.cuda.synchronize(device)
            update_seconds = time.perf_counter() - update_started
            step += 1
            completed_documents_by_source = {
                member.name: 0 for member in source_members
            }
            for selection in microbatch_selections:
                completed_documents_by_source[selection.member_name] += 1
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
            loss = float(logical_update.objective)
            elapsed = time.perf_counter() - started
            match previous_loss, previous_loss_time:
                case None, None:
                    loss_derivative = 0.0
                case float() as retained_loss, float() as retained_time:
                    loss_derivative = (loss - retained_loss) / max(
                        elapsed - retained_time,
                        1.0e-12,
                    )
                case malformed:
                    raise RuntimeError(
                        f"loss observation state split unexpectedly: {malformed!r}"
                    )
            telemetry.write(
                json.dumps(
                    {
                        "format": TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
                        "step": step,
                        "training_seconds": elapsed,
                        "presented_documents": presented,
                        "documents_per_second": (
                            len(microbatch_selections)
                            / max(update_seconds, 1.0e-12)
                        ),
                        "loss": loss,
                        "d_loss_d_second": loss_derivative,
                    }
                )
                + "\n"
            )
            telemetry.flush()
            previous_loss = loss
            previous_loss_time = elapsed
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
