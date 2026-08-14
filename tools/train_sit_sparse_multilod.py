"""One-NFE training for the counted sparse multi-LOD spectral tokenizer."""

from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import cast

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.distributed as distributed


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.diloco import DiLoCoIsland  # noqa: E402
from codec.device_metrics import transfer_tensors  # noqa: E402
from codec.async_inference_checkpoint import (  # noqa: E402
    AsyncInferenceCheckpointWriter,
    checkpoint_evaluation_callback,
    checkpoint_mirror_callback,
)
from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    bind_model_accelerator_backends,
    bind_projection_accelerator_backend,
    build_codec,
    load_configuration,
)
from codec.sit_configuration_io import (  # noqa: E402
    streaming_preembed_row_capacity,
)
from codec.sit_sparse_training_curriculum import (  # noqa: E402
    SparseCurriculumController,
    curriculum_observation_tensors,
)
from codec.sit_sparse_training_observations import (  # noqa: E402
    CudaPhaseTrace,
    RouteOverflowObservation,
    counted_finite_statistics,
    counted_nonfinite_rows_by_scale,
)
from codec.sit_sparse_training_optimization import (  # noqa: E402
    learning_rate as update_learning_rate,
    optimizer_parameter_groups,
)
from codec.sit_sparse_training_runtime import (  # noqa: E402
    checkpoint_path,
    distributed_context,
    load_deployment,
    rank_path,
    retire_source,
    save_training_checkpoint,
    stage_source,
)
from de_fault_transformer.optimizer import FP32MasterAdamW  # noqa: E402
from de_fault_transformer.train import OverlappedGradientAccumulator  # noqa: E402
from src.data import (  # noqa: E402
    ScaleSupportCurriculum,
    SparseTaskDistribution,
    allocate_sparse_coefficient_token_workspace,
    allocate_sparse_policy_operand_arena,
    estimator_probability_from_route_nll,
    fill_sparse_policy_operand_arena,
    open_sparse_multilod_autoencoding_data_module,
)
from src.dnn.modules import (  # noqa: E402
    ContinuousSpectralImageTokenizer,
)
from src.dnn.modules.counted_epsilon_ztc_field_rvq_triton import (  # noqa: E402
    counted_epsilon_ztc_document_field_fit,
)
from src.losses import (  # noqa: E402
    allocate_sparse_multilod_loss_workspace,
    sparse_multilod_losses,
    sparse_reconstruction_tree_statistics,
    epsilon_ztc_log_epsilon_schedule,
    counted_epsilon_successor_losses,
)


CHECKPOINT_FORMAT = "sit_sparse_multilod_training_v7_ground_truth_policy_gate"


def train(
    configuration_path: Path,
    *,
    resume_path: Path | None,
    deployment_path: Path | None,
    island_name: str | None,
) -> Path:
    configuration = load_configuration(configuration_path)
    runtime = configuration["runtime"]
    deployment = load_deployment(deployment_path, island_name)
    rank, world_size, local_rank, device = distributed_context(configuration)
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(
            0,
            tuple(
                int(value)
                for value in runtime["cpu_affinity_by_local_rank"][local_rank]
            ),
        )
    torch.set_num_threads(int(runtime["intraop_threads_by_local_rank"][local_rank]))
    random.seed(int(runtime["python_seed"]) + rank)
    torch.manual_seed(int(runtime["torch_seed"]))
    torch.cuda.manual_seed(int(runtime["cuda_seed"]))
    torch.backends.cuda.matmul.allow_tf32 = bool(runtime["allow_tf32"])
    torch.set_float32_matmul_precision(str(runtime["float32_matmul_precision"]))

    model_values = configuration["model"]
    training = configuration["training"]
    bind_model_accelerator_backends(model_values, device)
    bind_projection_accelerator_backend(
        model_values["epsilon_ztc_field"]["projection"],
        device,
    )
    streaming_expected_rows_per_document = int(
        training["streaming_preembed_expected_rows_per_document"]
    )
    dtype = DTYPES[str(model_values["dtype"])]
    model = cast(
        ContinuousSpectralImageTokenizer,
        build_codec(model_values, (48, 144), device=device, dtype=dtype),
    ).to(device).train()
    if bool(training["activation_recomputation"]):
        model.encoder.backbone.enable_layer_recomputation_()
        model.decoder.backbone.enable_layer_recomputation_()
    data_module = open_sparse_multilod_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=configuration["data"],
        device=device,
    )
    physical = int(training["physical_microbatch"])
    curriculum = ScaleSupportCurriculum.from_configuration(
        training["resolution_curriculum"]
    )
    configured_scale_capacity = max(
        curriculum.active_scale_count,
        int(getattr(data_module.source, "initial_scale_capacity", 0)),
    )
    task_distribution = training["task_data_distribution"]
    task_distribution = SparseTaskDistribution.from_configuration(
        task_distribution
    )
    minimum_rvq_prefix_tokens = task_distribution.minimum_rvq_prefix_tokens

    category_count = 2
    token_workspaces = [None, None]
    token_capacities = [(0, 0, 0), (0, 0, 0)]
    metadata_descriptor_width = int(
        model_values["metadata_rvq"]["descriptor_width"]
    )
    state = {
        "steps": 0,
        "optimizer_updates": 0,
        "images_seen": 0,
        "local_images_seen": 0,
        "training_seconds": 0.0,
        "a_ground_truth_nll_ema": math.log(float(category_count)),
        "b_ground_truth_nll_ema": math.log(float(category_count)),
        "resolution_curriculum": curriculum.state_dict(),
    }
    checkpoint = (
        None
        if resume_path is None
        else torch.load(
            rank_path(resume_path, rank),
            map_location="cpu",
            weights_only=False,
        )
    )
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"], strict=True)
        state = dict(checkpoint["training_state"])
        curriculum = ScaleSupportCurriculum.from_configuration(
            training["resolution_curriculum"],
            state=state["resolution_curriculum"],
        )
        configured_scale_capacity = max(
            configured_scale_capacity,
            curriculum.active_scale_count,
        )

    island_id = 0 if deployment is None else int(deployment["island_id"])
    island_count = 1 if deployment is None else int(deployment["island_count"])
    if checkpoint is None:
        initial = stage_source(
            data_module,
            configuration,
            images_seen=0,
            scale_count=curriculum.active_scale_count,
            rank=rank,
            island_id=0,
            island_count=1,
        )
        coefficients = retire_source(data_module, initial[2])
        initial_slot = initial[2].slot_index
        initial_capacity = (
            coefficients.values.shape[0],
            coefficients.document_scale_counts.shape[0],
            max(
                coefficients.ground_truth_scale_squared_sums.shape[1],
                configured_scale_capacity,
            ),
        )
        token_workspaces[initial_slot] = (
            allocate_sparse_coefficient_token_workspace(
                coefficients.values,
                row_capacity=initial_capacity[0],
                document_capacity=initial_capacity[1],
                scale_capacity=initial_capacity[2],
                metadata_descriptor_width=metadata_descriptor_width,
            )
        )
        token_capacities[initial_slot] = initial_capacity
        corpus = data_module.prepare_corpus_initialization(
            coefficients, token_workspaces[initial_slot]
        )
        model.initialize_route_estimators_from_field_targets_(
            corpus.log_critical_epsilon,
            corpus.field_validity,
        )
        field_initialization_path = training.get(
            "epsilon_ztc_field_initialization_checkpoint"
        )
        if field_initialization_path is not None:
            field_initialization = torch.load(
                ROOT / str(field_initialization_path),
                map_location="cpu",
                weights_only=False,
            )
            model.a_epsilon_ztc_estimator.load_state_dict(
                field_initialization["a_field_state"],
                strict=True,
            )
            model.b_epsilon_ztc_estimator.load_state_dict(
                field_initialization["b_field_state"],
                strict=True,
            )
        if model.config.metadata_rvq_data_supported_initialization:
            if rank == 0:
                model.initialize_metadata_rvq_from_rows_(corpus.metadata_rvq_rows.values)
            if world_size > 1:
                for codebook in model.encoder.metadata_rvq.codebooks:
                    distributed.broadcast(codebook.data, src=0)
        data_module.release_coefficient_program(
            initial[2], torch.cuda.current_stream(device)
        )

    reduction = configuration["distributed"]["gradient_reduction"]
    diloco_values = configuration["diloco"]
    diloco_enabled = (
        deployment is not None
        and diloco_values is not None
        and bool(diloco_values["enabled"])
    )
    synchronizer = OverlappedGradientAccumulator(
        model.parameters(),
        world_size=1 if diloco_enabled else world_size,
        reduction_dtype=DTYPES[str(reduction["dtype"])],
        overlap_final_backward={
            "blocking_allreduce": False,
            "final_backward_bucket_allreduce": True,
        }[str(reduction["mode"])],
        bucket_bytes=int(reduction["bucket_megabytes"]) * 1024 * 1024,
    )
    gradient_parameter_names = tuple(
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )
    optimizer_values = configuration["optimizer"]
    optimizer = FP32MasterAdamW(
        model,
        synchronizer.gradients(),
        parameter_groups=optimizer_parameter_groups(model, optimizer_values),
        lr=float(optimizer_values["learning_rate"]),
        betas=(float(optimizer_values["beta1"]), float(optimizer_values["beta2"])),
        eps=float(optimizer_values["epsilon"]),
        weight_decay=float(optimizer_values["weight_decay"]),
    )
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    diloco = (
        DiLoCoIsland(
            optimizer.master_parameters,
            rank=rank,
            world_size=world_size,
            device=device,
            configuration=diloco_values,
            deployment=deployment,
        )
        if diloco_enabled
        else None
    )
    if diloco is not None and checkpoint is not None:
        diloco.load_state_dict(checkpoint["diloco_state"])
    if diloco is not None:
        diloco.start()

    telemetry_path = rank_path(
        ROOT / str(configuration["telemetry"]["path"]), rank
    )
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    telemetry = telemetry_path.open(
        "a" if checkpoint is not None else "w", encoding="utf-8"
    )
    model_workspace = None
    loss_workspace = None
    model_capacity = (
        streaming_preembed_row_capacity(training, physical),
        physical,
        configured_scale_capacity,
    )
    policy_arena = allocate_sparse_policy_operand_arena(
        next(model.parameters()), document_capacity=physical
    )
    overflow_observation = RouteOverflowObservation(device)
    curriculum_controller = SparseCurriculumController(
        device=device,
        training=training,
        state=state,
        curriculum=curriculum,
    )
    finite_since_report = torch.ones((), dtype=torch.int32, device=device)
    expiration_status = torch.zeros((), dtype=torch.int32, device=device)
    report_started = torch.cuda.Event(enable_timing=True)
    report_started.record()
    phase_trace = CudaPhaseTrace()
    report_images = 0
    run_started = time.perf_counter()
    carried_seconds = float(state["training_seconds"])
    maximum_seconds = float(training["maximum_training_seconds"])
    telemetry_interval = int(training["telemetry_every_steps"])
    control_interval = int(training["control_update_every_steps"])
    checkpoint_interval = float(
        configuration["checkpoint"]["save_every_training_seconds"]
    )
    next_checkpoint = carried_seconds + checkpoint_interval
    image_stride = physical * world_size
    outer_interval = (
        0
        if not diloco_enabled
        else int(diloco_values["outer_interval_optimizer_steps"])
    )
    pending_source = None
    successor_configuration = configuration.get("auxiliary_losses", {}).get(
        "epsilon_successor"
    )
    successor_log_epsilons = (
        None
        if successor_configuration is None
        else torch.tensor(
            tuple(
                math.log(float(value))
                for value in configuration["data"]["epsilon_successor_targets"][
                    "relative_epsilons"
                ]
            ),
            dtype=torch.float32,
            device=device,
        )
    )
    intermittent_configuration = configuration["evaluation"]["intermittent"]
    intermittent_island = island_id in tuple(
        int(value) for value in intermittent_configuration["island_ids"]
    )
    intermittent_callback = (
        checkpoint_evaluation_callback(
            project_root=ROOT,
            device=str(intermittent_configuration["device"]),
            cuda_visible_devices=str(
                intermittent_configuration["cuda_visible_devices"]
            ),
            cpu_affinity=tuple(
                int(value)
                for value in intermittent_configuration["cpu_affinity"]
            ),
            intraop_threads=int(intermittent_configuration["intraop_threads"]),
            profile=str(intermittent_configuration["profile"]),
            last_complete_scales=int(
                intermittent_configuration["last_complete_scales"]
            ),
            evaluation_entrypoint=(
                "tools/eval_sit_sparse_multilod_checkpoint.py"
            ),
        )
        if bool(intermittent_configuration["enabled"])
        else None
    )
    mirror_destination = configuration["checkpoint"].get(
        "mirror_destination"
    )
    mirror_callback = (
        checkpoint_mirror_callback(str(mirror_destination))
        if mirror_destination
        else None
    )
    intermittent_writer = (
        AsyncInferenceCheckpointWriter(
            model,
            device=device,
            after_save=tuple(
                callback
                for callback in (
                    intermittent_callback,
                    mirror_callback,
                )
                if callback is not None
            ),
        )
        if (
            rank == 0
            and intermittent_island
            and (intermittent_callback is not None or mirror_callback is not None)
        )
        else None
    )

    def enqueue_evaluation(role: str, *, wait: bool = False) -> bool:
        if intermittent_writer is None:
            return False
        return intermittent_writer.enqueue(
            checkpoint_path(
                ROOT,
                configuration,
                f"{role}_step_{int(state['steps']):06d}.pt",
            ),
            model=model,
            wait=wait,
            envelope={
                "format": CHECKPOINT_FORMAT,
                "checkpoint_role": role,
                "resume_capable": False,
                "configuration": configuration,
                "training_state": dict(state),
            },
        )

    if checkpoint is None:
        enqueue_evaluation("initial_evaluation")

    while True:
        phase_trace.begin()
        curriculum_controller.drain_ready()
        if pending_source is None:
            training_fraction = min(
                1.0,
                float(state["training_seconds"])
                / max(float(training["maximum_training_seconds"]), 1.0e-12),
            )
            a_quality = estimator_probability_from_route_nll(
                float(state["a_ground_truth_nll_ema"])
            )
            b_quality = estimator_probability_from_route_nll(
                float(state["b_ground_truth_nll_ema"])
            )
            sampled_distribution = task_distribution.values(
                training_fraction,
                a_quality=a_quality,
                b_quality=b_quality,
            )
            current = stage_source(
                data_module,
                configuration,
                images_seen=int(state["images_seen"]),
                scale_count=curriculum.active_scale_count,
                rank=rank,
                island_id=island_id,
                island_count=island_count,
            )
        else:
            current, sampled_distribution, training_fraction = pending_source
            pending_source = None
        phase_trace.end("source_operand_staging")
        coefficients = retire_source(data_module, current[2])
        phase_trace.end("source_coefficient_production")
        documents = coefficients.document_scale_counts.shape[0]
        scales = coefficients.ground_truth_scale_squared_sums.shape[1]
        rows = coefficients.values.shape[0]
        slot_index = current[2].slot_index
        required_token_capacity = (
            rows,
            documents,
            max(scales, configured_scale_capacity),
        )
        if any(
            required > available
            for required, available in zip(
                required_token_capacity, token_capacities[slot_index], strict=True
            )
        ):
            token_workspaces[slot_index] = allocate_sparse_coefficient_token_workspace(
                coefficients.values,
                row_capacity=required_token_capacity[0],
                document_capacity=documents,
                scale_capacity=required_token_capacity[2],
                metadata_descriptor_width=metadata_descriptor_width,
            )
            token_capacities[slot_index] = required_token_capacity
        prepared = data_module.prepare_ground_truth_batch(
            coefficients, token_workspaces[slot_index]
        )
        next_training_fraction = min(
            1.0,
            (carried_seconds + time.perf_counter() - run_started)
            / max(float(training["maximum_training_seconds"]), 1.0e-12),
        )
        next_sampled_distribution = task_distribution.values(
            next_training_fraction,
            a_quality=estimator_probability_from_route_nll(
                float(state["a_ground_truth_nll_ema"])
            ),
            b_quality=estimator_probability_from_route_nll(
                float(state["b_ground_truth_nll_ema"])
            ),
        )
        pending_source = (
            stage_source(
                data_module,
                configuration,
                images_seen=int(state["images_seen"]) + image_stride,
                scale_count=curriculum.active_scale_count,
                rank=rank,
                island_id=island_id,
                island_count=island_count,
            ),
            dict(next_sampled_distribution),
            next_training_fraction,
        )
        required_model_capacity = (
            streaming_preembed_row_capacity(training, documents),
            documents,
            max(scales, configured_scale_capacity),
        )
        if model_workspace is None or any(
            required > available
            for required, available in zip(
                required_model_capacity, model_capacity, strict=True
            )
        ):
            model_capacity = (
                max(required_model_capacity[0], model_capacity[0]),
                max(documents, model_capacity[1]),
                max(scales, model_capacity[2]),
            )
            model_workspace = model.allocate_execution_workspace(
                coefficients.values,
                row_capacity=model_capacity[0],
                document_capacity=model_capacity[1],
                scale_capacity=model_capacity[2],
            )
            loss_workspace = allocate_sparse_multilod_loss_workspace(
                coefficients.values,
                row_capacity=model_capacity[0],
                row_width=max(model.config.patch_dimensions),
                document_capacity=model_capacity[1],
                scale_capacity=model_capacity[2],
                relative_epsilons=tuple(
                    float(value)
                    for value in configuration["loss"]["relative_epsilons"]
                ),
                scale_weights=tuple(
                    float(value)
                    for value in configuration["loss"]["scale_weights"]
                ),
                inactive_leakage_scale_weights=tuple(
                    float(value)
                    for value in configuration["loss"][
                        "inactive_leakage_scale_weights"
                    ]
                ),
                prediction_dtype=dtype,
            )
        phase_trace.end("sparse_coefficient_resolution")
        a_probability = sampled_distribution["a_probability"]
        b_probability = sampled_distribution["b_probability"]
        fill_sparse_policy_operand_arena(
            policy_arena,
            document_count=documents,
            a_estimator_probability=a_probability,
            b_estimator_probability=b_probability,
            rvq_sampling_temperature=sampled_distribution[
                "rvq_temperature"
            ],
            rvq_prefix_dropout_probability=sampled_distribution[
                "rvq_prefix_dropout_probability"
            ],
            minimum_rvq_prefix_tokens=minimum_rvq_prefix_tokens,
            maximum_rvq_prefix_tokens=(
                model.config.epsilon_ztc_field.rvq_stage_count
            ),
            rng_counter=int(state["steps"]),
            seed=(
                (
                    int(runtime["cuda_seed"])
                    ^ ((rank + 1) * 0x517CC1B727220A95)
                    ^ ((island_id + 1) * 0x6C8E9CF570932BD5)
                )
                & 0x7FFFFFFFFFFFFFFF
            ),
        )
        phase_trace.end("policy_operands")
        field_loss = configuration["loss"]["epsilon_ztc_field"]
        field_log_epsilon = epsilon_ztc_log_epsilon_schedule(
            tuple(float(value) for value in field_loss["anchor_epsilons"]),
            continuous_samples=int(
                field_loss["continuous_samples_per_step"]
            ),
            device=device,
        )

        model_forward = model(
            prepared,
            workspace=model_workspace,
            sparsity_operands=policy_arena.operands,
        )
        route_status, required_route_rows = overflow_observation.observe(
            model_forward,
            synchronize_ranks=world_size > 1 and not diloco_enabled,
        )
        if route_status != 0:
            raise RuntimeError(
                "configured sparse route capacity is insufficient: "
                f"capacity={model_capacity[0]}, required={required_route_rows}"
            )
        phase_trace.end("model_forward")
        phase_trace.end("route_status_publication")
        losses = sparse_multilod_losses(
                model_forward,
                prepared,
                configuration=configuration["loss"],
                workspace=loss_workspace,
                metadata_rvq_weight=model.config.metadata_rvq_fit_loss_weight,
                field_log_epsilon=field_log_epsilon,
                accumulation_dtype=DTYPES[
                    str(configuration["loss"]["accumulation_dtype"])
                ],
        )
        successor_losses = None
        if successor_configuration is not None:
            successor_predictions = model.predict_epsilon_successors(
                model_forward,
                successor_log_epsilons,
            )
            successor_losses = counted_epsilon_successor_losses(
                successor_predictions,
                model_forward.auxiliary_states,
                successor_log_epsilons,
                teacher_weight=float(successor_configuration["teacher_weight"]),
                student_weight=float(successor_configuration["student_weight"]),
                decoder_weight=float(successor_configuration["decoder_weight"]),
                information_gap_weight=float(
                    successor_configuration["information_gap_weight"]
                ),
                workspace=loss_workspace,
            )
        optimization_objective = losses.total + (
            0.0 if successor_losses is None else successor_losses.total
        )
        phase_trace.end("loss")

        control_step = (int(state["steps"]) + 1) % control_interval == 0
        report_step = (int(state["steps"]) + 1) % telemetry_interval == 0

        synchronizer.zero()
        synchronizer.begin_microbatch(final=True)
        optimization_objective.backward()
        synchronizer.accumulate()
        synchronizer.finish()
        phase_trace.end("backward_and_gradient_reduction")

        gradient_norm, finite = synchronizer.norm_and_finiteness()
        maximum_gradient_norm = optimizer_values.get("maximum_gradient_norm")
        if maximum_gradient_norm is not None:
            gradient_scale = (
                gradient_norm.new_tensor(float(maximum_gradient_norm))
                / gradient_norm.clamp_min(1.0e-12)
            ).clamp_max(1.0)
            torch._foreach_mul_(synchronizer.gradients(), gradient_scale)
        if report_step:
            gradient_finite_fractions = torch.stack(tuple(
                torch.isfinite(gradient).to(torch.float32).mean()
                for gradient in synchronizer.gradients()
            ))
            gradient_nonfinite_counts = torch.stack(tuple(
                torch.logical_not(torch.isfinite(gradient)).sum()
                for gradient in synchronizer.gradients()
            ))
            gradient_finite_absolute_maxima = torch.stack(tuple(
                torch.nan_to_num(
                    gradient.float(), nan=0.0, posinf=0.0, neginf=0.0
                ).abs().amax()
                for gradient in synchronizer.gradients()
            ))
            parameter_finite_fractions = torch.stack(tuple(
                torch.isfinite(parameter).to(torch.float32).mean()
                for parameter in model.parameters()
                if parameter.requires_grad
            ))
            parameter_nonfinite_counts = torch.stack(tuple(
                torch.logical_not(torch.isfinite(parameter)).sum()
                for parameter in model.parameters()
                if parameter.requires_grad
            ))
            parameter_finite_absolute_maxima = torch.stack(tuple(
                torch.nan_to_num(
                    parameter.float(), nan=0.0, posinf=0.0, neginf=0.0
                ).abs().amax()
                for parameter in model.parameters()
                if parameter.requires_grad
            ))
        finite_value = finite.to(torch.int32)
        if world_size > 1 and not diloco_enabled:
            distributed.all_reduce(finite_value, op=distributed.ReduceOp.MIN)
        finite_since_report.mul_(finite_value)
        learning_rate = update_learning_rate(
            optimizer,
            configuration,
            int(state["optimizer_updates"]),
        )
        optimizer.step(found_inf=1 - finite_value)
        next_update = int(state["optimizer_updates"]) + 1
        adoption = (
            None if diloco is None else diloco.maybe_exchange(
                step_end=next_update,
                example_end=int(state["local_images_seen"]) + physical,
            )
        )
        if adoption is not None:
            optimizer.apply_master_deltas_(adoption.parameter_deltas)
        synchronizer.zero()
        phase_trace.end("optimizer")

        tree_statistics = (
            sparse_reconstruction_tree_statistics(
                model_forward.decoding,
                prepared,
                model_forward.on_policy_targets,
                loss_workspace,
            )
            if report_step
            else None
        )
        if control_step:
            control_values, control_documents = curriculum_observation_tensors(
                coefficients=coefficients,
                model_forward=model_forward,
                policy_operands=policy_arena.operands,
                losses=losses,
                documents=documents,
                world_size=world_size,
                synchronize_ranks=world_size > 1 and not diloco_enabled,
            )
            if not curriculum_controller.enqueue(
                control_values,
                documents=control_documents,
                scales=scales,
            ):
                raise RuntimeError("curriculum observation arrival backpressured")
        phase_trace.end("training_statistics")

        state["steps"] = int(state["steps"]) + 1
        state["optimizer_updates"] = next_update
        state["images_seen"] = int(state["images_seen"]) + image_stride
        state["local_images_seen"] = int(state["local_images_seen"]) + physical
        state["training_seconds"] = carried_seconds + time.perf_counter() - run_started
        report_images += physical

        if report_step:
            report_finished = torch.cuda.Event(enable_timing=True)
            report_finished.record()
            source_statistics = data_module.source_statistics(
                coefficients,
                tree_statistics.target_law.document_row_counts,
            )
            source_finite, source_nonfinite_rows, source_absolute_maximum = (
                counted_finite_statistics(
                    coefficients.values,
                    coefficients.logical_row_count,
                    valid_counts=coefficients.valid_counts,
                )
            )
            a_content_finite, _, a_content_absolute_maximum = (
                counted_finite_statistics(
                    model_forward.auxiliary_states.a_content_latents,
                    model_forward.a_route.logical_row_count,
                )
            )
            public_content_finite, _, public_content_absolute_maximum = (
                counted_finite_statistics(
                    model_forward.encoding.content_latents,
                    model_forward.b_route.logical_row_count,
                )
            )
            (
                decoded_coefficient_finite,
                decoded_coefficient_nonfinite_rows,
                decoded_coefficient_absolute_maximum,
            ) = counted_finite_statistics(
                model_forward.decoding.values,
                model_forward.decoding.logical_row_count,
                valid_counts=model_forward.on_policy_targets.valid_counts,
            )
            a_document_route_fit = counted_epsilon_ztc_document_field_fit(
                model_forward.auxiliary_states.a_estimate.field.log_critical_epsilon,
                model_forward.auxiliary_states.a_estimate.field.precision,
                model_forward.auxiliary_states.a_estimate.program.field.log_critical_epsilon,
                model_forward.auxiliary_states.a_estimate.program.field.precision,
                model_workspace.a_rvq.document_offsets,
                model_forward.auxiliary_states.a_field_logical_row_count,
                loss_workspace.a_document_route_fit,
            )
            b_document_route_fit = counted_epsilon_ztc_document_field_fit(
                model_forward.auxiliary_states.b_estimate.field.log_critical_epsilon,
                model_forward.auxiliary_states.b_estimate.field.precision,
                model_forward.auxiliary_states.b_estimate.program.field.log_critical_epsilon,
                model_forward.auxiliary_states.b_estimate.program.field.precision,
                model_workspace.b_rvq.document_offsets,
                model_forward.auxiliary_states.b_field_logical_row_count,
                loss_workspace.b_document_route_fit,
            )
            values = transfer_tensors({
                "optimization_objective": optimization_objective,
                "reconstruction_loss": losses.coefficient,
                "epsilon_ztc_field_objective": losses.epsilon_ztc_field,
                "support_total_by_scale": losses.support_total_by_scale,
                "support_prefix_by_scale": losses.support_prefix_by_scale,
                "support_band_relative_by_scale": (
                    losses.support_band_relative_by_scale
                ),
                "support_marginal_gain_by_scale": (
                    losses.support_marginal_gain_by_scale
                ),
                "support_inactive_leakage_by_scale": (
                    losses.support_inactive_leakage_by_scale
                ),
                "support_document_mean_by_scale": (
                    losses.support_document_mean_by_scale
                ),
                "support_document_rms_by_scale": (
                    losses.support_document_rms_by_scale
                ),
                "support_document_covariance_by_scale": (
                    losses.support_document_covariance_by_scale
                ),
                "coefficient_mse_by_scale": losses.coefficient_by_scale,
                "normalized_target_mean_by_scale": (
                    losses.normalized_target_mean_by_scale
                ),
                "normalized_target_rms_by_scale": (
                    losses.normalized_target_rms_by_scale
                ),
                "normalized_target_std_by_scale": (
                    losses.normalized_target_std_by_scale
                ),
                "normalization_log2_scale_rmse_by_scale": (
                    losses.normalization_log2_scale_rmse_by_scale
                ),
                "normalization_scale_finite_fraction_by_scale": (
                    losses.normalization_scale_finite_fraction_by_scale
                ),
                "normalized_detail_moment_dispersion": (
                    losses.normalized_detail_moment_dispersion
                ),
                "a_route_nll": losses.a_route_nll,
                "b_route_nll": losses.b_route_nll,
                "a_route_accuracy": losses.a_route_accuracy,
                "b_route_accuracy": losses.b_route_accuracy,
                "a_route_perplexity": losses.a_route_perplexity,
                "b_route_perplexity": losses.b_route_perplexity,
                **(
                    {}
                    if successor_losses is None
                    else {
                        "successor_teacher_nll": successor_losses.teacher_nll,
                        "successor_student_nll": successor_losses.student_nll,
                        "successor_decoder_nll": successor_losses.decoder_nll,
                        "successor_information_gap": successor_losses.information_gap,
                        "successor_teacher_accuracy": successor_losses.teacher_accuracy,
                        "successor_decoder_accuracy": successor_losses.decoder_accuracy,
                    }
                ),
                "a_epsilon_ztc_target_nll": losses.a_target_nll,
                "a_epsilon_ztc_unquantized_accuracy": (
                    losses.a_unquantized_accuracy
                ),
                "b_epsilon_ztc_unquantized_accuracy": (
                    losses.b_unquantized_accuracy
                ),
                "b_epsilon_ztc_location_mae": losses.b_location_mae,
                "a_b_epsilon_ztc_location_mae": losses.a_b_location_mae,
                "metadata_rvq_fit": losses.metadata_rvq_fit,
                "route_rvq_fit": losses.route_rvq_fit,
                "a_route_field_fit": model_forward.encoding.a_route_field_fit_loss,
                "a_route_latent_fit": model_forward.encoding.a_route_latent_fit_loss,
                "b_route_field_fit": model_forward.encoding.b_route_field_fit_loss,
                "b_route_latent_fit": model_forward.encoding.b_route_latent_fit_loss,
                "a_route_code_entropy_bits": (
                    model_forward.encoding.a_route_entropy_bits_per_document
                ),
                "b_route_code_entropy_bits": (
                    model_forward.encoding.b_route_entropy_bits_per_document
                ),
                "a_route_code_token_ids": (
                    model_forward.auxiliary_states.a_estimate.program.token_ids
                ),
                "b_route_code_token_ids": (
                    model_forward.auxiliary_states.b_estimate.program.token_ids
                ),
                "a_route_code_document_offsets": (
                    model_forward.auxiliary_states.a_estimate.program
                    .token_document_offsets
                ),
                "b_route_code_document_offsets": (
                    model_forward.auxiliary_states.b_estimate.program
                    .token_document_offsets
                ),
                "a_route_code_active_stage_counts": (
                    model_forward.auxiliary_states.a_estimate.program
                    .active_stage_counts
                ),
                "b_route_code_active_stage_counts": (
                    model_forward.auxiliary_states.b_estimate.program
                    .active_stage_counts
                ),
                "a_route_document_field_fit": a_document_route_fit,
                "b_route_document_field_fit": b_document_route_fit,
                "a_pre_rvq_context_finite": model_forward.auxiliary_states.a_estimate.pre_rvq_context_finite_fraction,
                "b_pre_rvq_context_finite": model_forward.auxiliary_states.b_estimate.pre_rvq_context_finite_fraction,
                "a_pre_rvq_field_finite": model_forward.auxiliary_states.a_estimate.pre_rvq_field_finite_fraction,
                "b_pre_rvq_field_finite": model_forward.auxiliary_states.b_estimate.pre_rvq_field_finite_fraction,
                "source_coefficient_finite": source_finite,
                "source_coefficient_absolute_maximum": (
                    source_absolute_maximum
                ),
                "source_coefficient_nonfinite_rows_by_scale": (
                    counted_nonfinite_rows_by_scale(
                        source_nonfinite_rows,
                        coefficients.scale_ids,
                        coefficients.logical_row_count,
                        scales,
                    )
                ),
                "a_content_latent_finite": a_content_finite,
                "a_content_latent_absolute_maximum": (
                    a_content_absolute_maximum
                ),
                "public_content_latent_finite": public_content_finite,
                "public_content_latent_absolute_maximum": (
                    public_content_absolute_maximum
                ),
                "decoded_coefficient_finite": decoded_coefficient_finite,
                "decoded_coefficient_absolute_maximum": (
                    decoded_coefficient_absolute_maximum
                ),
                "decoded_coefficient_nonfinite_rows_by_scale": (
                    counted_nonfinite_rows_by_scale(
                        decoded_coefficient_nonfinite_rows,
                        model_forward.decoding.scale_ids,
                        model_forward.decoding.logical_row_count,
                        scales,
                    )
                ),
                "decoded_metadata_descriptor_finite": torch.isfinite(
                    model_forward.auxiliary_states
                    .decoded_document_scale_input_scales
                ).to(torch.float32).mean(),
                "decoded_metadata_descriptor_absolute_maximum": (
                    torch.nan_to_num(
                        model_forward.auxiliary_states
                        .decoded_document_scale_input_scales,
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    ).abs().amax()
                ),
                "a_selected_fraction": policy_arena.operands.a_estimator_selections[:documents].float().mean(),
                "b_selected_fraction": policy_arena.operands.b_estimator_selections[:documents].float().mean(),
                "dense_control_selected_fraction": (
                    ~policy_arena.operands.a_estimator_selections[:documents]
                    & ~policy_arena.operands.b_estimator_selections[:documents]
                ).float().mean(),
                "a_rvq_active_stage_count": policy_arena.operands.a_rvq_active_stage_counts[:documents].float().mean(),
                "b_rvq_active_stage_count": policy_arena.operands.b_rvq_active_stage_counts[:documents].float().mean(),
                "ground_truth_rows": coefficients.logical_row_count,
                "a_rows": model_forward.a_route.logical_row_count,
                "b_rows": model_forward.b_route.logical_row_count,
                "gradient_norm": gradient_norm,
                "finite_update": finite_value,
                "finite_since_report": finite_since_report,
                "gradient_finite_fractions": gradient_finite_fractions,
                "gradient_nonfinite_counts": gradient_nonfinite_counts,
                "gradient_finite_absolute_maxima": (
                    gradient_finite_absolute_maxima
                ),
                "parameter_finite_fractions": parameter_finite_fractions,
                "parameter_nonfinite_counts": parameter_nonfinite_counts,
                "parameter_finite_absolute_maxima": (
                    parameter_finite_absolute_maxima
                ),
                "executed_scale_js": tree_statistics.scale_row_distribution_js,
                "executed_row_ratio": tree_statistics.reconstructed_to_target_row_ratio,
                "successor_mask_js": tree_statistics.successor_mask_distribution_js,
                "successor_mask_accuracy": tree_statistics.successor_mask_accuracy,
                "executed_document_row_wasserstein": (
                    tree_statistics.executed_distribution
                    .document_log2_row_count_wasserstein
                ),
                "executed_document_row_error": (
                    tree_statistics.executed_distribution
                    .document_log2_row_ratio_absolute_mean
                ),
                "executed_branching_js": (
                    tree_statistics.executed_distribution
                    .branching_arity_distribution_js
                ),
                "executed_depth_error": (
                    tree_statistics.executed_distribution
                    .normalized_deepest_scale_absolute_error
                ),
                "decoded_document_row_wasserstein": (
                    tree_statistics.decoded_coefficient_distribution
                    .document_log2_row_count_wasserstein
                ),
                "decoded_branching_js": (
                    tree_statistics.decoded_coefficient_distribution
                    .branching_arity_distribution_js
                ),
                "decoded_depth_error": (
                    tree_statistics.decoded_coefficient_distribution
                    .normalized_deepest_scale_absolute_error
                ),
                **source_statistics,
            })
            report_seconds = report_started.elapsed_time(report_finished) / 1000.0
            phase_seconds = phase_trace.collect()
            curriculum_controller.drain_ready()

            def scalar(name):
                return values[name][0]

            def rvq_code_statistics(prefix):
                stage_count = model.config.epsilon_ztc_field.rvq_stage_count
                codebook_size = (
                    model.config.epsilon_ztc_field.rvq_codebook_size
                )
                active = tuple(
                    int(value)
                    for value in values[
                        f"{prefix}_route_code_active_stage_counts"
                    ][:documents]
                )
                offsets = tuple(
                    int(value)
                    for value in values[
                        f"{prefix}_route_code_document_offsets"
                    ][: documents + 1]
                )
                tokens = values[f"{prefix}_route_code_token_ids"]
                document_fit = values[f"{prefix}_route_document_field_fit"]
                prefix_histogram = [0] * (stage_count + 1)
                usage = [[0] * codebook_size for _ in range(stage_count)]
                fit_total = [0.0] * (stage_count + 1)
                fit_count = [0] * (stage_count + 1)
                for document, count in enumerate(active):
                    prefix_histogram[count] += 1
                    fit_total[count] += float(document_fit[document])
                    fit_count[count] += 1
                    begin = offsets[document]
                    for stage in range(count):
                        usage[stage][int(tokens[begin + stage])] += 1
                return {
                    "entropy_bits": scalar(
                        f"{prefix}_route_code_entropy_bits"
                    ),
                    "prefix_length_histogram": prefix_histogram,
                    "code_usage_by_stage": usage,
                    "field_fit_by_prefix_length": [
                        {
                            "prefix_tokens": count,
                            "documents": fit_count[count],
                            "mean": (
                                fit_total[count] / fit_count[count]
                                if fit_count[count]
                                else None
                            ),
                        }
                        for count in range(stage_count + 1)
                    ],
                }

            nonfinite_gradient_parameters = {
                name: {
                    "nonfinite_coordinates": int(nonfinite_count),
                    "finite_fraction": finite_fraction,
                    "finite_absolute_maximum": finite_absolute_maximum,
                }
                for (
                    name,
                    finite_fraction,
                    nonfinite_count,
                    finite_absolute_maximum,
                ) in zip(
                        gradient_parameter_names,
                        values["gradient_finite_fractions"],
                        values["gradient_nonfinite_counts"],
                        values["gradient_finite_absolute_maxima"],
                        strict=True,
                    )
                if nonfinite_count
            }
            nonfinite_model_parameters = {
                name: {
                    "nonfinite_coordinates": int(nonfinite_count),
                    "finite_fraction": finite_fraction,
                    "finite_absolute_maximum": finite_absolute_maximum,
                }
                for (
                    name,
                    finite_fraction,
                    nonfinite_count,
                    finite_absolute_maximum,
                ) in zip(
                    gradient_parameter_names,
                    values["parameter_finite_fractions"],
                    values["parameter_nonfinite_counts"],
                    values["parameter_finite_absolute_maxima"],
                    strict=True,
                )
                if nonfinite_count
            }

            telemetry.write(json.dumps({
                "phase": "training",
                "step": state["steps"],
                "optimizer_updates": state["optimizer_updates"],
                "images_seen": state["images_seen"],
                "local_images_seen": state["local_images_seen"],
                "training_seconds": state["training_seconds"],
                "images_per_second": report_images / report_seconds,
                "phase_seconds": phase_seconds,
                "model_calls_this_update": 1,
                "optimizer_update_applied": bool(scalar("finite_update")),
                "model_call_documents": physical,
                "active_scale_count": curriculum.active_scale_count,
                "workspace_row_capacity": model_capacity[0],
                "streaming_preembed_expected_rows_per_document": (
                    streaming_expected_rows_per_document
                ),
                "learning_rate": learning_rate,
                "loss": scalar("reconstruction_loss"),
                "epsilon_ztc_field_objective": scalar(
                    "epsilon_ztc_field_objective"
                ),
                "optimization_objective": scalar("optimization_objective"),
                "loss_components": {
                    "total": values["support_total_by_scale"],
                    "prefix": values["support_prefix_by_scale"],
                    "band_relative": values[
                        "support_band_relative_by_scale"
                    ],
                    "marginal_gain": values[
                        "support_marginal_gain_by_scale"
                    ],
                    "inactive_leakage": values[
                        "support_inactive_leakage_by_scale"
                    ],
                    "document_mean": values[
                        "support_document_mean_by_scale"
                    ],
                    "document_rms": values[
                        "support_document_rms_by_scale"
                    ],
                    "document_covariance": values[
                        "support_document_covariance_by_scale"
                    ],
                },
                "coefficient_mse_by_scale": values[
                    "coefficient_mse_by_scale"
                ],
                "normalized_target_mean_by_scale": values[
                    "normalized_target_mean_by_scale"
                ],
                "normalized_target_rms_by_scale": values[
                    "normalized_target_rms_by_scale"
                ],
                "normalized_target_std_by_scale": values[
                    "normalized_target_std_by_scale"
                ],
                "normalization_log2_scale_rmse_by_scale": values[
                    "normalization_log2_scale_rmse_by_scale"
                ],
                "normalization_scale_finite_fraction_by_scale": values[
                    "normalization_scale_finite_fraction_by_scale"
                ],
                "normalized_detail_moment_dispersion": scalar(
                    "normalized_detail_moment_dispersion"
                ),
                "a_route_nll": scalar("a_route_nll"),
                "b_route_nll": scalar("b_route_nll"),
                "a_route_accuracy": scalar("a_route_accuracy"),
                "b_route_accuracy": scalar("b_route_accuracy"),
                "a_route_perplexity": scalar("a_route_perplexity"),
                "b_route_perplexity": scalar("b_route_perplexity"),
                "epsilon_successor": (
                    None
                    if successor_losses is None
                    else {
                        "teacher_nll": scalar("successor_teacher_nll"),
                        "student_nll": scalar("successor_student_nll"),
                        "decoder_nll": scalar("successor_decoder_nll"),
                        "information_gap": scalar(
                            "successor_information_gap"
                        ),
                        "teacher_accuracy": scalar(
                            "successor_teacher_accuracy"
                        ),
                        "decoder_accuracy": scalar(
                            "successor_decoder_accuracy"
                        ),
                    }
                ),
                "a_epsilon_ztc_target_nll": scalar(
                    "a_epsilon_ztc_target_nll"
                ),
                "a_epsilon_ztc_unquantized_accuracy": scalar(
                    "a_epsilon_ztc_unquantized_accuracy"
                ),
                "b_epsilon_ztc_unquantized_accuracy": scalar(
                    "b_epsilon_ztc_unquantized_accuracy"
                ),
                "b_epsilon_ztc_location_mae": scalar(
                    "b_epsilon_ztc_location_mae"
                ),
                "a_b_epsilon_ztc_location_mae": scalar(
                    "a_b_epsilon_ztc_location_mae"
                ),
                "a_ground_truth_route_perplexity_ema": math.exp(
                    min(float(state["a_ground_truth_nll_ema"]), 80.0)
                ),
                "b_ground_truth_route_perplexity_ema": math.exp(
                    min(float(state["b_ground_truth_nll_ema"]), 80.0)
                ),
                "a_estimator_probability": a_probability,
                "b_estimator_probability": b_probability,
                "a_estimator_selection_fraction": scalar("a_selected_fraction"),
                "b_estimator_selection_fraction": scalar("b_selected_fraction"),
                "dense_control_selection_fraction": scalar(
                    "dense_control_selected_fraction"
                ),
                "a_rvq_active_stage_count": scalar(
                    "a_rvq_active_stage_count"
                ),
                "b_rvq_active_stage_count": scalar(
                    "b_rvq_active_stage_count"
                ),
                "task_data_distribution_fraction": training_fraction,
                "rvq_sampling_temperature": sampled_distribution[
                    "rvq_temperature"
                ],
                "rvq_prefix_dropout_probability": sampled_distribution[
                    "rvq_prefix_dropout_probability"
                ],
                "metadata_rvq_fit_loss": scalar("metadata_rvq_fit"),
                "epsilon_ztc_field_rvq_fit_loss": scalar("route_rvq_fit"),
                "a_epsilon_ztc_field_fit_loss": scalar("a_route_field_fit"),
                "a_epsilon_ztc_latent_fit_loss": scalar("a_route_latent_fit"),
                "b_epsilon_ztc_field_fit_loss": scalar("b_route_field_fit"),
                "b_epsilon_ztc_latent_fit_loss": scalar("b_route_latent_fit"),
                "rvq_route_codes": {
                    "a": rvq_code_statistics("a"),
                    "b": rvq_code_statistics("b"),
                },
                "a_pre_rvq_context_finite_fraction": scalar(
                    "a_pre_rvq_context_finite"
                ),
                "b_pre_rvq_context_finite_fraction": scalar(
                    "b_pre_rvq_context_finite"
                ),
                "a_pre_rvq_field_finite_fraction": scalar(
                    "a_pre_rvq_field_finite"
                ),
                "b_pre_rvq_field_finite_fraction": scalar(
                    "b_pre_rvq_field_finite"
                ),
                "source_coefficient_finite_fraction": scalar(
                    "source_coefficient_finite"
                ),
                "source_coefficient_absolute_maximum": scalar(
                    "source_coefficient_absolute_maximum"
                ),
                "source_coefficient_nonfinite_rows_by_scale": list(
                    values["source_coefficient_nonfinite_rows_by_scale"]
                ),
                "a_content_latent_finite_fraction": scalar(
                    "a_content_latent_finite"
                ),
                "a_content_latent_absolute_maximum": scalar(
                    "a_content_latent_absolute_maximum"
                ),
                "public_content_latent_finite_fraction": scalar(
                    "public_content_latent_finite"
                ),
                "public_content_latent_absolute_maximum": scalar(
                    "public_content_latent_absolute_maximum"
                ),
                "decoded_coefficient_finite_fraction": scalar(
                    "decoded_coefficient_finite"
                ),
                "decoded_coefficient_absolute_maximum": scalar(
                    "decoded_coefficient_absolute_maximum"
                ),
                "decoded_coefficient_nonfinite_rows_by_scale": list(
                    values["decoded_coefficient_nonfinite_rows_by_scale"]
                ),
                "decoded_metadata_scale_finite_fraction": scalar(
                    "decoded_metadata_descriptor_finite"
                ),
                "decoded_metadata_scale_absolute_maximum": scalar(
                    "decoded_metadata_descriptor_absolute_maximum"
                ),
                "ground_truth_sparse_rows": int(scalar("ground_truth_rows")),
                "source_distribution": {
                    name: values[name]
                    for name in source_statistics
                },
                "a_sparse_rows": int(scalar("a_rows")),
                "b_sparse_rows": int(scalar("b_rows")),
                "executed_vs_ground_truth_scale_js": scalar("executed_scale_js"),
                "executed_to_ground_truth_row_ratio": scalar("executed_row_ratio"),
                "successor_mask_distribution_js": scalar("successor_mask_js"),
                "successor_mask_accuracy": scalar("successor_mask_accuracy"),
                "executed_document_log2_row_count_wasserstein": scalar(
                    "executed_document_row_wasserstein"
                ),
                "executed_document_log2_row_ratio_absolute_mean": scalar(
                    "executed_document_row_error"
                ),
                "executed_branching_arity_distribution_js": scalar(
                    "executed_branching_js"
                ),
                "executed_normalized_deepest_scale_absolute_error": scalar(
                    "executed_depth_error"
                ),
                "decoded_document_log2_row_count_wasserstein": scalar(
                    "decoded_document_row_wasserstein"
                ),
                "decoded_branching_arity_distribution_js": scalar(
                    "decoded_branching_js"
                ),
                "decoded_normalized_deepest_scale_absolute_error": scalar(
                    "decoded_depth_error"
                ),
                "gradient_norm": scalar("gradient_norm"),
                "nonfinite_gradient_parameters": (
                    nonfinite_gradient_parameters
                ),
                "nonfinite_model_parameters": nonfinite_model_parameters,
                "finite_since_report": bool(scalar("finite_since_report")),
                "curriculum": curriculum_controller.latest,
                "diloco": None if diloco is None else diloco.telemetry(),
                "outer_update": (
                    None if adoption is None else adoption.telemetry
                ),
            }, sort_keys=True) + "\n")
            telemetry.flush()
            report_started = torch.cuda.Event(enable_timing=True)
            report_started.record()
            report_images = 0
            finite_since_report.fill_(1)

        del model_forward
        del losses
        del tree_statistics
        del gradient_norm
        del finite
        del finite_value
        if report_step:
            del values
            del gradient_finite_fractions
            del gradient_nonfinite_counts
            del gradient_finite_absolute_maxima

        data_module.release_coefficient_program(
            current[2], torch.cuda.current_stream(device)
        )

        expired = float(state["training_seconds"]) >= maximum_seconds
        outer_boundary = (
            diloco_enabled and int(state["steps"]) % outer_interval == 0
        )
        expiration_boundary = (
            outer_boundary if diloco_enabled else (world_size == 1 or report_step)
        )
        should_stop = False
        if expiration_boundary:
            expiration_status.fill_(int(expired) if rank == 0 else 0)
            if world_size > 1:
                distributed.broadcast(expiration_status, src=0)
            should_stop = bool(expiration_status)
        if should_stop:
            break
        if float(state["training_seconds"]) >= next_checkpoint:
            curriculum_controller.finish()
            enqueue_evaluation("periodic_evaluation")
            next_checkpoint += checkpoint_interval

    curriculum_controller.finish()
    if pending_source is not None:
        unused, _distribution, _fraction = pending_source
        retire_source(data_module, unused[2])
        data_module.release_coefficient_program(
            unused[2], torch.cuda.current_stream(device)
        )
    state["resolution_curriculum"] = curriculum.state_dict()
    if diloco is not None:
        diloco.finish(
            step_end=int(state["optimizer_updates"]),
            example_end=int(state["local_images_seen"]),
        )
    final_path = checkpoint_path(ROOT, configuration, "final.pt")
    enqueue_evaluation("final_evaluation", wait=True)
    save_training_checkpoint(
        final_path,
        model,
        optimizer,
        state,
        configuration,
        diloco,
        rank,
        checkpoint_format=CHECKPOINT_FORMAT,
    )
    if intermittent_writer is not None:
        intermittent_writer.finish()
    telemetry.close()
    if world_size > 1:
        distributed.destroy_process_group()
    return rank_path(final_path, rank)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--diloco-deployment", type=Path)
    parser.add_argument("--island-name")
    arguments = parser.parse_args()
    print(train(
        arguments.configuration,
        resume_path=arguments.resume,
        deployment_path=arguments.diloco_deployment,
        island_name=arguments.island_name,
    ))


if __name__ == "__main__":
    main()
