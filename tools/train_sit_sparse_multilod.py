"""One-NFE training for the counted sparse multi-LOD spectral tokenizer."""

from argparse import ArgumentParser
from functools import partial
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import cast

import torch
import torch.distributed as distributed


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.compiled_execution import compile_codec_model  # noqa: E402
from codec.diloco import DiLoCoIsland  # noqa: E402
from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    bind_model_accelerator_backends,
    bind_projection_accelerator_backend,
    build_codec,
    load_configuration,
)
from codec.sit_configuration_io import select_configuration_fold  # noqa: E402
from codec.sit_sparse_training_curriculum import (  # noqa: E402
    SparseCurriculumController,
    curriculum_observation_tensors,
)
from codec.sit_sparse_training_evaluation import (  # noqa: E402
    SparseTrainingEvaluationPublisher,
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
from codec.sit_sparse_training_reporting import (  # noqa: E402
    SparseTrainingReporter,
)
from codec.sit_sparse_training_update import (  # noqa: E402
    sparse_training_forward_backward,
)
from de_fault_transformer.optimizer import FP32MasterAdamW  # noqa: E402
from de_fault_transformer.tensor_cuda_graph import TensorCudaGraphCall  # noqa: E402
from de_fault_transformer.train import OverlappedGradientAccumulator  # noqa: E402
from src.data import (  # noqa: E402
    ScaleSupportCurriculum,
    SparseTaskDistribution,
    allocate_sparse_coefficient_token_workspace,
    estimator_probability_from_route_nll,
    open_sparse_multilod_autoencoding_data_module,
    prepare_sparse_multilod_corpus_initialization,
    prepare_sparse_multilod_ground_truth_batch,
    release_sparse_coefficient_program,
    sparse_metadata_token_capacity_per_document,
    staged_sparse_policy_operands,
)
from src.dnn.modules import (  # noqa: E402
    ContinuousSpectralImageTokenizer,
)
from src.losses import allocate_sparse_multilod_loss_workspace  # noqa: E402


CHECKPOINT_FORMAT = "sit_sparse_multilod_training_v8_channel_lanes"


def train(
    configuration_path: Path,
    *,
    fold_index: int | None,
    resume_path: Path | None,
    deployment_path: Path | None,
    island_name: str | None,
) -> Path:
    configuration = select_configuration_fold(
        load_configuration(configuration_path), fold_index
    )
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
        build_codec(model_values, device=device, dtype=dtype),
    ).to(device).train()
    if bool(training["activation_recomputation"]):
        model.encoder.backbone.enable_layer_recomputation_()
        model.decoder.backbone.enable_layer_recomputation_()
    # Whole issued-forward compilation is the configured `compiler` boundary;
    # the sparse candidate chain disables it unless an experiment enables it.
    compile_codec_model(model, configuration)
    physical = int(training["physical_microbatch"])
    data_module = open_sparse_multilod_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=configuration["data"],
        device=device,
        policy_document_capacity=physical,
    )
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
    metadata_token_capacity_per_document = (
        sparse_metadata_token_capacity_per_document(
            data_module,
            model.encoder.maximum_single_row_metadata_token_count
        )
    )

    category_count = 2
    token_workspaces = [None, None]
    token_capacities = [(0, 0, 0, 0), (0, 0, 0, 0)]
    metadata_descriptor_width = int(
        model_values["metadata_rvq"]["descriptor_width"]
    )
    state = {
        "steps": 0,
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
        if checkpoint["format"] != CHECKPOINT_FORMAT:
            raise ValueError(
                "checkpoint predates mandatory runtime channel lanes; "
                "fixed-channel projection weights cannot be reinterpreted"
            )
        model.load_state_dict(checkpoint["model_state"], strict=True)
        state = dict(checkpoint["training_state"])
        state.pop("optimizer_updates", None)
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
    policy_seed = (
        int(runtime["cuda_seed"])
        ^ ((rank + 1) * 0x517CC1B727220A95)
        ^ ((island_id + 1) * 0x6C8E9CF570932BD5)
    ) & 0x7FFFFFFFFFFFFFFF
    if checkpoint is None:
        initial_distribution = task_distribution.values(
            0.0, a_quality=0.0, b_quality=0.0
        )
        data_module, initial = stage_source(
            data_module,
            configuration,
            images_seen=0,
            scale_count=curriculum.active_scale_count,
            rank=rank,
            island_id=0,
            island_count=1,
            image_stride=physical * world_size,
            a_estimator_probability=initial_distribution["a_probability"],
            b_estimator_probability=initial_distribution["b_probability"],
            rvq_sampling_temperature=initial_distribution["rvq_temperature"],
            rvq_prefix_dropout_probability=initial_distribution[
                "rvq_prefix_dropout_probability"
            ],
            minimum_rvq_prefix_tokens=minimum_rvq_prefix_tokens,
            maximum_rvq_prefix_tokens=(
                model.config.epsilon_ztc_field.rvq_stage_count
            ),
            policy_rng_counter=0,
            policy_seed=policy_seed,
        )
        data_module, coefficients = retire_source(data_module, initial[2])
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
        corpus = prepare_sparse_multilod_corpus_initialization(
            data_module, coefficients, token_workspaces[initial_slot]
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
        data_module = release_sparse_coefficient_program(
            data_module, initial[2], torch.cuda.current_stream(device)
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
    reporter = SparseTrainingReporter(
        telemetry_path=telemetry_path,
        append=checkpoint is not None,
        device=device,
        dtype=DTYPES[str(configuration["telemetry"]["dtype"])],
        model=model,
        data_module=data_module,
        gradient_parameter_names=gradient_parameter_names,
        initial_applied_optimizer_updates=(
            0
            if checkpoint is None
            else int(checkpoint["optimizer_state"]["step"])
        ),
    )
    model_workspace = None
    loss_workspace = None
    graph_training_update = bool(training["cuda_graph_training_update"])
    training_graphs = [None for _workspace in token_workspaces]
    training_graph_pool = (
        torch.cuda.graph_pool_handle() if graph_training_update else None
    )
    model_capacity = (
        0,
        0,
        0,
        physical,
        configured_scale_capacity,
        metadata_token_capacity_per_document,
        0,
        0,
    )
    curriculum_controller = SparseCurriculumController(
        device=device,
        dtype=DTYPES[str(configuration["telemetry"]["dtype"])],
        training=training,
        state=state,
        curriculum=curriculum,
    )
    accepted_since_report = torch.ones((), dtype=torch.int32, device=device)
    expiration_status = torch.zeros((), dtype=torch.int32, device=device)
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
    field_log_epsilon_anchors = torch.tensor(
        tuple(
            float(value)
            for value in configuration["loss"]["epsilon_ztc_field"][
                "anchor_epsilons"
            ]
        ),
        dtype=torch.float32,
        device=device,
    ).log()
    loss_accumulation_dtype = DTYPES[
        str(configuration["loss"]["accumulation_dtype"])
    ]
    loss_configuration = dict(configuration["loss"])
    loss_configuration["scale_weights"] = torch.tensor(
        tuple(float(value) for value in configuration["loss"]["scale_weights"]),
        dtype=loss_accumulation_dtype,
        device=device,
    )
    loss_configuration["inactive_leakage_scale_weights"] = torch.tensor(
        tuple(
            float(value)
            for value in configuration["loss"][
                "inactive_leakage_scale_weights"
            ]
        ),
        dtype=loss_accumulation_dtype,
        device=device,
    )
    evaluation_publisher = SparseTrainingEvaluationPublisher(
        project_root=ROOT,
        configuration=configuration,
        checkpoint_format=CHECKPOINT_FORMAT,
        model=model,
        state=state,
        rank=rank,
        island_id=island_id,
        device=device,
    )

    if checkpoint is None:
        evaluation_publisher.enqueue("initial_evaluation")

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
    data_module, current = stage_source(
        data_module,
        configuration,
        images_seen=int(state["images_seen"]),
        scale_count=curriculum.active_scale_count,
        rank=rank,
        island_id=island_id,
        island_count=island_count,
        image_stride=image_stride,
        a_estimator_probability=sampled_distribution["a_probability"],
        b_estimator_probability=sampled_distribution["b_probability"],
        rvq_sampling_temperature=sampled_distribution["rvq_temperature"],
        rvq_prefix_dropout_probability=sampled_distribution[
            "rvq_prefix_dropout_probability"
        ],
        minimum_rvq_prefix_tokens=minimum_rvq_prefix_tokens,
        maximum_rvq_prefix_tokens=(
            model.config.epsilon_ztc_field.rvq_stage_count
        ),
        policy_rng_counter=int(state["steps"]),
        policy_seed=policy_seed,
    )

    while True:
        reporter.begin_step()
        curriculum_controller.drain_ready()
        data_module, coefficients = retire_source(data_module, current[2])
        reporter.end_phase("source_coefficient_production")

        next_training_fraction = min(
            1.0,
            float(state["training_seconds"])
            / max(float(training["maximum_training_seconds"]), 1.0e-12),
        )
        next_a_quality = estimator_probability_from_route_nll(
            float(state["a_ground_truth_nll_ema"])
        )
        next_b_quality = estimator_probability_from_route_nll(
            float(state["b_ground_truth_nll_ema"])
        )
        next_sampled_distribution = task_distribution.values(
            next_training_fraction,
            a_quality=next_a_quality,
            b_quality=next_b_quality,
        )
        data_module, next_source = stage_source(
            data_module,
            configuration,
            images_seen=int(state["images_seen"]) + image_stride,
            scale_count=curriculum.active_scale_count,
            rank=rank,
            island_id=island_id,
            island_count=island_count,
            image_stride=image_stride,
            a_estimator_probability=next_sampled_distribution[
                "a_probability"
            ],
            b_estimator_probability=next_sampled_distribution[
                "b_probability"
            ],
            rvq_sampling_temperature=next_sampled_distribution[
                "rvq_temperature"
            ],
            rvq_prefix_dropout_probability=next_sampled_distribution[
                "rvq_prefix_dropout_probability"
            ],
            minimum_rvq_prefix_tokens=minimum_rvq_prefix_tokens,
            maximum_rvq_prefix_tokens=(
                model.config.epsilon_ztc_field.rvq_stage_count
            ),
            policy_rng_counter=int(state["steps"]) + 1,
            policy_seed=policy_seed,
        )
        reporter.end_phase("source_operand_staging")
        documents = coefficients.document_scale_counts.shape[0]
        scales = coefficients.ground_truth_scale_squared_sums.shape[1]
        rows = coefficients.values.shape[0]
        slot_index = current[2].slot_index
        required_token_capacity = (
            rows,
            documents,
            max(scales, configured_scale_capacity),
            coefficients.values.shape[1],
        )
        if any(
            required > available
            for required, available in zip(
                required_token_capacity[:3],
                token_capacities[slot_index][:3],
                strict=True,
            )
        ) or (
            required_token_capacity[3] != token_capacities[slot_index][3]
        ):
            token_capacities[slot_index] = (
                max(
                    required_token_capacity[0],
                    token_capacities[slot_index][0],
                ),
                max(
                    required_token_capacity[1],
                    token_capacities[slot_index][1],
                ),
                max(
                    required_token_capacity[2],
                    token_capacities[slot_index][2],
                ),
                required_token_capacity[3],
            )
            token_workspaces[slot_index] = allocate_sparse_coefficient_token_workspace(
                coefficients.values,
                row_capacity=token_capacities[slot_index][0],
                document_capacity=token_capacities[slot_index][1],
                scale_capacity=token_capacities[slot_index][2],
                metadata_descriptor_width=metadata_descriptor_width,
            )
            training_graphs[slot_index] = None
        prepared = prepare_sparse_multilod_ground_truth_batch(
            data_module, coefficients, token_workspaces[slot_index]
        )
        a_row_capacity = rows
        b_row_capacity = rows
        channel_lane_capacity = model.channel_lane_capacity_for_reference(
            coefficients.values,
            rows,
        )
        required_model_capacity = (
            rows,
            a_row_capacity,
            b_row_capacity,
            documents,
            max(scales, configured_scale_capacity),
            metadata_token_capacity_per_document,
            channel_lane_capacity,
            coefficients.values.shape[1],
        )
        if model_workspace is None or any(
            required > available
            for required, available in zip(
                required_model_capacity[:7],
                model_capacity[:7],
                strict=True,
            )
        ) or required_model_capacity[7] != model_capacity[7]:
            model_capacity = (
                max(required_model_capacity[0], model_capacity[0]),
                max(required_model_capacity[1], model_capacity[1]),
                max(required_model_capacity[2], model_capacity[2]),
                max(documents, model_capacity[3]),
                max(scales, model_capacity[4]),
                max(required_model_capacity[5], model_capacity[5]),
                max(required_model_capacity[6], model_capacity[6]),
                required_model_capacity[7],
            )
            model_workspace = model.allocate_execution_workspace(
                coefficients.values,
                row_capacity=model_capacity[0],
                a_row_capacity=model_capacity[1],
                b_row_capacity=model_capacity[2],
                document_capacity=model_capacity[3],
                scale_capacity=model_capacity[4],
                metadata_token_capacity_per_document=model_capacity[5],
                channel_lane_capacity=model_capacity[6],
            )
            loss_workspace = None
            training_graphs = [None for _workspace in token_workspaces]
            training_graph_pool = torch.cuda.graph_pool_handle()
        reporter.end_phase("sparse_coefficient_resolution")
        a_probability = sampled_distribution["a_probability"]
        b_probability = sampled_distribution["b_probability"]
        policy_operands = staged_sparse_policy_operands(
            data_module, current[2]
        )
        reporter.end_phase("policy_operands")
        if loss_workspace is None:
            loss_workspace = allocate_sparse_multilod_loss_workspace(
                coefficients.values,
                row_capacity=model_capacity[0],
                teacher_row_capacity=model_capacity[1],
                decoder_row_capacity=model_capacity[2],
                field_row_capacity=model_capacity[1],
                row_width=coefficients.values.shape[1],
                document_capacity=model_capacity[3],
                scale_capacity=model_capacity[4],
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
        reporter.end_phase("loss_workspace")

        control_step = (int(state["steps"]) + 1) % control_interval == 0
        report_step = (int(state["steps"]) + 1) % telemetry_interval == 0
        reporter.begin_model_call()
        if graph_training_update:
            training_graph = training_graphs[slot_index]
            if training_graph is None:
                training_graph = TensorCudaGraphCall(
                    partial(
                        sparse_training_forward_backward,
                        model=model,
                        model_workspace=model_workspace,
                        loss_workspace=loss_workspace,
                        loss_configuration=loss_configuration,
                        field_log_epsilon_anchors=(
                            field_log_epsilon_anchors
                        ),
                        accumulation_dtype=loss_accumulation_dtype,
                        successor_configuration=successor_configuration,
                        successor_log_epsilons=successor_log_epsilons,
                        synchronizer=synchronizer,
                    ),
                    (prepared, policy_operands),
                    resident_operands=True,
                    pool=training_graph_pool,
                )
                training_graphs[slot_index] = training_graph
            update = training_graph.replay_resident()
        else:
            update = sparse_training_forward_backward(
                (prepared, policy_operands),
                model=model,
                model_workspace=model_workspace,
                loss_workspace=loss_workspace,
                loss_configuration=loss_configuration,
                field_log_epsilon_anchors=field_log_epsilon_anchors,
                accumulation_dtype=loss_accumulation_dtype,
                successor_configuration=successor_configuration,
                successor_log_epsilons=successor_log_epsilons,
                synchronizer=synchronizer,
            )
        observations = update.observations
        optimization_objective = update.optimization_objective
        reporter.end_phase("model_loss_backward")
        reporter.end_model_forward()

        gradient_norm, finite = synchronizer.norm_and_finiteness()
        maximum_gradient_norm = optimizer_values.get("maximum_gradient_norm")
        if maximum_gradient_norm is not None:
            gradient_scale = (
                gradient_norm.new_tensor(float(maximum_gradient_norm))
                / gradient_norm.clamp_min(1.0e-12)
            ).clamp_max(1.0)
            torch._foreach_mul_(synchronizer.gradients(), gradient_scale)
        numerically_finite = finite.to(torch.int32)
        transaction_complete = observations.transaction_complete
        update_accepted = numerically_finite.mul(transaction_complete)
        if world_size > 1 and not diloco_enabled:
            distributed.all_reduce(
                update_accepted,
                op=distributed.ReduceOp.MIN,
            )
        accepted_since_report.mul_(update_accepted)
        learning_rate = update_learning_rate(
            optimizer,
            configuration,
            int(state["steps"]),
        )
        optimizer.step(found_inf=1 - update_accepted)
        if report_step:
            gradient_statistics, parameter_statistics = (
                optimizer.finite_statistics()
            )
        next_attempt = int(state["steps"]) + 1
        adoption = (
            None if diloco is None else diloco.maybe_exchange(
                step_end=next_attempt,
                example_end=int(state["local_images_seen"]) + physical,
            )
        )
        if adoption is not None:
            optimizer.apply_master_deltas_(adoption.parameter_deltas)
        reporter.end_phase("optimizer")
        reporter.end_model_call()

        if control_step:
            control_values, control_documents = curriculum_observation_tensors(
                values=observations.curriculum_values,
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
        if not report_step:
            reporter.end_phase("training_statistics")

        state["steps"] = next_attempt
        state["images_seen"] = int(state["images_seen"]) + image_stride
        state["local_images_seen"] = int(state["local_images_seen"]) + physical
        state["training_seconds"] = carried_seconds + time.perf_counter() - run_started
        reporter.add_images(physical)

        if report_step:
            if not reporter.enqueue(
                coefficients=coefficients,
                model_values=observations.report_values,
                target_document_row_counts=(
                    observations.target_document_row_counts
                ),
                successor_enabled=successor_configuration is not None,
                optimization_objective=optimization_objective,
                gradient_norm=gradient_norm,
                numerically_finite=numerically_finite,
                transaction_complete=transaction_complete,
                update_accepted=update_accepted,
                accepted_since_report=accepted_since_report,
                applied_optimizer_updates=optimizer.fused_state.step,
                gradient_statistics=gradient_statistics,
                parameter_statistics=parameter_statistics,
                documents=documents,
                scales=scales,
                state=state,
                physical=physical,
                active_scale_count=curriculum.active_scale_count,
                model_row_capacities=model_capacity[:3],
                streaming_expected_rows_per_document=(
                    streaming_expected_rows_per_document
                ),
                learning_rate=learning_rate,
                a_probability=a_probability,
                b_probability=b_probability,
                training_fraction=training_fraction,
                sampled_distribution=sampled_distribution,
                curriculum=curriculum_controller.latest,
                diloco_telemetry=(
                    None if diloco is None else diloco.telemetry()
                ),
                adoption_telemetry=(
                    None if adoption is None else adoption.telemetry
                ),
            ):
                raise RuntimeError("training report arrival backpressured")

        del observations
        del gradient_norm
        del finite
        del numerically_finite
        del transaction_complete
        del update_accepted
        if report_step:
            del gradient_statistics
            del parameter_statistics

        data_module = release_sparse_coefficient_program(
            data_module, current[2], torch.cuda.current_stream(device)
        )
        current = next_source
        training_fraction = next_training_fraction
        sampled_distribution = next_sampled_distribution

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
            evaluation_publisher.enqueue("periodic_evaluation")
            next_checkpoint += checkpoint_interval

    data_module, _final_coefficients = retire_source(data_module, current[2])
    data_module = release_sparse_coefficient_program(
        data_module, current[2], torch.cuda.current_stream(device)
    )
    curriculum_controller.finish()
    state["resolution_curriculum"] = curriculum.state_dict()
    if diloco is not None:
        diloco.finish(
            step_end=int(state["steps"]),
            example_end=int(state["local_images_seen"]),
        )
    final_path = checkpoint_path(ROOT, configuration, "final.pt")
    evaluation_publisher.enqueue("final_evaluation", wait=True)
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
    evaluation_publisher.finish()
    reporter.finish()
    if world_size > 1:
        distributed.destroy_process_group()
    return rank_path(final_path, rank)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--fold-index", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--diloco-deployment", type=Path)
    parser.add_argument("--island-name")
    arguments = parser.parse_args()
    print(train(
        arguments.configuration,
        fold_index=arguments.fold_index,
        resume_path=arguments.resume,
        deployment_path=arguments.diloco_deployment,
        island_name=arguments.island_name,
    ))


if __name__ == "__main__":
    main()
