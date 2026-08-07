"""Distributed training over causally sampled sparse multi-LOD frontiers."""

from argparse import ArgumentParser
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
import time

import torch
import torch.distributed as distributed
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.diloco import DiLoCoIsland  # noqa: E402
from codec.compiled_execution import compile_codec_dnn_scopes  # noqa: E402
from codec.master_adamw import FP32MasterAdamW  # noqa: E402
from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    build_codec,
    load_configuration,
)
from de_fault_transformer.train import OverlappedGradientAccumulator  # noqa: E402
from src.data import (  # noqa: E402
    PreparedSampledSparseMultiLOD,
    ScaleSupportCurriculum,
    SparseFrontierSamplingConfig,
    compare_sparse_tree_laws,
    estimator_probability_from_perplexity,
    open_sparse_multilod_autoencoding_data_module,
    packed_sparse_document_cursors,
    pack_sparse_multilod_documents,
    sparse_tree_law_from_batch,
    sparse_tree_law_to,
)
from src.losses import (  # noqa: E402
    combine_sparse_reconstruction_tree_statistics,
    sparse_frontier_losses,
    sparse_multilod_losses,
    sparse_reconstruction_tree_statistics,
)
from src.dnn.modules.sparse_multilod_sit import (  # noqa: E402
    SparseMultiLODDecodeExecutionShape,
)


CHECKPOINT_FORMAT = "sit_sparse_multilod_training_v1"
_CURSOR_WORKER_DATA_MODULE = None


def _initialize_cursor_worker(
    model_configuration,
    data_configuration,
    worker_threads: int,
) -> None:
    """Open one persistent CPU coefficient source in an isolated process."""

    global _CURSOR_WORKER_DATA_MODULE
    torch.set_num_threads(worker_threads)
    torch.set_num_interop_threads(1)
    _CURSOR_WORKER_DATA_MODULE = (
        open_sparse_multilod_autoencoding_data_module(
            model_configuration=model_configuration,
            data_configuration=data_configuration,
            device=torch.device("cpu"),
        )
    )


def _prepare_sparse_batch(
    sample_keys,
    maximum_scale_count: int,
):
    """Generate and coalesce sparse trees before process transport."""

    return pack_sparse_multilod_documents(
        _CURSOR_WORKER_DATA_MODULE.documents(
            sample_keys,
            maximum_scale_count=maximum_scale_count,
        )
    )


def _distributed_context(configuration):
    values = configuration["distributed"]
    rank = int(os.environ.get("RANK", values["single_process_rank"]))
    world_size = int(
        os.environ.get("WORLD_SIZE", values["single_process_world_size"])
    )
    local_rank = int(
        os.environ.get("LOCAL_RANK", values["single_process_local_rank"])
    )
    device = torch.device(str(values["device_type"]), local_rank)
    torch.cuda.set_device(device)
    if world_size > 1:
        distributed.init_process_group(
            backend=str(values["backend"]),
            timeout=timedelta(seconds=float(values["timeout_seconds"])),
            rank=rank,
            world_size=world_size,
        )
    return rank, world_size, local_rank, device


def _deployment(path: Path | None, island_name: str | None):
    if path is None:
        return None
    values = json.loads(path.expanduser().resolve().read_text())
    return dict(values["islands"][island_name])


def _sample_keys(
    configuration,
    *,
    images_seen: int,
    rank: int,
    island_id: int,
    island_count: int,
):
    training = configuration["training"]
    physical = int(training["physical_microbatch"])
    first = images_seen + rank * physical
    return tuple(
        int(training["sample_key_start"])
        + (first + lane) * island_count
        + island_id
        for lane in range(physical)
    )


def _sampling_configuration(configuration, active_scale_count: int):
    values = configuration["training"]["frontier_sampling"]
    return SparseFrontierSamplingConfig(
        exact_prefix_scale_count=int(values["exact_prefix_scale_count"]),
        maximum_scale_count=active_scale_count,
        sampling_temperature=float(values["sampling_temperature"]),
        category_count=int(values["category_count"]),
    )


def _mask_counts(traces, device):
    targets = torch.cat(
        tuple(target for trace in traces for target in trace.scale_target_masks)
    ).to(torch.int64)
    return torch.bincount(targets, minlength=16).to(device=device)


def _sparse_tree_telemetry(target, reconstructed, comparison):
    """Serialize one report-only sparse-law comparison after device work."""

    def integer_list(values):
        return values.to(torch.int64).tolist()

    return {
        "sparse_tree_document_log2_row_ratio_absolute_mean": float(
            comparison.document_log2_row_ratio_absolute_mean
        ),
        "sparse_tree_document_log2_row_count_wasserstein": float(
            comparison.document_log2_row_count_wasserstein
        ),
        "sparse_tree_reconstructed_to_target_row_ratio": float(
            comparison.reconstructed_to_target_row_ratio
        ),
        "sparse_tree_scale_row_distribution_js": float(
            comparison.scale_row_distribution_js
        ),
        "sparse_tree_successor_mask_distribution_js": float(
            comparison.successor_mask_distribution_js
        ),
        "sparse_tree_branching_arity_distribution_js": float(
            comparison.branching_arity_distribution_js
        ),
        "sparse_tree_normalized_deepest_scale_absolute_error": float(
            comparison.normalized_deepest_scale_absolute_error
        ),
        "ground_truth_sparse_tree_scale_row_counts": integer_list(
            target.scale_row_counts
        ),
        "reconstructed_sparse_tree_scale_row_counts": integer_list(
            reconstructed.scale_row_counts
        ),
        "ground_truth_sparse_tree_successor_mask_counts": integer_list(
            target.successor_mask_counts
        ),
        "reconstructed_sparse_tree_successor_mask_counts": integer_list(
            reconstructed.successor_mask_counts
        ),
        "ground_truth_sparse_tree_branching_arity_counts": integer_list(
            target.branching_arity_counts
        ),
        "reconstructed_sparse_tree_branching_arity_counts": integer_list(
            reconstructed.branching_arity_counts
        ),
        "ground_truth_sparse_tree_document_row_counts": integer_list(
            target.document_row_counts
        ),
        "reconstructed_sparse_tree_document_row_counts": integer_list(
            reconstructed.document_row_counts
        ),
    }


def _sparse_document_storage_bytes(document) -> int:
    return sum(
        sum(
            tensor.numel() * tensor.element_size()
            for tensor in (
                rows.values,
                rows.ordinals,
                rows.valid_counts,
                rows.significant,
                rows.successor_masks,
            )
        )
        for rows in document.scales
    )


def _source_byte_target_frontier_groups(frontiers, target_source_bytes: int):
    """Soft-pack consecutive documents without changing any document."""

    if target_source_bytes <= 0:
        raise ValueError("target_packed_source_bytes must be positive")
    groups = []
    current = []
    current_bytes = 0
    for frontier in frontiers:
        source_bytes = _sparse_document_storage_bytes(frontier.document)
        if current and current_bytes + source_bytes > target_source_bytes:
            groups.append(tuple(current))
            current = []
            current_bytes = 0
        current.append(frontier)
        current_bytes += source_bytes
    if current:
        groups.append(tuple(current))
    return tuple(groups)


def _save(path, model, optimizer, state, configuration, diloco, rank, world_size):
    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_name(f"{path.name}.pending-{os.getpid()}")
        torch.save(
            {
                "format": CHECKPOINT_FORMAT,
                "configuration": configuration,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "training_state": state,
                "diloco_state": None if diloco is None else diloco.state_dict(),
            },
            pending,
        )
        os.replace(pending, path)
    if world_size > 1:
        distributed.barrier()


def _checkpoint_path(configuration, name: str):
    return ROOT / str(configuration["checkpoint"]["directory"]) / name


def train(
    configuration_path: Path,
    *,
    resume_path: Path | None,
    deployment_path: Path | None,
    island_name: str | None,
) -> Path:
    configuration = load_configuration(configuration_path)
    runtime = configuration["runtime"]
    deployment = _deployment(deployment_path, island_name)
    rank, world_size, local_rank, device = _distributed_context(configuration)
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(
            0,
            tuple(
                int(value)
                for value in runtime["cpu_affinity_by_local_rank"][local_rank]
            ),
        )
    torch.set_num_threads(
        int(runtime["intraop_threads_by_local_rank"][local_rank])
    )
    random.seed(int(runtime["python_seed"]) + rank)
    torch.manual_seed(int(runtime["torch_seed"]))
    torch.cuda.manual_seed(int(runtime["cuda_seed"]))
    torch.backends.cuda.matmul.allow_tf32 = bool(runtime["allow_tf32"])
    torch.set_float32_matmul_precision(str(runtime["float32_matmul_precision"]))

    model_values = configuration["model"]
    dtype = DTYPES[str(model_values["dtype"])]
    model = build_codec(
        model_values,
        (48, 144),
        device=device,
        dtype=dtype,
    ).to(device).train()
    data_module = open_sparse_multilod_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=configuration["data"],
        device=torch.device(
            str(runtime.get("data_preparation_device", device.type))
        ),
    )
    training = configuration["training"]
    curriculum = ScaleSupportCurriculum.from_configuration(
        training["resolution_curriculum"],
    )
    state = {
        "steps": 0,
        "optimizer_updates": 0,
        "images_seen": 0,
        "training_seconds": 0.0,
        "frontier_perplexity_ema_by_scale": [
            float(training["frontier_sampling"]["category_count"])
        ] * curriculum.active_scale_count,
        "resolution_curriculum": curriculum.state_dict(),
    }
    checkpoint = (
        None
        if resume_path is None
        else torch.load(resume_path, map_location="cpu", weights_only=False)
    )
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"], strict=True)
        state = dict(checkpoint["training_state"])
        curriculum = ScaleSupportCurriculum.from_configuration(
            training["resolution_curriculum"],
            state=state["resolution_curriculum"],
        )

    initial_keys = _sample_keys(
        configuration,
        images_seen=int(state["images_seen"]),
        rank=rank,
        # DiLoCo averages parameter coordinates, so learned metadata token IDs
        # must begin with the same meaning on every island.  Training samples
        # remain island-sharded below; this uncounted initialization batch is
        # deliberately corpus-identical across islands and rank-specific only
        # within each local data-parallel group.
        island_id=0,
        island_count=1,
    )
    initial = data_module.prepare_sampled_frontiers(
        initial_keys,
        model.predict_frontier_successors,
        _sampling_configuration(configuration, curriculum.active_scale_count),
        estimator_perplexity=tuple(
            float(value)
            for value in state["frontier_perplexity_ema_by_scale"]
        ),
        device=device,
    )
    if checkpoint is None:
        counts = _mask_counts(initial.frontier_traces, device)
        if world_size > 1:
            distributed.all_reduce(counts)
        model.initialize_frontier_estimator_from_mask_counts_(counts)
        model.initialize_route_codec_from_mask_counts_(counts)
        if model.config.metadata_rvq_data_supported_initialization:
            if rank == 0:
                model.initialize_metadata_rvq_from_rows_(
                    initial.prepared.metadata_rvq_rows.values
                )
            if world_size > 1:
                for codebook in model.encoder.metadata_rvq.codebooks:
                    distributed.broadcast(codebook.data, src=0)

    model.prepare_compiled_execution_(
        maximum_documents=int(training["physical_microbatch"]),
    ).train()
    compile_codec_dnn_scopes(model, configuration)

    optimizer_values = configuration["optimizer"]
    optimizer = FP32MasterAdamW(
        model.parameters(),
        scalar_2of4_parameters=(),
        lr=float(optimizer_values["learning_rate"]),
        betas=(
            float(optimizer_values["beta1"]),
            float(optimizer_values["beta2"]),
        ),
        eps=float(optimizer_values["epsilon"]),
        weight_decay=float(optimizer_values["weight_decay"]),
        fused=bool(optimizer_values["fused"]),
    )
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        model.refresh_low_precision_training_state_()
    diloco_values = configuration["diloco"]
    diloco_enabled = (
        deployment is not None
        and diloco_values is not None
        and bool(diloco_values["enabled"])
    )
    reduction = configuration["distributed"]["gradient_reduction"]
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
    optimizer.prepare_structured_execution_(synchronizer.gradients())

    diloco = (
        DiLoCoIsland(
            nn.ParameterList(optimizer.master_parameters),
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

    telemetry_path = ROOT / str(configuration["telemetry"]["path"])
    telemetry = None
    if rank == 0:
        telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        telemetry = telemetry_path.open(
            "a" if checkpoint is not None else "w",
            encoding="utf-8",
        )

    maximum_seconds = float(training["maximum_training_seconds"])
    checkpoint_interval = float(
        configuration["checkpoint"]["save_every_training_seconds"]
    )
    next_checkpoint = float(state["training_seconds"]) + checkpoint_interval
    run_started = time.perf_counter()
    carried_seconds = float(state["training_seconds"])
    physical = int(training["physical_microbatch"])
    target_packed_source_bytes = int(
        training["target_packed_source_bytes"]
    )
    if physical <= 0 or target_packed_source_bytes <= 0:
        raise ValueError("document batch and source-byte target must be positive")
    control_interval = int(training["control_update_every_steps"])
    telemetry_interval = int(training["telemetry_every_steps"])
    if min(control_interval, telemetry_interval) <= 0:
        raise ValueError("sparse runtime intervals must be positive")
    image_stride = physical * world_size
    island_id = 0 if deployment is None else int(deployment["island_id"])
    island_count = 1 if deployment is None else int(deployment["island_count"])
    prefetch_depth = int(runtime.get("cursor_prefetch_depth", 1))
    if prefetch_depth <= 0:
        raise ValueError("cursor_prefetch_depth must be positive")
    cursor_processes = int(runtime["cursor_preparation_processes_per_rank"])
    cursor_worker_threads = int(runtime["cursor_preparation_worker_threads"])
    if cursor_processes <= 0 or cursor_worker_threads <= 0:
        raise ValueError("cursor process and worker thread counts must be positive")
    prefetched = deque()
    category_count = int(training["frontier_sampling"]["category_count"])
    perplexity_value = float(category_count)
    scale_perplexity_values = tuple(
        float(value) for value in state["frontier_perplexity_ema_by_scale"]
    )
    estimator_probability = estimator_probability_from_perplexity(
        float(
            state["frontier_perplexity_ema_by_scale"][
                curriculum.active_scale_count - 1
            ]
        ),
        category_count=category_count,
    )
    report_started = run_started
    report_images_seen = int(state["images_seen"])
    report_preparation_seconds = 0.0
    profiled_device_events = None

    def submit_cursor(executor, images_seen, scale_count):
        keys = _sample_keys(
            configuration,
            images_seen=images_seen,
            rank=rank,
            island_id=island_id,
            island_count=island_count,
        )
        return (
            images_seen,
            scale_count,
            executor.submit(
                _prepare_sparse_batch,
                keys,
                scale_count,
            ),
        )

    cursor_executor = ProcessPoolExecutor(
        max_workers=cursor_processes,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_cursor_worker,
        initargs=(
            model_values,
            configuration["data"],
            cursor_worker_threads,
        ),
    )
    outer_interval = (
        0
        if not diloco_enabled
        else int(diloco_values["outer_interval_optimizer_steps"])
    )
    finite_since_check = torch.ones(
        (), dtype=torch.int32, device=device
    )
    while diloco_enabled or float(state["training_seconds"]) < maximum_seconds:
        step_started = time.perf_counter()
        next_step = int(state["steps"]) + 1
        control_step = next_step % control_interval == 0
        report_step = next_step % telemetry_interval == 0
        profile_step = next_step % telemetry_interval == telemetry_interval - 1
        device_events = [] if profile_step else None
        current_images_seen = int(state["images_seen"])
        current_scale_count = curriculum.active_scale_count
        if (
            not prefetched
            or prefetched[0][0] != current_images_seen
            or prefetched[0][1] != current_scale_count
        ):
            for _images, _scales, future in prefetched:
                future.cancel()
            prefetched.clear()
            for ahead in range(prefetch_depth):
                prefetched.append(
                    submit_cursor(
                        cursor_executor,
                        current_images_seen + ahead * image_stride,
                        current_scale_count,
                    )
                )
        _images, _scales, cursor_future = (
            prefetched.popleft()
        )
        preparation_started = time.perf_counter()
        source_batch = cursor_future.result()
        cursors = tuple(
            cursor.to(device, non_blocking=True)
            for cursor in packed_sparse_document_cursors(source_batch)
        )
        tail_images_seen = current_images_seen + prefetch_depth * image_stride
        prefetched.append(
            submit_cursor(
                cursor_executor,
                tail_images_seen,
                current_scale_count,
            )
        )
        sampled_frontiers = data_module.sample_frontiers_from_cursors(
            cursors,
            model.predict_frontier_successors,
            _sampling_configuration(configuration, current_scale_count),
            estimator_perplexity=tuple(
                float(value)
                for value in state["frontier_perplexity_ema_by_scale"]
            ),
            device=device,
        )
        ground_truth_tree_law = (
            sparse_tree_law_to(
                sparse_tree_law_from_batch(source_batch),
                device,
                non_blocking=True,
            )
            if report_step
            else None
        )
        frontier_groups = _source_byte_target_frontier_groups(
            sampled_frontiers,
            target_packed_source_bytes,
        )
        packed_source_bytes = max(
            sum(
                _sparse_document_storage_bytes(frontier.document)
                for frontier in group
            )
            for group in frontier_groups
        )
        sampled_groups = tuple(
            PreparedSampledSparseMultiLOD(
                prepared=data_module.prepare_documents(tuple(
                    frontier.document for frontier in group
                )),
                frontier_traces=tuple(
                    frontier.trace for frontier in group
                ),
            )
            for group in frontier_groups
        )
        preparation_seconds = time.perf_counter() - preparation_started
        report_preparation_seconds += preparation_seconds
        all_frontier_traces = tuple(
            frontier.trace for frontier in sampled_frontiers
        )
        frontier = sparse_frontier_losses(all_frontier_traces)
        synchronizer.zero()
        reconstruction_coefficient = frontier.nll.detach().new_zeros(())
        reconstruction_route_nll = reconstruction_coefficient.clone()
        reconstruction_route_perplexity = reconstruction_coefficient.clone()
        reconstruction_route_exception_fraction = (
            reconstruction_coefficient.clone()
        )
        metadata_token_total = 0
        route_token_total = 0
        route_exception_token_total = torch.zeros(
            (), dtype=torch.int64, device=device
        )
        content_row_total = 0
        metadata_document_counts = []
        public_route_document_counts = []
        reconstruction_tree_parts = []
        for group_index, sampled in enumerate(sampled_groups):
            final_group = group_index == len(sampled_groups) - 1
            document_weight = (
                sampled.prepared.coefficients.document_count / physical
            )
            synchronizer.begin_microbatch(final=final_group)
            encoder_started = (
                torch.cuda.Event(enable_timing=True)
                if device_events is not None
                else None
            )
            encoder_finished = (
                torch.cuda.Event(enable_timing=True)
                if device_events is not None
                else None
            )
            if encoder_started is not None:
                encoder_started.record()
            encoded = model.encode_with_auxiliary(sampled.prepared)
            if encoder_finished is not None:
                encoder_finished.record()
                device_events.append(
                    ("encoder", encoder_started, encoder_finished)
                )
            decoder_started = (
                torch.cuda.Event(enable_timing=True)
                if device_events is not None
                else None
            )
            decoder_finished = (
                torch.cuda.Event(enable_timing=True)
                if device_events is not None
                else None
            )
            if decoder_started is not None:
                decoder_started.record()
            decoded = model.decode(
                encoded.encoding,
                execution_shape=SparseMultiLODDecodeExecutionShape(
                    scale_count=len(
                        sampled.prepared.coefficients.scales
                    ),
                    root_row_count=(
                        sampled.prepared.coefficients.scales[0].row_count
                    ),
                ),
            )
            if decoder_finished is not None:
                decoder_finished.record()
                device_events.append(
                    ("decoder", decoder_started, decoder_finished)
                )
            losses_started = (
                torch.cuda.Event(enable_timing=True)
                if device_events is not None
                else None
            )
            losses_finished = (
                torch.cuda.Event(enable_timing=True)
                if device_events is not None
                else None
            )
            if losses_started is not None:
                losses_started.record()
            reconstruction = sparse_multilod_losses(
                encoded,
                decoded,
                sampled.prepared,
                route_weight=float(training["route_loss_weight"]),
                metadata_rvq_weight=model.config.metadata_rvq_fit_loss_weight,
            )
            if report_step:
                with torch.no_grad():
                    reconstruction_tree_parts.append(
                        sparse_reconstruction_tree_statistics(
                            decoded,
                            sampled.prepared,
                            sampled.frontier_traces,
                        )
                    )
            total = reconstruction.total * document_weight
            if final_group:
                total = total + float(
                    training["frontier_loss_weight"]
                ) * frontier.nll
            if losses_finished is not None:
                losses_finished.record()
                device_events.append(
                    ("losses", losses_started, losses_finished)
                )
            backward_started = (
                torch.cuda.Event(enable_timing=True)
                if device_events is not None
                else None
            )
            backward_finished = (
                torch.cuda.Event(enable_timing=True)
                if device_events is not None
                else None
            )
            if backward_started is not None:
                backward_started.record()
            total.backward()
            if backward_finished is not None:
                backward_finished.record()
                device_events.append(
                    ("backward", backward_started, backward_finished)
                )
            synchronizer.accumulate()
            reconstruction_coefficient.add_(
                reconstruction.coefficient.detach(), alpha=document_weight
            )
            reconstruction_route_nll.add_(
                reconstruction.route_nll.detach(), alpha=document_weight
            )
            reconstruction_route_perplexity.add_(
                reconstruction.route_perplexity.detach(), alpha=document_weight
            )
            reconstruction_route_exception_fraction.add_(
                reconstruction.route_exception_fraction.detach(),
                alpha=document_weight,
            )
            metadata_token_total += encoded.encoding.metadata_token_ids.numel()
            route_token_total += encoded.encoding.tree_route_code.token_ids.numel()
            route_exception_token_total.add_(
                encoded.encoding.route_exception_count.detach()
            )
            content_row_total += sampled.prepared.coefficients.row_count
            if control_step:
                metadata_document_counts.append(
                    encoded.encoding.metadata_document_offsets.diff()
                )
                route_code = encoded.encoding.tree_route_code
                exception_counts = torch.bincount(
                    route_code.exception_operands[:, 0],
                    minlength=sampled.prepared.coefficients.document_count,
                )
                public_route_document_counts.append(
                    route_code.token_document_offsets.diff()
                    + exception_counts
                )
        optimizer_started = (
            torch.cuda.Event(enable_timing=True)
            if device_events is not None
            else None
        )
        optimizer_finished = (
            torch.cuda.Event(enable_timing=True)
            if device_events is not None
            else None
        )
        if optimizer_started is not None:
            optimizer_started.record()
        synchronizer.finish()
        gradient_norm, finite = synchronizer.norm_and_finiteness()
        finite_value = finite.to(torch.int32)
        if world_size > 1 and not diloco_enabled:
            distributed.all_reduce(finite_value, op=distributed.ReduceOp.MIN)
        finite_since_check.mul_(finite_value)
        next_optimizer_update = int(state["optimizer_updates"]) + 1
        outer_boundary = (
            diloco_enabled
            and next_optimizer_update % outer_interval == 0
        )
        check_finiteness = control_step or outer_boundary
        if check_finiteness:
            if world_size > 1 and diloco_enabled:
                distributed.all_reduce(
                    finite_since_check,
                    op=distributed.ReduceOp.MIN,
                )
            if not bool(finite_since_check.item()):
                raise FloatingPointError(
                    "an optimizer window produced nonfinite gradients; all "
                    "affected fused AdamW attempts were skipped on device"
                )
            finite_since_check.fill_(1)
        optimizer.step(
            synchronizer.gradients(),
            found_inf=1 - finite_value,
        )
        model.refresh_low_precision_training_state_()
        model.update_sparse_router_bias_()
        state["optimizer_updates"] = next_optimizer_update
        outer = (
            None
            if diloco is None
            else diloco.maybe_exchange(
                step_end=next_optimizer_update,
                example_end=int(state["images_seen"]) + physical * world_size,
            )
        )
        if outer is not None:
            optimizer.refresh_model_parameters_()
            model.refresh_low_precision_training_state_()
        synchronizer.zero()
        if optimizer_finished is not None:
            optimizer_finished.record()
            device_events.append(
                ("gradient_and_optimizer", optimizer_started, optimizer_finished)
            )
            profiled_device_events = device_events

        reconstruction_tree = (
            combine_sparse_reconstruction_tree_statistics(
                tuple(reconstruction_tree_parts)
            )
            if report_step
            else None
        )
        reconstruction_tree_law = (
            compare_sparse_tree_laws(
                ground_truth_tree_law,
                reconstruction_tree.reconstructed_law,
            )
            if report_step
            else None
        )

        scale_ema = list(state["frontier_perplexity_ema_by_scale"])
        curriculum_observation = None
        if control_step:
            observed_perplexity = frontier.perplexity.detach()
            perplexity_by_scale = frontier.perplexity_by_scale.detach()
            if world_size > 1 and not diloco_enabled:
                distributed.all_reduce(observed_perplexity)
                observed_perplexity.div_(world_size)
                distributed.all_reduce(perplexity_by_scale)
                perplexity_by_scale.div_(world_size)
            perplexity_value = float(observed_perplexity)
            scale_perplexity_values = tuple(
                perplexity_by_scale.tolist()
            )
            ema_weight = float(training["perplexity_ema_new_weight"])
            for scale, value in enumerate(scale_perplexity_values):
                scale_ema[scale] = (
                    (1.0 - ema_weight) * float(scale_ema[scale])
                    + ema_weight * value
                )
            admission_scale = curriculum.active_scale_count - 1
            estimator_probability = estimator_probability_from_perplexity(
                float(scale_ema[admission_scale]),
                category_count=category_count,
            )
            if estimator_probability >= float(
                training["minimum_estimator_probability_for_scale_admission"]
            ):
                metadata_counts = tuple(
                    torch.cat(tuple(metadata_document_counts)).tolist()
                )
                public_route_counts = tuple(
                    torch.cat(tuple(public_route_document_counts)).tolist()
                )
                curriculum_observation = curriculum.observe_sparse_multilod(
                    document_scale_ground_truth_rows=tuple(
                        trace.scale_ground_truth_row_counts
                        for trace in all_frontier_traces
                    ),
                    document_scale_executed_rows=tuple(
                        tuple(scale.row_count for scale in frontier.document.scales)
                        for frontier in sampled_frontiers
                    ),
                    public_route_tokens_per_document=public_route_counts,
                    semantic_metadata_tokens_per_document=metadata_counts,
                )
                if curriculum_observation["admitted_next_scale"]:
                    scale_ema.append(float(category_count))
            state["frontier_perplexity_ema_by_scale"] = scale_ema
        state["resolution_curriculum"] = curriculum.state_dict()
        state["steps"] = int(state["steps"]) + 1
        state["images_seen"] = int(state["images_seen"]) + physical * world_size
        state["training_seconds"] = (
            carried_seconds + time.perf_counter() - run_started
        )
        step_seconds = time.perf_counter() - step_started
        if telemetry is not None and report_step:
            torch.cuda.synchronize(device)
            report_finished = time.perf_counter()
            report_seconds = report_finished - report_started
            report_images = int(state["images_seen"]) - report_images_seen
            if reconstruction_tree is None:
                raise RuntimeError("report step omitted sparse tree statistics")
            if reconstruction_tree_law is None:
                raise RuntimeError("report step omitted sparse tree law")
            device_stage_milliseconds = None
            if profiled_device_events is not None:
                device_stage_milliseconds = {}
                for name, started, finished in profiled_device_events:
                    device_stage_milliseconds[name] = (
                        device_stage_milliseconds.get(name, 0.0)
                        + started.elapsed_time(finished)
                    )
            telemetry.write(json.dumps({
                "phase": "training",
                "step": state["steps"],
                "optimizer_updates": state["optimizer_updates"],
                "images_seen": state["images_seen"],
                "training_seconds": state["training_seconds"],
                "step_seconds": report_seconds / telemetry_interval,
                "preparation_seconds": (
                    report_preparation_seconds / telemetry_interval
                ),
                "images_per_second": report_images / report_seconds,
                "device_stage_milliseconds": device_stage_milliseconds,
                "inner_gradient_world_size": (
                    1 if diloco_enabled else world_size
                ),
                "active_scale_count": curriculum.active_scale_count,
                "content_rows": content_row_total,
                "model_microbatches": len(sampled_groups),
                "packed_source_bytes": packed_source_bytes,
                "target_packed_source_bytes": target_packed_source_bytes,
                "frontier_row_count": frontier.row_count,
                "frontier_nll": float(frontier.nll.detach()),
                "frontier_perplexity": perplexity_value,
                "frontier_perplexity_by_scale": scale_perplexity_values,
                "frontier_perplexity_ema_by_scale": scale_ema,
                "frontier_accuracy": float(frontier.accuracy.detach()),
                "frontier_target_live_fraction": float(frontier.target_live_fraction.detach()),
                "frontier_predicted_live_fraction": float(frontier.predicted_live_fraction.detach()),
                "frontier_mask_distribution_js": float(frontier.mask_distribution_js.detach()),
                "estimator_probability": estimator_probability,
                "scale_estimator_probabilities": all_frontier_traces[0].scale_estimator_probabilities,
                "estimator_selection_fraction": float(frontier.estimator_selection_fraction.detach()),
                "coefficient_loss": float(reconstruction_coefficient),
                "route_nll": float(reconstruction_route_nll),
                "route_perplexity": float(reconstruction_route_perplexity),
                "route_exception_fraction": float(reconstruction_route_exception_fraction),
                "metadata_tokens": metadata_token_total,
                "route_tokens": route_token_total,
                "route_exception_tokens": int(route_exception_token_total),
                "public_route_tokens": int(route_token_total + route_exception_token_total),
                "ground_truth_scale_row_counts": reconstruction_tree.target_scale_row_counts.to(torch.int64).tolist(),
                "reconstructed_scale_row_counts": reconstruction_tree.reconstructed_scale_row_counts.to(torch.int64).tolist(),
                "reconstruction_scale_row_distribution_js": float(reconstruction_tree.scale_row_distribution_js.detach()),
                "reconstructed_to_target_row_ratio": float(reconstruction_tree.reconstructed_to_target_row_ratio.detach()),
                "reconstruction_successor_mask_distribution_js": float(reconstruction_tree.successor_mask_distribution_js.detach()),
                "reconstruction_successor_mask_accuracy": float(reconstruction_tree.successor_mask_accuracy.detach()),
                **_sparse_tree_telemetry(
                    ground_truth_tree_law,
                    reconstruction_tree.reconstructed_law,
                    reconstruction_tree_law,
                ),
                "gradient_norm": float(gradient_norm.detach()),
                "finite_update": bool(finite_value.item()),
                "curriculum": curriculum_observation,
                "diloco": None if diloco is None else diloco.telemetry(),
                "outer_update": outer,
            }, sort_keys=True) + "\n")
            telemetry.flush()
            report_started = report_finished
            report_images_seen = int(state["images_seen"])
            report_preparation_seconds = 0.0
            profiled_device_events = None
        if (
            diloco_enabled
            and int(state["steps"]) % outer_interval == 0
        ):
            expired = torch.tensor(
                float(state["training_seconds"]) >= maximum_seconds,
                dtype=torch.int32,
                device=device,
            )
            distributed.all_reduce(expired, op=distributed.ReduceOp.MAX)
            if bool(expired.item()):
                break
        if float(state["training_seconds"]) >= next_checkpoint:
            _save(
                _checkpoint_path(configuration, f"step_{state['steps']:06d}.pt"),
                model,
                optimizer,
                state,
                configuration,
                diloco,
                rank,
                world_size,
            )
            next_checkpoint += checkpoint_interval

    cursor_executor.shutdown(wait=True, cancel_futures=True)
    if diloco is not None:
        diloco.finish(
            step_end=int(state["optimizer_updates"]),
            example_end=int(state["images_seen"]),
        )
    final_path = _checkpoint_path(configuration, "final.pt")
    _save(
        final_path,
        model,
        optimizer,
        state,
        configuration,
        diloco,
        rank,
        world_size,
    )
    if telemetry is not None:
        telemetry.close()
    if world_size > 1:
        distributed.destroy_process_group()
    return final_path


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--diloco-deployment", type=Path)
    parser.add_argument("--island-name")
    arguments = parser.parse_args()
    path = train(
        arguments.configuration,
        resume_path=arguments.resume,
        deployment_path=arguments.diloco_deployment,
        island_name=arguments.island_name,
    )
    print(path)


if __name__ == "__main__":
    main()
