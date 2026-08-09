"""Distributed training over causally sampled sparse multi-LOD frontiers."""

from argparse import ArgumentParser
from collections.abc import Mapping
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import timedelta
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import sys
import time

# Sparse row counts deliberately change between calls.  Expandable allocator
# segments keep those legitimate O(K) shape changes from stranding large free
# blocks in incompatible fixed-size segments.
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True",
)

import torch
import torch.distributed as distributed
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.diloco import DiLoCoIsland  # noqa: E402
from codec.compiled_execution import (  # noqa: E402
    compile_codec_dnn_scopes,
    configure_codec_symbolic_shapes,
)
from codec.device_metrics import transfer_tensors  # noqa: E402
from codec.master_adamw import FP32MasterAdamW  # noqa: E402
from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    build_codec,
    load_configuration,
)
from de_fault_transformer.train import OverlappedGradientAccumulator  # noqa: E402
from src.data import (  # noqa: E402
    ScaleSupportCurriculum,
    SparseFrontierSamplingConfig,
    compare_sparse_tree_laws,
    estimator_probability_from_perplexity,
    open_sparse_multilod_autoencoding_data_module,
    pack_sparse_coefficient_cursors,
    sparse_tree_law_from_cursors,
    sparse_tree_law_to,
)
from src.losses import (  # noqa: E402
    combine_sparse_reconstruction_tree_statistics,
    sparse_frontier_losses,
    sparse_multilod_losses,
    sparse_reconstruction_tree_statistics,
)
CHECKPOINT_FORMAT = "sit_sparse_multilod_training_v5_sequence_ztc"
_CURSOR_WORKER_DATA_MODULE = None


class _AsynchronousTensorObservation:
    """One nonblocking device-to-host metric snapshot.

    The host list conversion is legal only after ``ready`` reports completion
    or an explicit outer/final boundary waits for it.  Ordinary optimizer
    updates therefore never observe a CUDA scalar or synchronize for control
    telemetry.
    """

    def __init__(self, values: Mapping[str, torch.Tensor]) -> None:
        if not values:
            raise ValueError("an asynchronous observation cannot be empty")
        self.names = tuple(values)
        self.host = {}
        device = None
        for name in self.names:
            value = values[name]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"asynchronous observation {name} is not a tensor")
            if device is None:
                device = value.device
            elif value.device != device:
                raise ValueError("asynchronous observation devices must match")
            tensor = value.detach().reshape(-1)
            host = torch.empty(
                tensor.shape,
                dtype=tensor.dtype,
                device="cpu",
                pin_memory=True,
            )
            host.copy_(tensor, non_blocking=True)
            self.host[name] = host
        self.finished = torch.cuda.Event()
        self.finished.record()

    def ready(self) -> bool:
        return self.finished.query()

    def collect(self, *, wait: bool) -> dict[str, tuple[float, ...]] | None:
        if wait:
            self.finished.synchronize()
        elif not self.ready():
            return None
        return {
            name: tuple(self.host[name].tolist())
            for name in self.names
        }


def _learning_rate(
    optimizer: FP32MasterAdamW,
    configuration: dict[str, object],
    update: int,
) -> float:
    """Use the same source one-cycle law as the endorsed dense trainer."""

    values = configuration["optimizer"]
    maximum = float(values["learning_rate"])
    total = int(values["onecycle_total_updates"])
    warmup = max(1, round(total * float(values["onecycle_pct_start"])))
    initial = maximum / float(values["onecycle_div_factor"])
    final = initial / float(values["onecycle_final_div_factor"])
    if update < warmup:
        progress = update / warmup
        result = initial + 0.5 * (maximum - initial) * (
            1.0 - math.cos(math.pi * progress)
        )
    else:
        progress = min((update - warmup) / max(1, total - warmup), 1.0)
        result = final + 0.5 * (maximum - final) * (
            1.0 + math.cos(math.pi * progress)
        )
    for group in optimizer.param_groups:
        group["lr"] = result
    return result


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


def _prepare_sparse_cursors(
    sample_keys,
    maximum_scale_count: int,
):
    """Return indexed sparse cursors and an O(K) route-only source law."""

    cursors = _CURSOR_WORKER_DATA_MODULE.cursors(
        sample_keys,
        maximum_scale_count=maximum_scale_count,
    )
    try:
        law = sparse_tree_law_from_cursors(cursors)
    except BaseException:
        for cursor in cursors:
            cursor.close()
        raise
    return pack_sparse_coefficient_cursors(cursors), law


def _close_cursor_future(future) -> None:
    """Clean exact temporary stores even when a prefetch is invalidated."""

    if future.cancel():
        return
    future.result()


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
        maximum_scale_count=active_scale_count,
        sampling_temperature=float(values["sampling_temperature"]),
        category_count=int(values["category_count"]),
    )


def _mask_counts(traces, device):
    targets = torch.cat(traces.scale_target_masks).to(torch.int64)
    return torch.bincount(targets, minlength=16).to(device=device)


def _sparse_tree_device_metrics(target, reconstructed, comparison, *, prefix):
    """Collect one sparse-law comparison without observing its device values."""

    return {
        f"{prefix}_document_log2_row_ratio_absolute_mean": comparison.document_log2_row_ratio_absolute_mean,
        f"{prefix}_document_log2_row_count_wasserstein": comparison.document_log2_row_count_wasserstein,
        f"{prefix}_to_ground_truth_row_ratio": comparison.reconstructed_to_target_row_ratio,
        f"{prefix}_scale_row_distribution_js": comparison.scale_row_distribution_js,
        f"{prefix}_successor_mask_distribution_js": comparison.successor_mask_distribution_js,
        f"{prefix}_branching_arity_distribution_js": comparison.branching_arity_distribution_js,
        f"{prefix}_normalized_deepest_scale_absolute_error": comparison.normalized_deepest_scale_absolute_error,
        f"{prefix}_ground_truth_scale_row_counts": target.scale_row_counts,
        f"{prefix}_scale_row_counts": reconstructed.scale_row_counts,
        f"{prefix}_ground_truth_successor_mask_counts": target.successor_mask_counts,
        f"{prefix}_successor_mask_counts": reconstructed.successor_mask_counts,
        f"{prefix}_ground_truth_branching_arity_counts": target.branching_arity_counts,
        f"{prefix}_branching_arity_counts": reconstructed.branching_arity_counts,
        f"{prefix}_ground_truth_document_row_counts": target.document_row_counts,
        f"{prefix}_document_row_counts": reconstructed.document_row_counts,
    }


def _rank_path(path: Path, rank: int) -> Path:
    if rank == 0:
        return path
    return path.with_name(f"{path.stem}.rank{rank}{path.suffix}")


def _save(path, model, optimizer, state, configuration, diloco, rank):
    rank_path = _rank_path(path, rank)
    rank_path.parent.mkdir(parents=True, exist_ok=True)
    pending = rank_path.with_name(
        f"{rank_path.name}.pending-{os.getpid()}"
    )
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
    os.replace(pending, rank_path)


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
    configure_codec_symbolic_shapes(configuration)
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
    physical = int(training["physical_microbatch"])
    curriculum = ScaleSupportCurriculum.from_configuration(
        training["resolution_curriculum"],
    )
    state = {
        "steps": 0,
        "optimizer_updates": 0,
        "images_seen": 0,
        "local_images_seen": 0,
        "training_seconds": 0.0,
        "frontier_perplexity_ema_by_scale": [
            float(training["frontier_sampling"]["category_count"])
        ] * curriculum.active_scale_count,
        "visited_public_policy_route_perplexity_ema": float(
            training["route_sampling"]["category_count"]
        ),
        "resolution_curriculum": curriculum.state_dict(),
    }
    checkpoint = (
        None
        if resume_path is None
        else torch.load(
            _rank_path(resume_path, rank),
            map_location="cpu",
            weights_only=False,
        )
    )
    if checkpoint is not None:
        if checkpoint.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(
                "checkpoint is not an on-policy sparse multi-LOD training "
                "state"
            )
        model.load_state_dict(checkpoint["model_state"], strict=True)
        state = dict(checkpoint["training_state"])
        curriculum = ScaleSupportCurriculum.from_configuration(
            training["resolution_curriculum"],
            state=state["resolution_curriculum"],
        )

    # The initialization draw is a real estimator forward.  Prepare every
    # configured projection/attention/expert operation before that first use;
    # data-supported parameter initialization below still precedes graph
    # compilation, so compiled graphs observe the initialized coordinates.
    preflight_rows_per_document = int(
        training["projection_preflight_content_rows_per_document"]
    )
    if preflight_rows_per_document <= 0:
        raise ValueError(
            "projection_preflight_content_rows_per_document must be positive"
        )
    projection_preflight_content_rows = physical * preflight_rows_per_document
    model.prepare_compiled_execution_(
        maximum_documents=physical,
        maximum_content_rows=projection_preflight_content_rows,
    ).train()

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
        model.frontier_estimator(),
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
        model.initialize_frontier_estimator_from_mask_counts_(
            counts,
            initial.prepared.log_relative_epsilon,
        )
        if model.config.metadata_rvq_data_supported_initialization:
            if rank == 0:
                model.initialize_metadata_rvq_from_rows_(
                    initial.prepared.metadata_rvq_rows.values
                )
            if world_size > 1:
                for codebook in model.encoder.metadata_rvq.codebooks:
                    distributed.broadcast(codebook.data, src=0)

    compile_codec_dnn_scopes(model, configuration)
    preflight_sampling = _sampling_configuration(
        configuration,
        curriculum.active_scale_count,
    )
    preflight_perplexity = (
        float(preflight_sampling.category_count) - 1.0e-3
    )
    with torch.random.fork_rng(devices=(device.index or 0,)):
        preflight = data_module.prepare_sampled_frontiers(
            initial_keys,
            model.frontier_estimator(),
            preflight_sampling,
            estimator_perplexity=(preflight_perplexity,) * (
                curriculum.active_scale_count
            ),
            device=device,
        )
        sparse_frontier_losses(preflight.frontier_traces).nll.backward()
    model.zero_grad(set_to_none=True)
    del preflight, initial
    backbone_graph_repeats = int(
        os.environ.get("SIT_CUDAGRAPH_BACKBONE_PROFILE", "0")
    )
    if backbone_graph_repeats > 0:
        backbone = model.encoder.backbone
        eager_backbone_forward = backbone.forward_prepared
        backbone_graph_profiled = False

        def profile_backbone_graph(states, positions, execution_layout):
            nonlocal backbone_graph_profiled
            result = eager_backbone_forward(
                states,
                positions,
                execution_layout,
            )
            if backbone_graph_profiled:
                return result
            backbone_graph_profiled = True
            capture_stream = torch.cuda.Stream(device=device)
            capture_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.no_grad(), torch.cuda.stream(capture_stream):
                for _ in range(3):
                    graph_result = eager_backbone_forward(
                        states,
                        positions,
                        execution_layout,
                    )
            capture_stream.synchronize()
            if int(os.environ.get("SIT_TORCH_PROFILE_BACKBONE", "0")) > 0:
                with torch.profiler.profile(
                    activities=(
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ),
                    record_shapes=True,
                ) as backbone_profile:
                    with torch.no_grad():
                        eager_backbone_forward(
                            states,
                            positions,
                            execution_layout,
                        )
                torch.cuda.synchronize(device)
                print(
                    backbone_profile.key_averages(
                        group_by_input_shape=True,
                    ).table(
                        sort_by="self_cuda_time_total",
                        row_limit=40,
                    )
                )
            eager_started = torch.cuda.Event(enable_timing=True)
            eager_finished = torch.cuda.Event(enable_timing=True)
            eager_started.record()
            with torch.no_grad():
                for _ in range(backbone_graph_repeats):
                    graph_result = eager_backbone_forward(
                        states,
                        positions,
                        execution_layout,
                    )
            eager_finished.record()
            eager_finished.synchronize()
            print(
                "SIT eager whole-backbone profile: "
                f"{eager_started.elapsed_time(eager_finished) / backbone_graph_repeats:.3f} "
                "ms/call"
            )
            backbone_graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(
                backbone_graph,
                stream=capture_stream,
            ):
                graph_result = eager_backbone_forward(
                    states,
                    positions,
                    execution_layout,
                )
            graph_started = torch.cuda.Event(enable_timing=True)
            graph_finished = torch.cuda.Event(enable_timing=True)
            graph_started.record()
            for _ in range(backbone_graph_repeats):
                backbone_graph.replay()
            graph_finished.record()
            graph_finished.synchronize()
            print(
                "SIT whole-backbone CUDA graph replay: "
                f"{graph_started.elapsed_time(graph_finished) / backbone_graph_repeats:.3f} "
                "ms/call"
            )
            del graph_result, backbone_graph
            return result

        backbone.forward_prepared = profile_backbone_graph

    optimizer_values = configuration["optimizer"]
    optimizer = FP32MasterAdamW(
        model.parameters(),
        scalar_2of4_parameters=(
            model.scalar_2of4_optimizer_parameters()
        ),
        fused_epilogues=model.fused_optimizer_epilogues(),
        lr=float(optimizer_values["learning_rate"]),
        betas=(
            float(optimizer_values["beta1"]),
            float(optimizer_values["beta2"]),
        ),
        eps=float(optimizer_values["epsilon"]),
        weight_decay=float(optimizer_values["weight_decay"]),
    )
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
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
    optimizer.prepare_fused_execution_(synchronizer.gradients())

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

    telemetry_path = _rank_path(
        ROOT / str(configuration["telemetry"]["path"]),
        rank,
    )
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
    resident_prefetched = deque()
    resident_copy_stream = torch.cuda.Stream(device=device)
    document_packing_stream = torch.cuda.Stream(device=device)

    def stage_resident(images_seen, scale_count, cursor_future):
        torch.cuda.set_device(device)
        host_batch, source_tree_law = cursor_future.result()
        host_batch = host_batch.pin_memory()
        with torch.cuda.device(device), torch.cuda.stream(resident_copy_stream):
            copy_started = torch.cuda.Event(enable_timing=True)
            copy_started.record(resident_copy_stream)
            resident_batch = host_batch.resident_batch(
                device,
                non_blocking=True,
            )
            ready = torch.cuda.Event(enable_timing=True)
            ready.record(resident_copy_stream)
        return (
            images_seen,
            scale_count,
            host_batch,
            resident_batch,
            source_tree_law,
            copy_started,
            ready,
        )

    def submit_resident(copy_executor, cursor_slot):
        images_seen, scale_count, cursor_future = cursor_slot
        return (
            images_seen,
            scale_count,
            cursor_future,
            copy_executor.submit(
                stage_resident,
                images_seen,
                scale_count,
                cursor_future,
            ),
        )

    def stage_document_batch(
        sampled_frontiers,
        dependency,
        profile_device,
    ):
        torch.cuda.set_device(device)
        started = time.perf_counter()
        with torch.cuda.device(device), torch.cuda.stream(
            document_packing_stream
        ):
            document_packing_stream.wait_event(dependency)
            device_started = (
                torch.cuda.Event(enable_timing=True)
                if profile_device
                else None
            )
            if device_started is not None:
                device_started.record(document_packing_stream)
            prepared = data_module.prepare_sampled_batch(sampled_frontiers)
            framing_finished = (
                torch.cuda.Event(enable_timing=True)
                if profile_device
                else None
            )
            if framing_finished is not None:
                framing_finished.record(document_packing_stream)
            encoder_execution_layout = (
                model.prepare_encoder_execution_layout(prepared)
            )
            finished = torch.cuda.Event(enable_timing=profile_device)
            finished.record(document_packing_stream)
        return (
            prepared,
            encoder_execution_layout,
            time.perf_counter() - started,
            device_started,
            framing_finished,
            finished,
        )

    def close_resident(resident_slot):
        _, _, cursor_future, resident_future = resident_slot
        if resident_future.cancel():
            _close_cursor_future(cursor_future)
            return
        _, _, _, _resident_batch, _, _, ready = resident_future.result()
        ready.synchronize()
    category_count = int(training["frontier_sampling"]["category_count"])
    route_sampling = training["route_sampling"]
    route_category_count = int(route_sampling["category_count"])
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
    latest_curriculum_observation = None
    pending_control_observations = deque()

    def apply_control_observation(payload, values) -> None:
        nonlocal estimator_probability
        nonlocal latest_curriculum_observation
        nonlocal perplexity_value
        nonlocal scale_perplexity_values

        if not bool(values["finite_since_check"][0]):
            raise FloatingPointError(
                "sparse multi-LOD training produced a nonfinite gradient "
                f"at or before optimizer update {payload['optimizer_update']}"
            )
        if not payload["apply_curriculum"]:
            return
        perplexity_value = values["perplexity"][0]
        scale_perplexity_values = values["scale_perplexity"]
        scale_ema = list(state["frontier_perplexity_ema_by_scale"])
        visited_route_ema = float(
            state["visited_public_policy_route_perplexity_ema"]
        )
        ema_weight = float(training["perplexity_ema_new_weight"])
        visited_route_ema = (
            (1.0 - ema_weight) * visited_route_ema
            + ema_weight * values["public_route_perplexity"][0]
        )
        for scale, value in enumerate(scale_perplexity_values):
            scale_ema[scale] = (
                (1.0 - ema_weight) * float(scale_ema[scale])
                + ema_weight * value
            )
        metadata_counts = tuple(
            int(value) for value in values["metadata_counts"]
        )
        public_route_counts = tuple(
            int(value) for value in values["public_route_counts"]
        )
        geometry_counts = tuple(
            int(value) for value in values["geometry_counts"]
        )
        a_rows = values["a_executed_counts"]
        a_scale_count = payload["a_scale_count"]
        document_count = payload["document_count"]
        a_document_rows = tuple(
            tuple(
                int(a_rows[document * a_scale_count + scale])
                for scale in range(a_scale_count)
            )
            for document in range(document_count)
        )
        ground_truth_rows = values["a_ground_truth_rows"]
        ground_truth_document_rows = tuple(
            tuple(
                int(ground_truth_rows[
                    document * a_scale_count + scale
                ])
                for scale in range(a_scale_count)
            )
            for document in range(document_count)
        )
        ground_truth_capacities = values["a_ground_truth_capacities"]
        ground_truth_document_capacities = tuple(
            tuple(
                int(ground_truth_capacities[
                    document * a_scale_count + scale
                ])
                for scale in range(a_scale_count)
            )
            for document in range(document_count)
        )
        b_rows = values["b_executed_counts"]
        b_document_rows = []
        start = 0
        for scale_count, batch_documents in payload["b_shapes"]:
            width = scale_count * batch_documents
            batch = b_rows[start:start + width]
            b_document_rows.extend(tuple(
                int(batch[scale * batch_documents + document])
                for scale in range(scale_count)
            ) for document in range(batch_documents))
            start += width
        latest_curriculum_observation = curriculum.observe_sparse_multilod(
            document_scale_ground_truth_rows=ground_truth_document_rows,
            document_scale_capacities=(
                ground_truth_document_capacities
            ),
            document_scale_a_sampled_rows=a_document_rows,
            document_scale_b_sampled_rows=tuple(b_document_rows),
            public_route_tokens_per_document=public_route_counts,
            geometry_words_per_document=geometry_counts,
            semantic_metadata_tokens_per_document=metadata_counts,
        )
        if latest_curriculum_observation["admitted_next_scale"]:
            scale_ema.append(float(category_count))
        state["frontier_perplexity_ema_by_scale"] = scale_ema
        state["visited_public_policy_route_perplexity_ema"] = visited_route_ema
        estimator_probability = estimator_probability_from_perplexity(
            float(scale_ema[curriculum.active_scale_count - 1]),
            category_count=category_count,
        )

    def drain_control_observations(*, wait: bool) -> None:
        while pending_control_observations:
            observation, payload = pending_control_observations[0]
            values = observation.collect(wait=wait)
            if values is None:
                return
            pending_control_observations.popleft()
            apply_control_observation(payload, values)

    report_device_started = torch.cuda.Event(enable_timing=True)
    report_device_started.record()
    report_images_seen = int(state["local_images_seen"])
    report_preparation_seconds = 0.0
    report_frontier_and_preparation_pipeline_seconds = 0.0
    report_frontier_sampling_seconds = 0.0
    report_frontier_backward_seconds = 0.0
    report_document_packing_seconds = 0.0
    report_document_packing_wait_seconds = 0.0
    report_resident_stage_wait_seconds = 0.0
    report_resident_stage_ready_steps = 0
    report_resident_copy_ready_steps = 0
    report_resident_copy_samples = 0
    profiled_device_events = None
    profiled_device_memory_bytes = None
    profiled_resident_transfer_bytes = None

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
                _prepare_sparse_cursors,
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
    resident_executor = ThreadPoolExecutor(max_workers=1)
    document_packing_executor = ThreadPoolExecutor(max_workers=1)
    outer_interval = (
        0
        if not diloco_enabled
        else int(diloco_values["outer_interval_optimizer_steps"])
    )
    finite_since_check = torch.ones(
        (), dtype=torch.int32, device=device
    )
    diagnostic_profiler = None
    if os.environ.get("SIT_PROFILE_OPERATORS"):
        diagnostic_profiler = torch.profiler.profile(
            activities=(
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ),
            schedule=torch.profiler.schedule(
                wait=1,
                warmup=0,
                active=1,
                repeat=1,
            ),
            record_shapes=False,
            profile_memory=False,
        )
        diagnostic_profiler.__enter__()
    while diloco_enabled or float(state["training_seconds"]) < maximum_seconds:
        drain_control_observations(wait=False)
        next_step = int(state["steps"]) + 1
        control_step = next_step % control_interval == 0
        report_step = next_step % telemetry_interval == 0
        profile_step = next_step % telemetry_interval == telemetry_interval - 1
        device_events = [] if profile_step else None
        device_memory_bytes = (
            {"before_sparse_preparation": torch.cuda.memory_allocated(device)}
            if profile_step
            else None
        )
        current_images_seen = int(state["images_seen"])
        current_scale_count = curriculum.active_scale_count
        resident_matches = (
            resident_prefetched
            and resident_prefetched[0][0] == current_images_seen
            and resident_prefetched[0][1] == current_scale_count
        )
        cursor_matches = (
            prefetched
            and prefetched[0][0] == current_images_seen
            and prefetched[0][1] == current_scale_count
        )
        if not resident_matches and not cursor_matches:
            while resident_prefetched:
                close_resident(resident_prefetched.popleft())
            for _images, _scales, future in prefetched:
                _close_cursor_future(future)
            prefetched.clear()
            for ahead in range(prefetch_depth):
                prefetched.append(
                    submit_cursor(
                        cursor_executor,
                        current_images_seen + ahead * image_stride,
                        current_scale_count,
                    )
                )
        frontier_and_preparation_pipeline_started = time.perf_counter()
        if not resident_matches:
            resident_prefetched.append(
                submit_resident(resident_executor, prefetched.popleft())
            )
        _, _, _, resident_future = resident_prefetched.popleft()
        resident_stage_ready = resident_future.done()
        resident_stage_wait_started = time.perf_counter()
        (
            _images,
            _scales,
            host_batch,
            resident_batch,
            source_tree_law,
            resident_copy_started,
            resident_ready,
        ) = resident_future.result()
        resident_stage_wait_seconds = (
            time.perf_counter() - resident_stage_wait_started
        )
        report_resident_stage_wait_seconds += resident_stage_wait_seconds
        report_resident_stage_ready_steps += int(resident_stage_ready)
        if report_step:
            report_resident_copy_ready_steps += int(resident_ready.query())
            report_resident_copy_samples += 1
        resident_wait_started = (
            torch.cuda.Event(enable_timing=True)
            if device_events is not None
            else None
        )
        resident_wait_finished = (
            torch.cuda.Event(enable_timing=True)
            if device_events is not None
            else None
        )
        if resident_wait_started is not None:
            resident_wait_started.record()
        torch.cuda.current_stream(device).wait_event(resident_ready)
        if resident_wait_finished is not None:
            resident_wait_finished.record()
            device_events.append((
                "resident_h2d_dependency",
                resident_wait_started,
                resident_wait_finished,
            ))
            device_events.append((
                "resident_h2d_copy",
                resident_copy_started,
                resident_ready,
            ))
        tail_images_seen = current_images_seen + prefetch_depth * image_stride
        prefetched.append(
            submit_cursor(
                cursor_executor,
                tail_images_seen,
                current_scale_count,
            )
        )
        if not resident_prefetched and prefetched:
            resident_prefetched.append(
                submit_resident(resident_executor, prefetched.popleft())
            )
        synchronizer.zero()
        frontier_profiler = None
        if (
            os.environ.get("SIT_PROFILE_FRONTIER")
            and next_step == int(
                os.environ.get("SIT_PROFILE_FRONTIER_STEP", "2")
            )
        ):
            frontier_profiler = torch.profiler.profile(
                activities=(
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ),
                record_shapes=False,
                profile_memory=False,
            )
            frontier_profiler.__enter__()
        frontier_sampling_started = time.perf_counter()
        frontier_sampling_device_started = (
            torch.cuda.Event(enable_timing=True)
            if device_events is not None
            else None
        )
        frontier_sampling_device_finished = (
            torch.cuda.Event(enable_timing=True)
            if device_events is not None
            else None
        )
        if frontier_sampling_device_started is not None:
            frontier_sampling_device_started.record()
        sampled_frontiers = data_module.sample_frontiers_from_resident_batch(
            resident_batch,
            model.frontier_estimator(),
            _sampling_configuration(configuration, current_scale_count),
            estimator_perplexity=tuple(
                float(value)
                for value in state["frontier_perplexity_ema_by_scale"]
            ),
        )
        report_frontier_sampling_seconds += (
            time.perf_counter() - frontier_sampling_started
        )
        if frontier_sampling_device_finished is not None:
            frontier_sampling_device_finished.record()
            device_events.append((
                "frontier_sampling",
                frontier_sampling_device_started,
                frontier_sampling_device_finished,
            ))
        all_frontier_traces = sampled_frontiers.trace
        frontier = sparse_frontier_losses(all_frontier_traces)
        packed_encoder_content_rows = (
            sampled_frontiers.execution_coefficients.row_count
        )
        packing_dependency = torch.cuda.Event()
        packing_dependency.record()
        document_packing_future = document_packing_executor.submit(
            stage_document_batch,
            sampled_frontiers,
            packing_dependency,
            device_events is not None,
        )
        # The sampled A-policy graph is independent of the subsequent packed
        # autoencoder call. Retiring it now preserves the exact summed
        # gradient while preventing both graphs from occupying the device at
        # once. The synchronizer's FP accumulation buffers carry these
        # gradients into the final model-call reduction.
        synchronizer.begin_microbatch(final=False)
        frontier_backward_started = time.perf_counter()
        frontier_backward_device_started = (
            torch.cuda.Event(enable_timing=True)
            if device_events is not None
            else None
        )
        frontier_backward_device_finished = (
            torch.cuda.Event(enable_timing=True)
            if device_events is not None
            else None
        )
        if frontier_backward_device_started is not None:
            frontier_backward_device_started.record()
        (
            float(training["frontier_loss_weight"]) * frontier.nll
        ).backward()
        synchronizer.accumulate()
        if frontier_profiler is not None:
            frontier_profiler.__exit__(None, None, None)
            print(frontier_profiler.key_averages().table(
                sort_by="self_cuda_time_total",
                row_limit=80,
            ))
        report_frontier_backward_seconds += (
            time.perf_counter() - frontier_backward_started
        )
        if frontier_backward_device_finished is not None:
            frontier_backward_device_finished.record()
            device_events.append((
                "frontier_backward",
                frontier_backward_device_started,
                frontier_backward_device_finished,
            ))
        ground_truth_tree_law = (
            sparse_tree_law_to(
                source_tree_law,
                device,
                non_blocking=True,
            )
            if report_step
            else None
        )
        document_packing_wait_started = time.perf_counter()
        (
            prepared_batch,
            encoder_execution_layout,
            document_packing_seconds,
            document_packing_device_started,
            document_framing_device_finished,
            document_packing_device_finished,
        ) = document_packing_future.result()
        document_packing_wait_seconds = (
            time.perf_counter() - document_packing_wait_started
        )
        report_document_packing_wait_seconds += (
            document_packing_wait_seconds
        )
        torch.cuda.current_stream(device).wait_event(
            document_packing_device_finished
        )
        sampled_groups = (prepared_batch,)
        encoder_execution_layouts = (encoder_execution_layout,)
        report_document_packing_seconds += document_packing_seconds
        if document_packing_device_started is not None:
            device_events.append((
                "document_packing",
                document_packing_device_started,
                document_packing_device_finished,
            ))
            device_events.append((
                "sparse_batch_framing",
                document_packing_device_started,
                document_framing_device_finished,
            ))
            device_events.append((
                "encoder_execution_layout",
                document_framing_device_finished,
                document_packing_device_finished,
            ))
        preparation_seconds = (
            resident_stage_wait_seconds + document_packing_wait_seconds
        )
        frontier_and_preparation_pipeline_seconds = (
            time.perf_counter() - frontier_and_preparation_pipeline_started
        )
        if device_memory_bytes is not None:
            device_memory_bytes["after_sparse_preparation"] = (
                torch.cuda.memory_allocated(device)
            )
            torch.cuda.reset_peak_memory_stats(device)
        report_preparation_seconds += preparation_seconds
        report_frontier_and_preparation_pipeline_seconds += (
            frontier_and_preparation_pipeline_seconds
        )
        reconstruction_total = frontier.nll.detach().new_zeros(())
        reconstruction_coefficient = frontier.nll.detach().new_zeros(())
        reconstruction_visited_public_policy_route_nll = (
            reconstruction_coefficient.clone()
        )
        reconstruction_visited_public_policy_route_accuracy = (
            reconstruction_coefficient.clone()
        )
        reconstruction_ground_truth_false_negative_fraction = (
            reconstruction_coefficient.clone()
        )
        reconstruction_executed_excess_to_ground_truth_fraction = (
            reconstruction_coefficient.clone()
        )
        reconstruction_executed_to_ground_truth_row_ratio = (
            reconstruction_coefficient.clone()
        )
        reconstruction_metadata_rvq_fit = reconstruction_coefficient.clone()
        reconstruction_route_rvq_fit = reconstruction_coefficient.clone()
        reconstruction_support_prefix = reconstruction_coefficient.clone()
        reconstruction_support_band_relative = (
            reconstruction_coefficient.clone()
        )
        reconstruction_support_inactive_leakage = (
            reconstruction_coefficient.clone()
        )
        route_stage_count = model.config.epsilon_ztc_field.rvq_stage_count
        a_route_entropy_bits = reconstruction_coefficient.clone()
        b_route_entropy_bits = reconstruction_coefficient.clone()
        a_route_stage_perplexity = torch.zeros(
            route_stage_count, dtype=torch.float32, device=device
        )
        b_route_stage_perplexity = torch.zeros_like(
            a_route_stage_perplexity
        )
        a_route_stage_codebook_utilization = torch.zeros_like(
            a_route_stage_perplexity
        )
        b_route_stage_codebook_utilization = torch.zeros_like(
            a_route_stage_perplexity
        )
        metadata_token_total = 0
        route_token_total = 0
        geometry_word_total = 0
        content_row_total = 0
        metadata_document_counts = []
        public_route_document_counts = []
        geometry_document_counts = []
        executed_scale_document_counts = []
        public_route_active_row_counts = []
        reconstruction_tree_parts = []
        for group_index, (sampled, encoder_execution_layout) in enumerate(zip(
            sampled_groups,
            encoder_execution_layouts,
            strict=True,
        )):
            final_group = group_index == len(sampled_groups) - 1
            document_weight = (
                sampled.execution_coefficients.document_count / physical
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
            public_policy_estimator_probability = (
                estimator_probability_from_perplexity(
                    float(
                        state["visited_public_policy_route_perplexity_ema"]
                    ),
                    category_count=route_category_count,
                )
            )
            encoder_profiler = None
            if (
                os.environ.get("SIT_PROFILE_ENCODER")
                and next_step == 2
                and group_index == 0
            ):
                encoder_profiler = torch.profiler.profile(
                    activities=(
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ),
                    record_shapes=bool(
                        os.environ.get("SIT_PROFILE_ENCODER_SHAPES")
                    ),
                    profile_memory=False,
                    with_stack=bool(
                        os.environ.get("SIT_PROFILE_ENCODER_STACKS")
                    ),
                )
                encoder_profiler.__enter__()
            encoded = model.encode_with_auxiliary(
                sampled,
                encoder_execution_layout,
                route_estimator_probability=public_policy_estimator_probability,
                route_sampling_temperature=float(
                    route_sampling["sampling_temperature"]
                ),
            )
            public_route_active_row_counts.append(
                torch.tensor(
                    sum(
                        masks.shape[0]
                        for masks in (
                            encoded.on_policy_targets.route
                            .scale_successor_masks
                        )
                    ),
                    dtype=torch.int64,
                    device=device,
                )
            )
            if encoder_profiler is not None:
                encoder_profiler.__exit__(None, None, None)
                encoder_trace_path = os.environ.get(
                    "SIT_PROFILE_ENCODER_TRACE"
                )
                if encoder_trace_path:
                    encoder_profiler.export_chrome_trace(
                        encoder_trace_path
                    )
                print(encoder_profiler.key_averages().table(
                    sort_by="self_cuda_time_total",
                    row_limit=120,
                ))
                if os.environ.get("SIT_PROFILE_ENCODER_SHAPES"):
                    print(encoder_profiler.key_averages(
                        group_by_input_shape=True,
                    ).table(
                        sort_by="self_cuda_time_total",
                        row_limit=100,
                    ))
                print(encoder_profiler.key_averages(
                    group_by_stack_n=(
                        8
                        if os.environ.get("SIT_PROFILE_ENCODER_STACKS")
                        else 0
                    ),
                ).table(
                    sort_by="self_cpu_time_total",
                    row_limit=80,
                ))
                if os.environ.get("SIT_PROFILE_ENCODER_STACKS"):
                    synchronization_stacks = {}
                    for event in encoder_profiler.events():
                        if event.name != "cudaStreamSynchronize":
                            continue
                        stack = tuple(event.stack)
                        count, microseconds = synchronization_stacks.get(
                            stack,
                            (0, 0.0),
                        )
                        synchronization_stacks[stack] = (
                            count + 1,
                            microseconds + float(event.self_cpu_time_total),
                        )
                    print("Encoder CUDA stream synchronization callsites:")
                    for stack, (count, microseconds) in sorted(
                        synchronization_stacks.items(),
                        key=lambda item: item[1][1],
                        reverse=True,
                    ):
                        print(
                            f"count={count} cpu_ms={microseconds / 1000.0:.3f}"
                        )
                        print("\n".join(stack[:16]))
            encoder_repeat_count = int(
                os.environ.get("SIT_REPEAT_ENCODER_PROFILE", "0")
            )
            if (
                encoder_repeat_count > 0
                and next_step == 2
                and group_index == 0
            ):
                with torch.no_grad():
                    for _ in range(2):
                        diagnostic_encoded = model.encode_with_auxiliary(
                            sampled,
                            encoder_execution_layout,
                            route_estimator_probability=(
                                public_policy_estimator_probability
                            ),
                            route_sampling_temperature=float(
                                route_sampling["sampling_temperature"]
                            ),
                        )
                    repeat_started = torch.cuda.Event(enable_timing=True)
                    repeat_finished = torch.cuda.Event(enable_timing=True)
                    repeat_started.record()
                    for _ in range(encoder_repeat_count):
                        diagnostic_encoded = model.encode_with_auxiliary(
                            sampled,
                            encoder_execution_layout,
                            route_estimator_probability=(
                                public_policy_estimator_probability
                            ),
                            route_sampling_temperature=float(
                                route_sampling["sampling_temperature"]
                            ),
                        )
                    repeat_finished.record()
                    repeat_finished.synchronize()
                print(
                    "SIT repeated encoder profile: "
                    f"{repeat_started.elapsed_time(repeat_finished) / encoder_repeat_count:.3f} "
                    "ms/call"
                )
                del diagnostic_encoded
            if device_memory_bytes is not None:
                device_memory_bytes["after_encoder"] = max(
                    device_memory_bytes.get("after_encoder", 0),
                    torch.cuda.memory_allocated(device),
                )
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
            decoded = model.decode_on_policy(
                encoded.encoding,
                encoded.on_policy_targets,
            )
            if device_memory_bytes is not None:
                device_memory_bytes["after_decoder"] = max(
                    device_memory_bytes.get("after_decoder", 0),
                    torch.cuda.memory_allocated(device),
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
                sampled,
                configuration=configuration["loss"],
                route_weight=float(training["route_loss_weight"]),
                metadata_rvq_weight=model.config.metadata_rvq_fit_loss_weight,
            )
            if device_memory_bytes is not None:
                device_memory_bytes["after_losses"] = max(
                    device_memory_bytes.get("after_losses", 0),
                    torch.cuda.memory_allocated(device),
                )
            if report_step:
                with torch.no_grad():
                    reconstruction_tree_parts.append(
                        sparse_reconstruction_tree_statistics(
                            decoded,
                            sampled,
                            encoded.on_policy_targets,
                        )
                    )
            total = reconstruction.total * document_weight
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
            if device_memory_bytes is not None:
                device_memory_bytes["after_backward"] = max(
                    device_memory_bytes.get("after_backward", 0),
                    torch.cuda.memory_allocated(device),
                )
            if backward_finished is not None:
                backward_finished.record()
                device_events.append(
                    ("backward", backward_started, backward_finished)
                )
            synchronizer.accumulate()
            reconstruction_coefficient.add_(
                reconstruction.coefficient.detach(), alpha=document_weight
            )
            reconstruction_total.add_(
                reconstruction.total.detach(), alpha=document_weight
            )
            reconstruction_visited_public_policy_route_nll.add_(
                reconstruction.visited_public_policy_route_nll.detach(),
                alpha=document_weight,
            )
            reconstruction_visited_public_policy_route_accuracy.add_(
                reconstruction.visited_public_policy_route_accuracy.detach(),
                alpha=document_weight,
            )
            reconstruction_ground_truth_false_negative_fraction.add_(
                reconstruction.ground_truth_false_negative_fraction.detach(),
                alpha=document_weight,
            )
            reconstruction_executed_excess_to_ground_truth_fraction.add_(
                reconstruction.executed_excess_to_ground_truth_fraction.detach(),
                alpha=document_weight,
            )
            reconstruction_executed_to_ground_truth_row_ratio.add_(
                reconstruction.executed_to_ground_truth_row_ratio.detach(),
                alpha=document_weight,
            )
            reconstruction_metadata_rvq_fit.add_(
                reconstruction.metadata_rvq_fit.detach(),
                alpha=document_weight,
            )
            reconstruction_route_rvq_fit.add_(
                reconstruction.route_rvq_fit.detach(),
                alpha=document_weight,
            )
            reconstruction_support_prefix.add_(
                reconstruction.support_prefix.detach(),
                alpha=document_weight,
            )
            reconstruction_support_band_relative.add_(
                reconstruction.support_band_relative.detach(),
                alpha=document_weight,
            )
            reconstruction_support_inactive_leakage.add_(
                reconstruction.support_inactive_leakage.detach(),
                alpha=document_weight,
            )
            a_route_entropy_bits.add_(
                encoded.encoding.a_route_entropy_bits_per_document.detach(),
                alpha=document_weight,
            )
            b_route_entropy_bits.add_(
                encoded.encoding.b_route_entropy_bits_per_document.detach(),
                alpha=document_weight,
            )
            a_route_stage_perplexity.add_(
                encoded.encoding.a_route_stage_perplexity.detach(),
                alpha=document_weight,
            )
            b_route_stage_perplexity.add_(
                encoded.encoding.b_route_stage_perplexity.detach(),
                alpha=document_weight,
            )
            a_route_stage_codebook_utilization.add_(
                encoded.encoding.a_route_stage_codebook_utilization.detach(),
                alpha=document_weight,
            )
            b_route_stage_codebook_utilization.add_(
                encoded.encoding.b_route_stage_codebook_utilization.detach(),
                alpha=document_weight,
            )
            metadata_token_total += encoded.encoding.metadata_token_ids.numel()
            route_token_total += encoded.encoding.tree_route_code.token_ids.numel()
            geometry_word_total += encoded.encoding.geometry_word_count
            content_row_total += sum(
                values.shape[0] for values in decoded.scale_values
            )
            if control_step:
                metadata_document_counts.append(
                    encoded.encoding.metadata_document_offsets.diff()
                )
                route_code = encoded.encoding.tree_route_code
                public_route_document_counts.append(
                    route_code.token_document_offsets.diff()
                )
                documents = sampled.execution_coefficients.document_count
                geometry_document_counts.append(torch.full(
                    (documents,),
                    encoded.encoding.geometry_word_count // documents,
                    dtype=torch.int64,
                    device=device,
                ))
                executed_scale_document_counts.append(torch.stack(tuple(
                    offsets.diff() for offsets in decoded.scale_document_offsets
                )))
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
        gradient_reduction_started = (
            torch.cuda.Event(enable_timing=True)
            if device_events is not None
            else None
        )
        gradient_reduction_finished = (
            torch.cuda.Event(enable_timing=True)
            if device_events is not None
            else None
        )
        if gradient_reduction_started is not None:
            gradient_reduction_started.record()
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
        if control_step or outer_boundary:
            observed_perplexity = frontier.perplexity.detach().clone()
            observed_route_nll = (
                reconstruction_visited_public_policy_route_nll.detach().clone()
            )
            perplexity_by_scale = frontier.perplexity_by_scale.detach().clone()
            if control_step and world_size > 1 and not diloco_enabled:
                distributed.all_reduce(observed_perplexity)
                observed_perplexity.div_(world_size)
                distributed.all_reduce(observed_route_nll)
                observed_route_nll.div_(world_size)
                distributed.all_reduce(perplexity_by_scale)
                perplexity_by_scale.div_(world_size)
            control_tensors = {
                "finite_since_check": finite_since_check,
                "perplexity": observed_perplexity,
                "scale_perplexity": perplexity_by_scale,
                "public_route_perplexity": observed_route_nll.exp(),
                "metadata_counts": torch.cat(tuple(metadata_document_counts)),
                "public_route_counts": torch.cat(
                    tuple(public_route_document_counts)
                ),
                "geometry_counts": torch.cat(tuple(geometry_document_counts)),
                "a_executed_counts": (
                    all_frontier_traces.document_scale_executed_row_counts
                ),
                "a_ground_truth_rows": (
                    all_frontier_traces
                    .document_scale_ground_truth_row_counts
                ),
                "a_ground_truth_capacities": (
                    all_frontier_traces
                    .document_scale_ground_truth_capacities
                ),
                "b_executed_counts": torch.cat(tuple(
                    counts.reshape(-1)
                    for counts in executed_scale_document_counts
                )),
            }
            pending_control_observations.append((
                _AsynchronousTensorObservation(control_tensors),
                {
                    "optimizer_update": next_optimizer_update,
                    "apply_curriculum": control_step,
                    "document_count": (
                        all_frontier_traces
                        .document_scale_executed_row_counts.shape[0]
                    ),
                    "a_scale_count": (
                        all_frontier_traces
                        .document_scale_executed_row_counts.shape[1]
                    ),
                    "b_shapes": tuple(
                        tuple(counts.shape)
                        for counts in executed_scale_document_counts
                    ),
                },
            ))
            finite_since_check.fill_(1)
            if outer_boundary:
                # DiLoCo is already an explicit distributed boundary.  Resolve
                # queued numerical failures before publishing any parameter
                # delta, while ordinary control updates remain asynchronous.
                drain_control_observations(wait=True)
        learning_rate = _learning_rate(
            optimizer,
            configuration,
            int(state["optimizer_updates"]),
        )
        if gradient_reduction_finished is not None:
            gradient_reduction_finished.record()
            device_events.append((
                "gradient_reduction_and_norm",
                gradient_reduction_started,
                gradient_reduction_finished,
            ))
        adamw_started = (
            torch.cuda.Event(enable_timing=True)
            if device_events is not None
            else None
        )
        adamw_finished = (
            torch.cuda.Event(enable_timing=True)
            if device_events is not None
            else None
        )
        if adamw_started is not None:
            adamw_started.record()
        optimizer.step(
            synchronizer.gradients(),
            found_inf=1 - finite_value,
        )
        if adamw_finished is not None:
            adamw_finished.record()
            device_events.append(("adamw", adamw_started, adamw_finished))
        model.update_sparse_router_bias_()
        state["optimizer_updates"] = next_optimizer_update
        outer = (
            None
            if diloco is None
            else diloco.maybe_exchange(
                step_end=next_optimizer_update,
                example_end=int(state["local_images_seen"]) + physical,
            )
        )
        if outer is not None:
            optimizer.refresh_model_parameters_()
        synchronizer.zero()
        if optimizer_finished is not None:
            optimizer_finished.record()
            device_events.append(
                ("gradient_and_optimizer", optimizer_started, optimizer_finished)
            )
            profiled_device_events = device_events
            profiled_resident_transfer_bytes = host_batch.storage_bytes
            if device_memory_bytes is not None:
                device_memory_bytes["after_optimizer"] = (
                    torch.cuda.memory_allocated(device)
                )
                device_memory_bytes["profiled_peak"] = (
                    torch.cuda.max_memory_allocated(device)
                )
                profiled_device_memory_bytes = device_memory_bytes

        reconstruction_tree = (
            combine_sparse_reconstruction_tree_statistics(
                tuple(reconstruction_tree_parts)
            )
            if report_step
            else None
        )
        execution_tree_law = (
            compare_sparse_tree_laws(
                ground_truth_tree_law,
                reconstruction_tree.executed_law,
            )
            if report_step
            else None
        )
        decoded_coefficient_tree_law = (
            compare_sparse_tree_laws(
                ground_truth_tree_law,
                reconstruction_tree.decoded_coefficient_law,
            )
            if report_step
            else None
        )

        scale_ema = list(state["frontier_perplexity_ema_by_scale"])
        visited_public_policy_route_perplexity_ema = float(
            state["visited_public_policy_route_perplexity_ema"]
        )
        curriculum_observation = latest_curriculum_observation
        state["resolution_curriculum"] = curriculum.state_dict()
        state["steps"] = int(state["steps"]) + 1
        state["images_seen"] = int(state["images_seen"]) + physical * world_size
        state["local_images_seen"] = (
            int(state["local_images_seen"]) + physical
        )
        state["training_seconds"] = (
            carried_seconds + time.perf_counter() - run_started
        )
        if telemetry is not None and report_step:
            report_device_finished = torch.cuda.Event(enable_timing=True)
            report_device_finished.record()
            cuda_memory = torch.cuda.memory_stats(device)
            report_images = (
                int(state["local_images_seen"]) - report_images_seen
            )
            if reconstruction_tree is None:
                raise RuntimeError("report step omitted sparse tree statistics")
            if execution_tree_law is None:
                raise RuntimeError("report step omitted execution tree law")
            if decoded_coefficient_tree_law is None:
                raise RuntimeError(
                    "report step omitted decoded coefficient tree law"
                )
            report_device_values = {
                "public_route_active_rows": torch.stack(
                    tuple(public_route_active_row_counts)
                ).sum(),
                "frontier_nll": frontier.nll,
                "frontier_perplexity": frontier.perplexity,
                "frontier_perplexity_by_scale": frontier.perplexity_by_scale,
                "frontier_accuracy": frontier.accuracy,
                "frontier_target_live_fraction": frontier.target_live_fraction,
                "frontier_predicted_live_fraction": frontier.predicted_live_fraction,
                "frontier_mask_distribution_js": frontier.mask_distribution_js,
                "estimator_selection_fraction": frontier.estimator_selection_fraction,
                "total_loss": reconstruction_total
                + float(training["frontier_loss_weight"]) * frontier.nll.detach(),
                "coefficient_loss": reconstruction_coefficient,
                "visited_public_policy_route_nll": reconstruction_visited_public_policy_route_nll,
                "visited_public_policy_route_perplexity": reconstruction_visited_public_policy_route_nll.exp(),
                "visited_public_policy_route_accuracy": reconstruction_visited_public_policy_route_accuracy,
                "ground_truth_false_negative_fraction": reconstruction_ground_truth_false_negative_fraction,
                "executed_excess_to_ground_truth_fraction": reconstruction_executed_excess_to_ground_truth_fraction,
                "executed_to_ground_truth_row_ratio": reconstruction_executed_to_ground_truth_row_ratio,
                "metadata_rvq_fit_loss": reconstruction_metadata_rvq_fit,
                "epsilon_ztc_field_rvq_fit_loss": reconstruction_route_rvq_fit,
                "a_route_entropy_bits_per_document": a_route_entropy_bits,
                "b_route_entropy_bits_per_document": b_route_entropy_bits,
                "a_route_stage_perplexity": a_route_stage_perplexity,
                "b_route_stage_perplexity": b_route_stage_perplexity,
                "a_route_stage_codebook_utilization": a_route_stage_codebook_utilization,
                "b_route_stage_codebook_utilization": b_route_stage_codebook_utilization,
                "support_prefix_loss": reconstruction_support_prefix,
                "support_band_relative_loss": reconstruction_support_band_relative,
                "support_inactive_leakage_loss": reconstruction_support_inactive_leakage,
                "ground_truth_target_scale_row_counts": reconstruction_tree.target_scale_row_counts,
                "executed_scale_row_counts": reconstruction_tree.reconstructed_scale_row_counts,
                "executed_vs_ground_truth_scale_row_distribution_js": reconstruction_tree.scale_row_distribution_js,
                "executed_vs_ground_truth_row_ratio": reconstruction_tree.reconstructed_to_target_row_ratio,
                "executed_vs_ground_truth_successor_mask_distribution_js": reconstruction_tree.successor_mask_distribution_js,
                "executed_vs_ground_truth_successor_mask_accuracy": reconstruction_tree.successor_mask_accuracy,
                "ground_truth_sparse_rows": ground_truth_tree_law.scale_row_counts.sum(),
                "executed_sparse_rows": reconstruction_tree.executed_law.scale_row_counts.sum(),
                "decoded_coefficient_sparse_rows": reconstruction_tree.decoded_coefficient_law.scale_row_counts.sum(),
                "executed_vs_ground_truth_scale_js": execution_tree_law.scale_row_distribution_js,
                "decoded_coefficient_vs_ground_truth_scale_js": decoded_coefficient_tree_law.scale_row_distribution_js,
                "gradient_norm": gradient_norm,
                "finite_update": finite_value,
                **_sparse_tree_device_metrics(
                    ground_truth_tree_law,
                    reconstruction_tree.executed_law,
                    execution_tree_law,
                    prefix="executed_sparse_tree",
                ),
                **_sparse_tree_device_metrics(
                    ground_truth_tree_law,
                    reconstruction_tree.decoded_coefficient_law,
                    decoded_coefficient_tree_law,
                    prefix="decoded_coefficient_sparse_tree",
                ),
            }
            report_values = transfer_tensors(report_device_values)
            # The reporting transfer has already completed this stream.  Apply
            # any now-ready control observation without another synchronization
            # so the emitted curriculum metrics describe this report interval.
            drain_control_observations(wait=False)
            scale_ema = list(state["frontier_perplexity_ema_by_scale"])
            visited_public_policy_route_perplexity_ema = float(
                state["visited_public_policy_route_perplexity_ema"]
            )
            curriculum_observation = latest_curriculum_observation
            report_seconds = (
                report_device_started.elapsed_time(report_device_finished)
                / 1000.0
            )
            report_finished = time.perf_counter()

            def report_scalar(name):
                return report_values[name][0]

            def report_vector(name, *, integer=False):
                values = report_values[name]
                if integer:
                    return [int(value) for value in values]
                return list(values)

            public_route_active_rows = int(report_scalar(
                "public_route_active_rows"
            ))
            perplexity_value = report_scalar("frontier_perplexity")
            scale_perplexity_values = report_values[
                "frontier_perplexity_by_scale"
            ]
            device_stage_milliseconds = None
            if profiled_device_events is not None:
                device_stage_milliseconds = {}
                for name, started, finished in profiled_device_events:
                    device_stage_milliseconds[name] = (
                        device_stage_milliseconds.get(name, 0.0)
                        + started.elapsed_time(finished)
                    )
            resident_h2d_milliseconds = (
                None
                if device_stage_milliseconds is None
                else device_stage_milliseconds.get("resident_h2d_copy")
            )
            resident_h2d_bandwidth_gigabytes_per_second = (
                None
                if (
                    resident_h2d_milliseconds is None
                    or resident_h2d_milliseconds <= 0.0
                    or profiled_resident_transfer_bytes is None
                )
                else (
                    profiled_resident_transfer_bytes
                    / resident_h2d_milliseconds
                    / 1.0e6
                )
            )
            telemetry.write(json.dumps({
                "phase": "training",
                "step": state["steps"],
                "optimizer_updates": state["optimizer_updates"],
                "learning_rate": learning_rate,
                "images_seen": state["images_seen"],
                "local_images_seen": state["local_images_seen"],
                "rank": rank,
                "training_seconds": state["training_seconds"],
                "step_seconds": report_seconds / telemetry_interval,
                "preparation_seconds": (
                    report_preparation_seconds / telemetry_interval
                ),
                "frontier_and_preparation_pipeline_seconds": (
                    report_frontier_and_preparation_pipeline_seconds
                    / telemetry_interval
                ),
                "frontier_sampling_host_seconds": (
                    report_frontier_sampling_seconds / telemetry_interval
                ),
                "frontier_backward_host_seconds": (
                    report_frontier_backward_seconds / telemetry_interval
                ),
                "document_packing_host_seconds": (
                    report_document_packing_seconds / telemetry_interval
                ),
                "document_packing_wait_host_seconds": (
                    report_document_packing_wait_seconds
                    / telemetry_interval
                ),
                "resident_stage_wait_seconds": (
                    report_resident_stage_wait_seconds / telemetry_interval
                ),
                "resident_stage_ready_fraction": (
                    report_resident_stage_ready_steps / telemetry_interval
                ),
                "resident_copy_ready_fraction": (
                    report_resident_copy_ready_steps
                    / max(report_resident_copy_samples, 1)
                ),
                "cuda_allocated_bytes": int(
                    cuda_memory.get("allocated_bytes.all.current", 0)
                ),
                "cuda_reserved_bytes": int(
                    cuda_memory.get("reserved_bytes.all.current", 0)
                ),
                "cuda_peak_active_bytes": int(
                    cuda_memory.get("active_bytes.all.peak", 0)
                ),
                "cuda_peak_reserved_bytes": int(
                    cuda_memory.get("reserved_bytes.all.peak", 0)
                ),
                "cuda_allocator_retries": int(
                    cuda_memory.get("num_alloc_retries", 0)
                ),
                "cuda_ooms": int(cuda_memory.get("num_ooms", 0)),
                "images_per_second": report_images / report_seconds,
                "local_images_per_second": report_images / report_seconds,
                "device_stage_milliseconds": device_stage_milliseconds,
                "data_presentation_device_seconds": (
                    None
                    if device_stage_milliseconds is None
                    else device_stage_milliseconds.get(
                        "document_packing", 0.0
                    ) / 1000.0
                ),
                "resident_transfer_bytes": (
                    profiled_resident_transfer_bytes
                ),
                "resident_h2d_bandwidth_gigabytes_per_second": (
                    resident_h2d_bandwidth_gigabytes_per_second
                ),
                "device_stage_allocated_bytes": (
                    profiled_device_memory_bytes
                ),
                "inner_gradient_world_size": (
                    1 if diloco_enabled else world_size
                ),
                "active_scale_count": curriculum.active_scale_count,
                "content_rows": content_row_total,
                "public_route_active_rows": public_route_active_rows,
                "model_calls_per_update": 1,
                "model_call_documents": physical,
                "packed_encoder_content_rows": packed_encoder_content_rows,
                "projection_preflight_content_rows": (
                    projection_preflight_content_rows
                ),
                "projection_preflight_content_rows_per_document": (
                    preflight_rows_per_document
                ),
                "frontier_row_count": frontier.row_count,
                "frontier_nll": report_scalar("frontier_nll"),
                "frontier_perplexity": perplexity_value,
                "frontier_perplexity_by_scale": scale_perplexity_values,
                "frontier_perplexity_ema_by_scale": scale_ema,
                "frontier_accuracy": report_scalar("frontier_accuracy"),
                "frontier_target_live_fraction": report_scalar("frontier_target_live_fraction"),
                "frontier_predicted_live_fraction": report_scalar("frontier_predicted_live_fraction"),
                "frontier_mask_distribution_js": report_scalar("frontier_mask_distribution_js"),
                "estimator_probability": estimator_probability,
                "scale_estimator_probabilities": all_frontier_traces.scale_estimator_probabilities,
                "estimator_selection_fraction": report_scalar("estimator_selection_fraction"),
                "total_loss": report_scalar("total_loss"),
                "coefficient_loss": report_scalar("coefficient_loss"),
                "visited_public_policy_route_perplexity_ema": (
                    visited_public_policy_route_perplexity_ema
                ),
                "public_policy_estimator_probability": (
                    public_policy_estimator_probability
                ),
                "visited_public_policy_route_nll": report_scalar("visited_public_policy_route_nll"),
                "visited_public_policy_route_perplexity": report_scalar("visited_public_policy_route_perplexity"),
                "visited_public_policy_route_accuracy": report_scalar("visited_public_policy_route_accuracy"),
                "ground_truth_false_negative_fraction": report_scalar("ground_truth_false_negative_fraction"),
                "executed_excess_to_ground_truth_fraction": report_scalar("executed_excess_to_ground_truth_fraction"),
                "executed_to_ground_truth_row_ratio": report_scalar("executed_to_ground_truth_row_ratio"),
                "metadata_rvq_fit_loss": report_scalar("metadata_rvq_fit_loss"),
                "epsilon_ztc_field_rvq_fit_loss": report_scalar("epsilon_ztc_field_rvq_fit_loss"),
                "a_route_entropy_bits_per_document": report_scalar("a_route_entropy_bits_per_document"),
                "b_route_entropy_bits_per_document": report_scalar("b_route_entropy_bits_per_document"),
                "a_route_stage_perplexity": report_vector("a_route_stage_perplexity"),
                "b_route_stage_perplexity": report_vector("b_route_stage_perplexity"),
                "a_route_stage_codebook_utilization": report_vector("a_route_stage_codebook_utilization"),
                "b_route_stage_codebook_utilization": report_vector("b_route_stage_codebook_utilization"),
                "support_prefix_loss": report_scalar("support_prefix_loss"),
                "support_band_relative_loss": report_scalar("support_band_relative_loss"),
                "support_inactive_leakage_loss": report_scalar("support_inactive_leakage_loss"),
                "metadata_tokens": metadata_token_total,
                "route_tokens": route_token_total,
                "geometry_words": geometry_word_total,
                "public_route_tokens": route_token_total,
                "public_overhead_words": (
                    route_token_total
                    + geometry_word_total
                    + metadata_token_total
                ),
                "ground_truth_target_scale_row_counts": report_vector(
                    "ground_truth_target_scale_row_counts",
                    integer=True,
                ),
                "executed_scale_row_counts": report_vector("executed_scale_row_counts", integer=True),
                "executed_vs_ground_truth_scale_row_distribution_js": report_scalar("executed_vs_ground_truth_scale_row_distribution_js"),
                "executed_vs_ground_truth_row_ratio": report_scalar("executed_vs_ground_truth_row_ratio"),
                "executed_vs_ground_truth_successor_mask_distribution_js": report_scalar("executed_vs_ground_truth_successor_mask_distribution_js"),
                "executed_vs_ground_truth_successor_mask_accuracy": report_scalar("executed_vs_ground_truth_successor_mask_accuracy"),
                "ground_truth_sparse_rows": int(report_scalar("ground_truth_sparse_rows")),
                "executed_sparse_rows": int(report_scalar("executed_sparse_rows")),
                "decoded_coefficient_sparse_rows": int(report_scalar("decoded_coefficient_sparse_rows")),
                "executed_vs_ground_truth_scale_js": report_scalar("executed_vs_ground_truth_scale_js"),
                "decoded_coefficient_vs_ground_truth_scale_js": report_scalar("decoded_coefficient_vs_ground_truth_scale_js"),
                **{
                    name: (
                        report_vector(name, integer=True)
                        if name.endswith("_counts")
                        else values[0]
                    )
                    for name, values in report_values.items()
                    if name.startswith("executed_sparse_tree_")
                    or name.startswith("decoded_coefficient_sparse_tree_")
                },
                "gradient_norm": report_scalar("gradient_norm"),
                "finite_update": bool(report_scalar("finite_update")),
                "curriculum": curriculum_observation,
                "diloco": None if diloco is None else diloco.telemetry(),
                "outer_update": outer,
            }, sort_keys=True) + "\n")
            telemetry.flush()
            report_device_started = torch.cuda.Event(enable_timing=True)
            report_device_started.record()
            report_images_seen = int(state["local_images_seen"])
            report_preparation_seconds = 0.0
            report_frontier_and_preparation_pipeline_seconds = 0.0
            report_frontier_sampling_seconds = 0.0
            report_frontier_backward_seconds = 0.0
            report_document_packing_seconds = 0.0
            report_document_packing_wait_seconds = 0.0
            report_resident_stage_wait_seconds = 0.0
            report_resident_stage_ready_steps = 0
            report_resident_copy_ready_steps = 0
            report_resident_copy_samples = 0
            profiled_device_events = None
            profiled_device_memory_bytes = None
            profiled_resident_transfer_bytes = None
        if diagnostic_profiler is not None:
            diagnostic_profiler.step()
        expired_locally = (
            float(state["training_seconds"]) >= maximum_seconds
        )
        if not diloco_enabled:
            if expired_locally:
                break
        elif int(state["steps"]) % outer_interval == 0:
            if expired_locally:
                break
        if float(state["training_seconds"]) >= next_checkpoint:
            # Checkpoint persistence is an explicit host boundary.  Include
            # every queued curriculum observation and fail the run on any
            # accumulated nonfinite update before recording resumable state.
            drain_control_observations(wait=True)
            state["resolution_curriculum"] = curriculum.state_dict()
            _save(
                _checkpoint_path(configuration, f"step_{state['steps']:06d}.pt"),
                model,
                optimizer,
                state,
                configuration,
                diloco,
                rank,
            )
            next_checkpoint += checkpoint_interval

    if diagnostic_profiler is not None:
        diagnostic_profiler.__exit__(None, None, None)
        print(diagnostic_profiler.key_averages().table(
            sort_by="self_cuda_time_total",
            row_limit=40,
        ))
    while resident_prefetched:
        close_resident(resident_prefetched.popleft())
    while prefetched:
        _, _, future = prefetched.popleft()
        _close_cursor_future(future)
    resident_executor.shutdown(wait=True, cancel_futures=False)
    document_packing_executor.shutdown(wait=True, cancel_futures=False)
    cursor_executor.shutdown(wait=True, cancel_futures=False)
    # Resolve the final asynchronous observation before DiLoCo publishes its
    # last state or the final checkpoint is made authoritative.
    drain_control_observations(wait=True)
    state["resolution_curriculum"] = curriculum.state_dict()
    if diloco is not None:
        diloco.finish(
            step_end=int(state["optimizer_updates"]),
            example_end=int(state["local_images_seen"]),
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
    )
    if telemetry is not None:
        telemetry.close()
    if world_size > 1:
        distributed.destroy_process_group()
    return _rank_path(final_path, rank)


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
