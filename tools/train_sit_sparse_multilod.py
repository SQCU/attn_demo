"""One-NFE training for the counted sparse multi-LOD spectral tokenizer."""

from argparse import ArgumentParser
from collections import deque
from collections.abc import Mapping
from contextlib import nullcontext
from datetime import timedelta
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
from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    build_codec,
    load_configuration,
)
from de_fault_transformer.optimizer import FP32MasterAdamW  # noqa: E402
from de_fault_transformer.train import OverlappedGradientAccumulator  # noqa: E402
from src.data import (  # noqa: E402
    EPSILON_ZTC_MASK_CATEGORY_COUNT,
    ScaleSupportCurriculum,
    allocate_sparse_coefficient_token_workspace,
    allocate_sparse_policy_operand_arena,
    estimator_probability_from_perplexity,
    fill_sparse_policy_operand_arena,
    open_sparse_multilod_autoencoding_data_module,
)
from src.dnn.modules import (  # noqa: E402
    SparseMultiLODContinuousSpectralImageTokenizer,
)
from src.losses import (  # noqa: E402
    allocate_sparse_multilod_loss_workspace,
    sparse_multilod_losses,
    sparse_reconstruction_tree_statistics,
)


CHECKPOINT_FORMAT = "sit_sparse_multilod_training_v6_single_nfe"


class _AsynchronousObservation:
    """Pinned telemetry publication whose host conversion is a report boundary."""

    def __init__(self, values: Mapping[str, torch.Tensor]) -> None:
        self.names = tuple(values)
        self.host = {}
        for name, value in values.items():
            source = value.detach().reshape(-1)
            target = torch.empty(
                source.shape,
                dtype=source.dtype,
                device="cpu",
                pin_memory=True,
            )
            target.copy_(source, non_blocking=True)
            self.host[name] = target
        self.finished = torch.cuda.Event()
        self.finished.record()

    def collect(self, *, wait: bool):
        if wait:
            self.finished.synchronize()
        elif not self.finished.query():
            return None
        return {
            name: tuple(self.host[name].tolist())
            for name in self.names
        }


class _RouteOverflowObservation:
    """Persistent asynchronous device status publication for grow/replay."""

    def __init__(self, device: torch.device) -> None:
        self.local_status = torch.empty((), dtype=torch.int32, device=device)
        self.global_status = torch.empty((), dtype=torch.int32, device=device)
        self.required_rows = torch.empty((), dtype=torch.int64, device=device)
        self.host_local_status = torch.empty((), dtype=torch.int32, pin_memory=True)
        self.host_global_status = torch.empty((), dtype=torch.int32, pin_memory=True)
        self.host_required_rows = torch.empty((), dtype=torch.int64, pin_memory=True)
        self.stream = torch.cuda.Stream(device=device)
        self.finished = torch.cuda.Event()

    def publish(self, model_forward, *, synchronize_ranks: bool) -> torch.Tensor:
        torch.bitwise_or(
            model_forward.a_route.status,
            model_forward.b_route.status,
            out=self.local_status,
        )
        self.global_status.copy_(self.local_status)
        if synchronize_ranks:
            distributed.all_reduce(
                self.global_status,
                op=distributed.ReduceOp.MAX,
            )
        torch.maximum(
            model_forward.a_route.required_row_capacity,
            model_forward.b_route.required_row_capacity,
            out=self.required_rows,
        )
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.host_local_status.copy_(self.local_status, non_blocking=True)
            self.host_global_status.copy_(self.global_status, non_blocking=True)
            self.host_required_rows.copy_(self.required_rows, non_blocking=True)
            self.finished.record(self.stream)
        return self.global_status.eq(0)

    def collect(self) -> tuple[bool, int]:
        if not self.finished.query():
            self.finished.synchronize()
        overflow = bool(self.host_global_status)
        required = (
            int(self.host_required_rows)
            if bool(self.host_local_status)
            else 0
        )
        return overflow, required


class _CudaPhaseTrace:
    """Accumulate asynchronous CUDA phase spans until a report boundary."""

    def __init__(self) -> None:
        self._started = None
        self._spans = []

    def begin(self) -> None:
        self._started = torch.cuda.Event(enable_timing=True)
        self._started.record()

    def end(self, name: str) -> None:
        finished = torch.cuda.Event(enable_timing=True)
        finished.record()
        self._spans.append((name, self._started, finished))
        self._started = finished

    def collect(self) -> dict[str, float]:
        seconds = {}
        for name, started, finished in self._spans:
            seconds[name] = seconds.get(name, 0.0) + (
                started.elapsed_time(finished) / 1000.0
            )
        self._started = None
        self._spans.clear()
        return seconds


def _learning_rate(optimizer, configuration, update: int) -> float:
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
    return dict(
        json.loads(path.expanduser().resolve().read_text())["islands"][island_name]
    )


def _rank_path(path: Path, rank: int) -> Path:
    if rank == 0:
        return path
    return path.with_name(f"{path.stem}.rank{rank}{path.suffix}")


def _checkpoint_path(configuration, name: str) -> Path:
    return ROOT / str(configuration["checkpoint"]["directory"]) / name


def _save(path, model, optimizer, state, configuration, diloco, rank) -> None:
    path = _rank_path(path, rank)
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


def _sample_ids(
    configuration,
    *,
    images_seen: int,
    rank: int,
    island_id: int,
    island_count: int,
    output: torch.Tensor,
) -> None:
    physical = int(configuration["training"]["physical_microbatch"])
    first = images_seen + rank * physical
    torch.arange(physical, out=output)
    output.add_(first).mul_(island_count).add_(
        int(configuration["training"]["sample_key_start"]) + island_id
    )


def _stage_source(
    data_module,
    configuration,
    *,
    images_seen: int,
    scale_count: int,
    rank: int,
    island_id: int,
    island_count: int,
):
    physical = int(configuration["training"]["physical_microbatch"])
    staged = data_module.acquire_coefficient_program(physical)
    while staged is None:
        staged = data_module.acquire_coefficient_program(physical)
    _sample_ids(
        configuration,
        images_seen=images_seen,
        rank=rank,
        island_id=island_id,
        island_count=island_count,
        output=staged.sample_ids,
    )
    data_module.stage_coefficient_program(staged, scale_count)
    return images_seen, scale_count, staged


def _retire_source(data_module, staged):
    coefficients = data_module.retire_coefficient_program(staged)
    while coefficients is None:
        coefficients = data_module.retire_coefficient_program(staged)
    return coefficients


def _document_scale_counts(scale_document_offsets: torch.Tensor) -> torch.Tensor:
    return scale_document_offsets.diff(dim=1).transpose(0, 1)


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
    torch.set_num_threads(int(runtime["intraop_threads_by_local_rank"][local_rank]))
    random.seed(int(runtime["python_seed"]) + rank)
    torch.manual_seed(int(runtime["torch_seed"]))
    torch.cuda.manual_seed(int(runtime["cuda_seed"]))
    torch.backends.cuda.matmul.allow_tf32 = bool(runtime["allow_tf32"])
    torch.set_float32_matmul_precision(str(runtime["float32_matmul_precision"]))

    model_values = configuration["model"]
    dtype = DTYPES[str(model_values["dtype"])]
    model = cast(
        SparseMultiLODContinuousSpectralImageTokenizer,
        build_codec(model_values, (48, 144), device=device, dtype=dtype),
    ).to(device).train()
    data_module = open_sparse_multilod_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=configuration["data"],
        device=device,
    )
    training = configuration["training"]
    torch.autograd.set_detect_anomaly(
        bool(training.get("detect_anomaly", False)), check_nan=True
    )
    if bool(training.get("detect_anomaly", False)):
        def tensor_evidence(value):
            finite = torch.isfinite(value)
            return {
                "finite": float(finite.to(torch.float32).mean().cpu()),
                "absolute_maximum": float(
                    torch.nan_to_num(
                        value.float(), nan=0.0, posinf=0.0, neginf=0.0
                    ).abs().amax().cpu()
                ),
                "row_variance_minimum": float(
                    value.float().var(dim=-1, unbiased=False).amin().cpu()
                ),
                "row_variance_maximum": float(
                    value.float().var(dim=-1, unbiased=False).amax().cpu()
                ),
            }

        def report_backward(name):
            def report(_module, inputs, outputs):
                evidence = {}
                for side, values in (("input", inputs), ("output", outputs)):
                    for index, value in enumerate(values):
                        if isinstance(value, torch.Tensor):
                            finite = torch.isfinite(value)
                            evidence[f"{side}_{index}_finite"] = float(
                                finite.to(torch.float32).mean().cpu()
                            )
                            evidence[f"{side}_{index}_absolute_maximum"] = float(
                                torch.nan_to_num(
                                    value.float(),
                                    nan=0.0,
                                    posinf=0.0,
                                    neginf=0.0,
                                ).abs().amax().cpu()
                            )
                print(f"SPARSE_BACKWARD_EVIDENCE {name} {evidence}")
            return report

        def report_forward(name):
            def report(_module, inputs, output):
                print(
                    f"SPARSE_FORWARD_EVIDENCE {name} "
                    f"input={tensor_evidence(inputs[0])} "
                    f"output={tensor_evidence(output)}"
                )
            return report

        for role, estimator in (
            ("a", model.a_epsilon_ztc_estimator),
            ("b", model.b_epsilon_ztc_estimator),
        ):
            rvq = estimator.rvq
            rvq.document_output_norm.register_full_backward_hook(
                report_backward(f"{role}.document_output_norm")
            )
            rvq.document_projection.register_full_backward_hook(
                report_backward(f"{role}.document_projection")
            )
            rvq.document_input_norm.register_full_backward_hook(
                report_backward(f"{role}.document_input_norm")
            )
            rvq.document_input_norm.register_forward_hook(
                report_forward(f"{role}.document_input_norm")
            )
            rvq.document_source_projection.register_forward_hook(
                report_forward(f"{role}.document_source_projection")
            )
            rvq.position_output_norm.register_forward_hook(
                report_forward(f"{role}.position_output_norm")
            )
    policy = training["policy_sampling"]
    physical = int(training["physical_microbatch"])
    curriculum = ScaleSupportCurriculum.from_configuration(
        training["resolution_curriculum"]
    )
    category_count = EPSILON_ZTC_MASK_CATEGORY_COUNT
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
        "a_route_perplexity_ema": float(category_count),
        "b_route_perplexity_ema": float(category_count),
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
        model.load_state_dict(checkpoint["model_state"], strict=True)
        state = dict(checkpoint["training_state"])
        curriculum = ScaleSupportCurriculum.from_configuration(
            training["resolution_curriculum"],
            state=state["resolution_curriculum"],
        )

    island_id = 0 if deployment is None else int(deployment["island_id"])
    island_count = 1 if deployment is None else int(deployment["island_count"])
    if checkpoint is None:
        initial = _stage_source(
            data_module,
            configuration,
            images_seen=0,
            scale_count=curriculum.active_scale_count,
            rank=rank,
            island_id=0,
            island_count=1,
        )
        coefficients = _retire_source(data_module, initial[2])
        initial_slot = initial[2].slot_index
        initial_capacity = (
            coefficients.values.shape[0],
            coefficients.document_scale_counts.shape[0],
            coefficients.ground_truth_scale_squared_sums.shape[1],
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
        counts = corpus.successor_mask_counts
        epsilon_statistics = torch.stack((
            corpus.log_relative_epsilon.float().sum(),
            corpus.log_relative_epsilon.new_tensor(
                corpus.log_relative_epsilon.numel(), dtype=torch.float32
            ),
        ))
        if world_size > 1:
            distributed.all_reduce(counts)
            distributed.all_reduce(epsilon_statistics)
        model.initialize_route_estimators_from_mask_counts_(
            counts,
            epsilon_statistics[0] / epsilon_statistics[1].clamp_min(1.0),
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

    telemetry_path = _rank_path(ROOT / str(configuration["telemetry"]["path"]), rank)
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    telemetry = telemetry_path.open(
        "a" if checkpoint is not None else "w", encoding="utf-8"
    )
    model_workspace = None
    loss_workspace = None
    model_capacity = (0, 0, 0)
    policy_arena = allocate_sparse_policy_operand_arena(
        next(model.parameters()), document_capacity=physical
    )
    overflow_observation = _RouteOverflowObservation(device)
    pending_control = deque()
    latest_curriculum = None
    finite_since_report = torch.ones((), dtype=torch.int32, device=device)
    expiration_status = torch.zeros((), dtype=torch.int32, device=device)
    report_started = torch.cuda.Event(enable_timing=True)
    report_started.record()
    phase_trace = _CudaPhaseTrace()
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

    def apply_control(observation, payload, *, wait: bool) -> bool:
        nonlocal latest_curriculum
        values = observation.collect(wait=wait)
        if values is None:
            return False
        ema_weight = float(training["perplexity_ema_new_weight"])
        state["a_route_perplexity_ema"] = (
            (1.0 - ema_weight) * float(state["a_route_perplexity_ema"])
            + ema_weight * values["a_route_perplexity"][0]
        )
        state["b_route_perplexity_ema"] = (
            (1.0 - ema_weight) * float(state["b_route_perplexity_ema"])
            + ema_weight * values["b_route_perplexity"][0]
        )
        documents = payload["documents"]
        scales = payload["scales"]
        if scales != curriculum.active_scale_count:
            latest_curriculum = {
                "stale_observation_scale_count": scales,
                "active_scale_count": curriculum.active_scale_count,
                "admitted_next_scale": False,
            }
            return True

        a_observations = int(values["a_estimator_documents"][0])
        b_observations = int(values["b_estimator_documents"][0])
        if a_observations == 0 or b_observations == 0:
            latest_curriculum = {
                "active_scale_count": curriculum.active_scale_count,
                "a_estimator_authored_documents": a_observations,
                "b_estimator_authored_documents": b_observations,
                "admitted_next_scale": False,
                "reason": "awaiting estimator-authored A and B routes",
            }
            return True

        def matrix(name):
            flat = values[name]
            return tuple(
                tuple(int(flat[document * scales + scale]) for scale in range(scales))
                for document in range(documents)
            )

        latest_curriculum = curriculum.observe_sparse_multilod(
            document_scale_a_ground_truth_rows=matrix(
                "a_ground_truth_rows"
            ),
            document_scale_a_capacities=matrix("a_ground_truth_capacities"),
            document_scale_a_sampled_rows=matrix("a_sampled_rows"),
            document_scale_b_ground_truth_rows=matrix(
                "b_ground_truth_rows"
            ),
            document_scale_b_capacities=matrix("b_ground_truth_capacities"),
            document_scale_b_sampled_rows=matrix("b_sampled_rows"),
            public_route_tokens_per_document=tuple(
                int(value) for value in values["public_route_tokens"]
            ),
            semantic_metadata_tokens_per_document=tuple(
                int(value) for value in values["metadata_tokens"]
            ),
            geometry_words_per_document=tuple(
                int(value) for value in values["geometry_words"]
            ),
            a_observation_count=a_observations,
            b_observation_count=b_observations,
        )
        state["resolution_curriculum"] = curriculum.state_dict()
        return True

    current = _stage_source(
        data_module,
        configuration,
        images_seen=int(state["images_seen"]),
        scale_count=curriculum.active_scale_count,
        rank=rank,
        island_id=island_id,
        island_count=island_count,
    )
    while True:
        phase_trace.begin()
        while pending_control and apply_control(
            pending_control[0][0], pending_control[0][1], wait=False
        ):
            pending_control.popleft()
        expected = (int(state["images_seen"]), curriculum.active_scale_count)
        if current[:2] != expected:
            _retire_source(data_module, current[2])
            data_module.release_coefficient_program(
                current[2], torch.cuda.current_stream(device)
            )
            current = _stage_source(
                data_module,
                configuration,
                images_seen=expected[0],
                scale_count=expected[1],
                rank=rank,
                island_id=island_id,
                island_count=island_count,
            )
        coefficients = _retire_source(data_module, current[2])
        following = _stage_source(
            data_module,
            configuration,
            images_seen=int(state["images_seen"]) + image_stride,
            scale_count=curriculum.active_scale_count,
            rank=rank,
            island_id=island_id,
            island_count=island_count,
        )
        phase_trace.end("source_pipeline")
        documents = coefficients.document_scale_counts.shape[0]
        scales = coefficients.ground_truth_scale_squared_sums.shape[1]
        rows = coefficients.values.shape[0]
        slot_index = current[2].slot_index
        required_token_capacity = (rows, documents, scales)
        if any(
            required > available
            for required, available in zip(
                required_token_capacity, token_capacities[slot_index], strict=True
            )
        ):
            token_workspaces[slot_index] = allocate_sparse_coefficient_token_workspace(
                coefficients.values,
                row_capacity=rows,
                document_capacity=documents,
                scale_capacity=scales,
                metadata_descriptor_width=metadata_descriptor_width,
            )
            token_capacities[slot_index] = required_token_capacity
        prepared = data_module.prepare_ground_truth_batch(
            coefficients, token_workspaces[slot_index]
        )
        required_model_capacity = (rows, documents, scales)
        if any(
            required > available
            for required, available in zip(
                required_model_capacity, model_capacity, strict=True
            )
        ):
            model_capacity = tuple(
                max(required, max(1, available) * 2)
                for required, available in zip(
                    required_model_capacity, model_capacity, strict=True
                )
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
                leakage_scale_weights=tuple(
                    float(value)
                    for value in configuration["loss"][
                        "inactive_leakage_scale_weights"
                    ]
                ),
                prediction_dtype=dtype,
            )
        phase_trace.end("batch_preparation")
        a_probability = estimator_probability_from_perplexity(
            float(state["a_route_perplexity_ema"])
        )
        b_probability = estimator_probability_from_perplexity(
            float(state["b_route_perplexity_ema"])
        )
        fill_sparse_policy_operand_arena(
            policy_arena,
            document_count=documents,
            a_estimator_probability=a_probability,
            b_estimator_probability=b_probability,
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

        model_attempts = 0
        while True:
            model_attempts += 1
            model_forward = model(
                prepared,
                workspace=model_workspace,
                a_estimator_selections=policy_arena.a_estimator_selections,
                b_estimator_selections=policy_arena.b_estimator_selections,
            )
            if bool(training.get("detect_anomaly", False)):
                for role, rvq_workspace in (
                    ("a", model_workspace.a_rvq),
                    ("b", model_workspace.b_rvq),
                ):
                    live_rows = int(
                        rvq_workspace.document_offsets[-1].cpu()
                    )
                    print(
                        f"SPARSE_RVQ_WORKSPACE_EVIDENCE {role} "
                        f"source={tensor_evidence(rvq_workspace.source_vectors[:live_rows])} "
                        f"features={tensor_evidence(rvq_workspace.position_features[:live_rows])} "
                        f"moments={tensor_evidence(rvq_workspace.document_moment_sums)} "
                        f"document_id_minimum={int(rvq_workspace.document_ids[:live_rows].amin().cpu())} "
                        f"document_id_maximum={int(rvq_workspace.document_ids[:live_rows].amax().cpu())}"
                    )
            phase_trace.end("model_forward")
            overflow_observation.publish(
                model_forward,
                synchronize_ranks=world_size > 1 and not diloco_enabled,
            )
            phase_trace.end("route_status_publication")
            losses = sparse_multilod_losses(
                model_forward,
                prepared,
                configuration=configuration["loss"],
                workspace=loss_workspace,
                a_route_weight=float(policy["a_loss_weight"]),
                b_route_weight=float(policy["b_loss_weight"]),
                route_rvq_weight=float(policy["rvq_fit_weight"]),
                metadata_rvq_weight=model.config.metadata_rvq_fit_loss_weight,
                accumulation_dtype=DTYPES[
                    str(configuration["loss"]["accumulation_dtype"])
                ],
            )
            phase_trace.end("loss")
            overflow, required_rows = overflow_observation.collect()
            phase_trace.end("capacity_observation")
            if not overflow:
                break
            if required_rows > model_capacity[0]:
                model_capacity = (
                    max(required_rows, model_capacity[0] * 2),
                    model_capacity[1],
                    model_capacity[2],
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
                    leakage_scale_weights=tuple(
                        float(value)
                        for value in configuration["loss"][
                            "inactive_leakage_scale_weights"
                        ]
                    ),
                    prediction_dtype=dtype,
                )

        field_numerics = {
            "a_field_context_finite_by_row": torch.isfinite(
                model_forward.auxiliary_states.a_estimate.contextual_states
            ).sum(dim=1),
            "b_field_context_finite_by_row": torch.isfinite(
                model_forward.auxiliary_states.b_estimate.contextual_states
            ).sum(dim=1),
            "a_field_context_finite_by_column": torch.isfinite(
                model_forward.auxiliary_states.a_estimate.contextual_states
            ).sum(dim=0),
            "b_field_context_finite_by_column": torch.isfinite(
                model_forward.auxiliary_states.b_estimate.contextual_states
            ).sum(dim=0),
        }
        control_step = (int(state["steps"]) + 1) % control_interval == 0
        report_step = (int(state["steps"]) + 1) % telemetry_interval == 0

        synchronizer.zero()
        synchronizer.begin_microbatch(final=True)
        anomaly_context = (
            torch.autograd.detect_anomaly(check_nan=True)
            if bool(training.get("detect_anomaly", False))
            else nullcontext()
        )
        with anomaly_context:
            losses.total.backward()
        synchronizer.accumulate()
        synchronizer.finish()
        phase_trace.end("backward_and_gradient_reduction")

        gradient_norm, finite = synchronizer.norm_and_finiteness()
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
        finite_value = finite.to(torch.int32)
        if world_size > 1 and not diloco_enabled:
            distributed.all_reduce(finite_value, op=distributed.ReduceOp.MIN)
        finite_since_report.mul_(finite_value)
        learning_rate = _learning_rate(
            optimizer, configuration, int(state["optimizer_updates"])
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
            ground_truth_counts = _document_scale_counts(
                coefficients.scale_document_offsets
            )
            a_counts = _document_scale_counts(
                model_forward.a_route.scale_document_offsets
            )
            b_counts = _document_scale_counts(
                model_forward.b_route.scale_document_offsets
            )
            a_authored = policy_arena.a_estimator_selections[
                :documents
            ].to(torch.int64)
            b_authored = policy_arena.b_estimator_selections[
                :documents
            ].to(torch.int64)
            a_authored_scales = a_authored[:, None]
            b_authored_scales = b_authored[:, None]
            route_tokens_by_document = (
                model_forward.encoding.tree_route_code
                .token_document_offsets.diff()
            )
            metadata_tokens_by_document = (
                model_forward.encoding.metadata_document_offsets.diff()
            )
            control_values = {
                "a_route_perplexity": losses.a_route_perplexity.detach(),
                "b_route_perplexity": losses.b_route_perplexity.detach(),
                "a_estimator_documents": a_authored.sum().reshape(1),
                "b_estimator_documents": b_authored.sum().reshape(1),
                "a_ground_truth_rows": (
                    ground_truth_counts * a_authored_scales
                ).sum(0, keepdim=True),
                "a_ground_truth_capacities": (
                    coefficients.scale_capacities * a_authored_scales
                ).sum(0, keepdim=True),
                "b_ground_truth_rows": (
                    ground_truth_counts * b_authored_scales
                ).sum(0, keepdim=True),
                "b_ground_truth_capacities": (
                    coefficients.scale_capacities * b_authored_scales
                ).sum(0, keepdim=True),
                "a_sampled_rows": (
                    a_counts * a_authored_scales
                ).sum(0, keepdim=True),
                "b_sampled_rows": (
                    b_counts * b_authored_scales
                ).sum(0, keepdim=True),
                "public_route_tokens": (
                    route_tokens_by_document * b_authored
                ).sum().reshape(1),
                "metadata_tokens": (
                    metadata_tokens_by_document * b_authored
                ).sum().reshape(1),
                "geometry_words": (
                    b_authored.sum()
                    * model_forward.encoding.geometry_word_count
                    // max(documents, 1)
                ).reshape(1),
            }
            control_world_size = (
                world_size if world_size > 1 and not diloco_enabled else 1
            )
            if control_world_size > 1:
                for value in control_values.values():
                    distributed.all_reduce(value)
                control_values["a_route_perplexity"].div_(control_world_size)
                control_values["b_route_perplexity"].div_(control_world_size)
            pending_control.append((
                _AsynchronousObservation(control_values),
                {
                    "documents": 1,
                    "scales": scales,
                },
            ))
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
            values = transfer_tensors({
                "total_loss": losses.total,
                "coefficient_loss": losses.coefficient,
                "a_route_nll": losses.a_route_nll,
                "b_route_nll": losses.b_route_nll,
                "a_route_accuracy": losses.a_route_accuracy,
                "b_route_accuracy": losses.b_route_accuracy,
                "a_route_perplexity": losses.a_route_perplexity,
                "b_route_perplexity": losses.b_route_perplexity,
                "metadata_rvq_fit": losses.metadata_rvq_fit,
                "route_rvq_fit": losses.route_rvq_fit,
                "a_route_field_fit": model_forward.encoding.a_route_field_fit_loss,
                "a_route_latent_fit": model_forward.encoding.a_route_latent_fit_loss,
                "b_route_field_fit": model_forward.encoding.b_route_field_fit_loss,
                "b_route_latent_fit": model_forward.encoding.b_route_latent_fit_loss,
                "a_estimator_state_finite": torch.isfinite(
                    model_forward.auxiliary_states.a_estimator_states
                ).float().mean(),
                "b_estimator_state_finite": torch.isfinite(
                    model_forward.auxiliary_states.b_estimator_states
                ).float().mean(),
                "a_estimator_state_absolute_maximum": model_forward.auxiliary_states.a_estimator_states.float().abs().amax(),
                "b_estimator_state_absolute_maximum": model_forward.auxiliary_states.b_estimator_states.float().abs().amax(),
                "a_estimator_header_state_finite": torch.isfinite(
                    model_forward.auxiliary_states.a_estimator_header_states
                ).float().mean(),
                "b_estimator_header_state_finite": torch.isfinite(
                    model_forward.auxiliary_states.b_estimator_header_states
                ).float().mean(),
                "a_estimator_header_state_absolute_maximum": model_forward.auxiliary_states.a_estimator_header_states.float().abs().amax(),
                "b_estimator_header_state_absolute_maximum": model_forward.auxiliary_states.b_estimator_header_states.float().abs().amax(),
                "a_estimator_packed_state_finite": torch.isfinite(
                    model_forward.auxiliary_states.a_estimator_packed_states
                ).float().mean(),
                "b_estimator_packed_state_finite": torch.isfinite(
                    model_forward.auxiliary_states.b_estimator_packed_states
                ).float().mean(),
                "decoded_coefficient_finite": torch.isfinite(
                    model_forward.decoding.values
                ).float().mean(),
                "decoded_coefficient_absolute_maximum": model_forward.decoding.values.float().abs().amax(),
                "target_coefficient_absolute_maximum": prepared.ground_truth_coefficients.values.float().abs().amax(),
                "decoded_input_scale_minimum": model_forward.decoding.input_scales.float().amin(),
                "decoded_input_scale_maximum": model_forward.decoding.input_scales.float().amax(),
                "coefficient_prediction_gradient_finite": torch.isfinite(
                    loss_workspace.coefficient.prediction_gradient
                ).float().mean(),
                "coefficient_prediction_gradient_absolute_maximum": loss_workspace.coefficient.prediction_gradient.float().abs().amax(),
                "a_pre_rvq_context_finite": model_forward.auxiliary_states.a_estimate.pre_rvq_context_finite_fraction,
                "b_pre_rvq_context_finite": model_forward.auxiliary_states.b_estimate.pre_rvq_context_finite_fraction,
                "a_pre_rvq_field_finite": model_forward.auxiliary_states.a_estimate.pre_rvq_field_finite_fraction,
                "b_pre_rvq_field_finite": model_forward.auxiliary_states.b_estimate.pre_rvq_field_finite_fraction,
                "a_field_location_finite": torch.isfinite(
                    model_forward.auxiliary_states.a_estimate.field.log_critical_epsilon
                ).float().mean(),
                "a_field_precision_finite": torch.isfinite(
                    model_forward.auxiliary_states.a_estimate.field.precision
                ).float().mean(),
                "b_field_location_finite": torch.isfinite(
                    model_forward.auxiliary_states.b_estimate.field.log_critical_epsilon
                ).float().mean(),
                "b_field_precision_finite": torch.isfinite(
                    model_forward.auxiliary_states.b_estimate.field.precision
                ).float().mean(),
                "a_field_context_finite": torch.isfinite(
                    model_forward.auxiliary_states.a_estimate.contextual_states
                ).float().mean(),
                "b_field_context_finite": torch.isfinite(
                    model_forward.auxiliary_states.b_estimate.contextual_states
                ).float().mean(),
                **field_numerics,
                "a_selected_fraction": policy_arena.a_estimator_selections[:documents].float().mean(),
                "b_selected_fraction": policy_arena.b_estimator_selections[:documents].float().mean(),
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
            })
            report_seconds = report_started.elapsed_time(report_finished) / 1000.0
            phase_seconds = phase_trace.collect()
            while pending_control and apply_control(
                pending_control[0][0], pending_control[0][1], wait=False
            ):
                pending_control.popleft()

            def scalar(name):
                return values[name][0]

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

            telemetry.write(json.dumps({
                "phase": "training",
                "step": state["steps"],
                "optimizer_updates": state["optimizer_updates"],
                "images_seen": state["images_seen"],
                "local_images_seen": state["local_images_seen"],
                "training_seconds": state["training_seconds"],
                "images_per_second": report_images / report_seconds,
                "phase_seconds": phase_seconds,
                "model_calls_this_update": model_attempts,
                "capacity_replays_this_update": model_attempts - 1,
                "optimizer_update_applied": bool(scalar("finite_update")),
                "model_call_documents": physical,
                "active_scale_count": curriculum.active_scale_count,
                "workspace_row_capacity": model_capacity[0],
                "learning_rate": learning_rate,
                "total_loss": scalar("total_loss"),
                "coefficient_loss": scalar("coefficient_loss"),
                "a_route_nll": scalar("a_route_nll"),
                "b_route_nll": scalar("b_route_nll"),
                "a_route_accuracy": scalar("a_route_accuracy"),
                "b_route_accuracy": scalar("b_route_accuracy"),
                "a_route_perplexity": scalar("a_route_perplexity"),
                "b_route_perplexity": scalar("b_route_perplexity"),
                "a_route_perplexity_ema": state["a_route_perplexity_ema"],
                "b_route_perplexity_ema": state["b_route_perplexity_ema"],
                "a_estimator_probability": a_probability,
                "b_estimator_probability": b_probability,
                "a_estimator_selection_fraction": scalar("a_selected_fraction"),
                "b_estimator_selection_fraction": scalar("b_selected_fraction"),
                "metadata_rvq_fit_loss": scalar("metadata_rvq_fit"),
                "epsilon_ztc_field_rvq_fit_loss": scalar("route_rvq_fit"),
                "a_epsilon_ztc_field_fit_loss": scalar("a_route_field_fit"),
                "a_epsilon_ztc_latent_fit_loss": scalar("a_route_latent_fit"),
                "b_epsilon_ztc_field_fit_loss": scalar("b_route_field_fit"),
                "b_epsilon_ztc_latent_fit_loss": scalar("b_route_latent_fit"),
                "a_estimator_state_finite_fraction": scalar(
                    "a_estimator_state_finite"
                ),
                "b_estimator_state_finite_fraction": scalar(
                    "b_estimator_state_finite"
                ),
                "a_estimator_state_absolute_maximum": scalar(
                    "a_estimator_state_absolute_maximum"
                ),
                "b_estimator_state_absolute_maximum": scalar(
                    "b_estimator_state_absolute_maximum"
                ),
                "a_estimator_header_state_finite_fraction": scalar(
                    "a_estimator_header_state_finite"
                ),
                "b_estimator_header_state_finite_fraction": scalar(
                    "b_estimator_header_state_finite"
                ),
                "a_estimator_header_state_absolute_maximum": scalar(
                    "a_estimator_header_state_absolute_maximum"
                ),
                "b_estimator_header_state_absolute_maximum": scalar(
                    "b_estimator_header_state_absolute_maximum"
                ),
                "a_estimator_packed_state_finite_fraction": scalar(
                    "a_estimator_packed_state_finite"
                ),
                "b_estimator_packed_state_finite_fraction": scalar(
                    "b_estimator_packed_state_finite"
                ),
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
                "decoded_coefficient_finite_fraction": scalar(
                    "decoded_coefficient_finite"
                ),
                "decoded_coefficient_absolute_maximum": scalar(
                    "decoded_coefficient_absolute_maximum"
                ),
                "target_coefficient_absolute_maximum": scalar(
                    "target_coefficient_absolute_maximum"
                ),
                "decoded_input_scale_minimum": scalar(
                    "decoded_input_scale_minimum"
                ),
                "decoded_input_scale_maximum": scalar(
                    "decoded_input_scale_maximum"
                ),
                "coefficient_prediction_gradient_finite_fraction": scalar(
                    "coefficient_prediction_gradient_finite"
                ),
                "coefficient_prediction_gradient_absolute_maximum": scalar(
                    "coefficient_prediction_gradient_absolute_maximum"
                ),
                "a_field_location_finite_fraction": scalar(
                    "a_field_location_finite"
                ),
                "a_field_precision_finite_fraction": scalar(
                    "a_field_precision_finite"
                ),
                "b_field_location_finite_fraction": scalar(
                    "b_field_location_finite"
                ),
                "b_field_precision_finite_fraction": scalar(
                    "b_field_precision_finite"
                ),
                "a_field_context_finite_fraction": scalar(
                    "a_field_context_finite"
                ),
                "b_field_context_finite_fraction": scalar(
                    "b_field_context_finite"
                ),
                "a_field_context_finite_dimensions_by_row": values[
                    "a_field_context_finite_by_row"
                ],
                "b_field_context_finite_dimensions_by_row": values[
                    "b_field_context_finite_by_row"
                ],
                "a_field_context_finite_rows_by_dimension": values[
                    "a_field_context_finite_by_column"
                ],
                "b_field_context_finite_rows_by_dimension": values[
                    "b_field_context_finite_by_column"
                ],
                "ground_truth_sparse_rows": int(scalar("ground_truth_rows")),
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
                "finite_since_report": bool(scalar("finite_since_report")),
                "curriculum": latest_curriculum,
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

        data_module.release_coefficient_program(
            current[2], torch.cuda.current_stream(device)
        )
        current = following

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
            while pending_control:
                observation, payload = pending_control.popleft()
                apply_control(observation, payload, wait=True)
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

    _retire_source(data_module, current[2])
    data_module.release_coefficient_program(
        current[2], torch.cuda.current_stream(device)
    )
    while pending_control:
        observation, payload = pending_control.popleft()
        apply_control(observation, payload, wait=True)
    state["resolution_curriculum"] = curriculum.state_dict()
    if diloco is not None:
        diloco.finish(
            step_end=int(state["optimizer_updates"]),
            example_end=int(state["local_images_seen"]),
        )
    final_path = _checkpoint_path(configuration, "final.pt")
    _save(final_path, model, optimizer, state, configuration, diloco, rank)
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
    print(train(
        arguments.configuration,
        resume_path=arguments.resume,
        deployment_path=arguments.diloco_deployment,
        island_name=arguments.island_name,
    ))


if __name__ == "__main__":
    main()
