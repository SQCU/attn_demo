"""Distributed coefficient-native training for continuous Morton-causal SIT."""

from argparse import ArgumentParser
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta
import hashlib
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as distributed
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.critical_batch import (  # noqa: E402
    CriticalBatchConfig,
    DeviceObservationBuffer,
    GradientCoordinateSketch,
    OnlineCriticalBatchEstimator,
    gradient_pair_statistics,
)
from codec.distributed_gradients import FlatGradientSynchronizer  # noqa: E402
from codec.diloco import DiLoCoIsland  # noqa: E402
from codec.gradient_geometry import gradient_geometry_report  # noqa: E402
from codec.master_adamw import FP32MasterAdamW  # noqa: E402
from codec.sit_continuous_experiment import (  # noqa: E402
    CHECKPOINT_FORMAT,
    DTYPES,
    build_codec,
    load_configuration,
)
from codec.sit_continuous_configuration import scale_token_counts  # noqa: E402
from src.data import (  # noqa: E402
    SpectralAutoencodingDataModule,
    open_spectral_autoencoding_data_module,
    prepare_spectral_metadata_token_input,
    spectral_metadata_rvq_rows,
    spectral_reconstruction_losses,
)


def _compiler_counters() -> dict[str, dict[str, int]]:
    """Read Dynamo telemetry without resetting compiled DNN code caches."""

    return {
        str(group): {
            str(name): int(value)
            for name, value in values.items()
            if int(value) != 0
        }
        for group, values in torch._dynamo.utils.counters.items()
        if any(int(value) != 0 for value in values.values())
    }


def _compiler_counter_delta(
    before: dict[str, dict[str, int]],
    after: dict[str, dict[str, int]],
) -> dict[str, dict[str, int]]:
    groups = set(before) | set(after)
    result = {}
    for group in groups:
        names = set(before.get(group, {})) | set(after.get(group, {}))
        changed = {
            name: after.get(group, {}).get(name, 0)
            - before.get(group, {}).get(name, 0)
            for name in names
            if after.get(group, {}).get(name, 0)
            != before.get(group, {}).get(name, 0)
        }
        if changed:
            result[group] = changed
    return result


def _compile_model_scopes(model, configuration: dict[str, object]) -> None:
    """Compile only repeated DNN blocks, never data or trainer control flow."""

    compiler = configuration.get("compiler")
    if compiler is None or not bool(compiler["enabled"]):
        return
    arguments = {
        "backend": str(compiler["backend"]),
        "options": dict(compiler["options"]),
        "fullgraph": bool(compiler["fullgraph"]),
        "dynamic": bool(compiler["dynamic"]),
    }
    for backbone in (
        model.encoder.backbone,
        model.decoder.backbone,
    ):
        for layer in backbone.layers:
            layer.compile(**arguments)


def _diloco_deployment(
    path: Path | None,
    island_name: str | None,
) -> dict[str, object] | None:
    if path is None:
        return None
    deployment = json.loads(path.expanduser().resolve().read_text())
    return dict(deployment["islands"][island_name])


def _digest(configuration: dict[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(
            configuration,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def _distributed_context(configuration: dict[str, object]):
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
    return rank, world_size, device


def _barrier(world_size: int) -> None:
    if world_size > 1:
        distributed.barrier()


def _critical_configuration(configuration: dict[str, object]):
    values = configuration["critical_batch"]
    return CriticalBatchConfig(
        rate_bins=1,
        sketch_coordinates=int(values["sketch_coordinates"]),
        sketch_seed=int(values["sketch_seed"]),
        device_update_interval=int(values["device_update_interval"]),
        ema_new_weight=float(values["ema_new_weight"]),
        minimum_effective_observations=float(
            values["minimum_effective_observations"]
        ),
        minimum_signal_reliability=float(
            values["minimum_signal_reliability"]
        ),
        target_ratio=float(values["target_ratio"]),
        initial_effective_batch=int(values["initial_effective_batch"]),
        minimum_effective_batch=int(values["minimum_effective_batch"]),
        maximum_effective_batch=int(values["maximum_effective_batch"]),
        maximum_target_change_factor=float(
            values["maximum_target_change_factor"]
        ),
    )


def _sample_keys(
    configuration: dict[str, object],
    *,
    images_seen: int,
    microbatch_index: int,
    rank: int,
    world_size: int,
    island_id: int = 0,
    island_count: int = 1,
) -> tuple[int, ...]:
    training = configuration["training"]
    physical = int(training["physical_microbatch"])
    first = images_seen + (
        microbatch_index * world_size + rank
    ) * physical
    return tuple(
        int(training["sample_key_start"])
        + (first + lane) * island_count
        + island_id
        for lane in range(physical)
    )


class _SpectralPrefetchQueue:
    """Prepare independent packed coefficient calls on concurrent CUDA streams."""

    def __init__(
        self,
        data_module: SpectralAutoencodingDataModule,
        *,
        device: torch.device,
        depth: int,
    ) -> None:
        self.data_module = data_module
        self.device = device
        self.streams = tuple(
            torch.cuda.Stream(device=device) for _ in range(depth)
        )
        self.executor = ThreadPoolExecutor(
            max_workers=depth,
            thread_name_prefix="sit-haar-prefetch",
        )
        self.futures: deque[Future] = deque()
        self.submissions = 0

    def submit(self, keys: tuple[int, ...]) -> None:
        stream = self.streams[self.submissions % len(self.streams)]
        self.futures.append(
            self.executor.submit(self._prepare, keys, stream)
        )
        self.submissions += 1

    def _prepare(self, keys: tuple[int, ...], stream: torch.cuda.Stream):
        torch.cuda.set_device(self.device)
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            started.record()
            task = self.data_module.prepare(keys)
            finished.record()
        return (task, keys), started, finished

    def receive(self):
        batch, started, finished = self.futures.popleft().result()
        consumer = torch.cuda.current_stream(self.device)
        consumer.wait_event(finished)
        task, _ = batch
        task.target.bricks.record_stream(consumer)
        task.target.document_offsets.record_stream(consumer)
        for values in task.target_scale_values:
            values.record_stream(consumer)
        for values in task.model_input.scale_values:
            values.record_stream(consumer)
        framing = task.model_input.framing
        framing.document_offsets.record_stream(consumer)
        framing.positions.record_stream(consumer)
        for offsets in framing.scale_document_offsets:
            offsets.record_stream(consumer)
        for counts in framing.scale_valid_coefficients:
            counts.record_stream(consumer)
        for validity in framing.scale_validity:
            validity.record_stream(consumer)
        for indices in framing.scale_sequence_indices:
            indices.record_stream(consumer)
        task.metadata_rows.values.record_stream(consumer)
        task.metadata_rows.row_offsets.record_stream(consumer)
        task.metadata_rows.document_row_offsets.record_stream(consumer)
        return batch, (started, finished)

    def close(self) -> None:
        self.executor.shutdown(wait=True)


def _learning_rate(
    optimizer: FP32MasterAdamW,
    configuration: dict[str, object],
    update: int,
) -> float:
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


def _checkpoint_path(
    configuration: dict[str, object],
    kind: str,
    step: int,
) -> Path:
    values = configuration["checkpoint"]
    directory = ROOT / str(values["directory"])
    name = (
        str(values["step_filename_pattern"]).format(step=step)
        if kind == "periodic"
        else str(values[f"{kind}_filename"])
    )
    return directory / name


def _save(
    path: Path,
    *,
    model,
    optimizer,
    estimator,
    state,
    configuration,
    patch_dimensions,
    role: str,
    rank: int,
    world_size: int,
    diloco: DiLoCoIsland | None = None,
    resume_capable: bool = True,
) -> None:
    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.pending-{os.getpid()}")
        payload = {
            "format": CHECKPOINT_FORMAT,
            "checkpoint_role": role,
            "resume_capable": resume_capable,
            "configuration": configuration,
            "configuration_sha256": _digest(configuration),
            "patch_dimensions": patch_dimensions,
            "model_state": model.state_dict(),
            "critical_batch_state": estimator.state_dict(),
            "training_state": dict(state),
        }
        if resume_capable:
            payload["optimizer_state"] = optimizer.state_dict()
            payload["diloco_state"] = (
                None if diloco is None else diloco.state_dict()
            )
        torch.save(payload, temporary)
        os.replace(temporary, path)
    _barrier(world_size)


def train(
    configuration_path: Path,
    *,
    prepare_initial_checkpoint: bool,
    resume_path: Path | None,
    deployment_path: Path | None,
    island_name: str | None,
) -> Path:
    configuration = load_configuration(configuration_path)
    deployment = _diloco_deployment(deployment_path, island_name)
    rank, world_size, device = _distributed_context(configuration)
    diloco_configuration = configuration.get("diloco")
    diloco_enabled = (
        diloco_configuration is not None
        and bool(diloco_configuration["enabled"])
        and not prepare_initial_checkpoint
    )
    island_id = int(deployment["island_id"]) if diloco_enabled else 0
    island_count = int(deployment["island_count"]) if diloco_enabled else 1
    runtime = configuration["runtime"]
    random.seed(int(runtime["python_seed"]) + rank)
    np.random.seed(int(runtime["numpy_seed"]) + rank)
    torch.manual_seed(int(runtime["torch_seed"]))
    torch.cuda.manual_seed(int(runtime["cuda_seed"]))
    torch.backends.cuda.matmul.allow_tf32 = bool(runtime["allow_tf32"])
    torch.set_float32_matmul_precision(
        str(runtime["float32_matmul_precision"])
    )

    checkpoint = (
        torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_path is not None
        else None
    )
    model_values = configuration["model"]
    dtype = DTYPES[str(model_values["dtype"])]
    data_module = open_spectral_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=configuration["data"],
        device=device,
        model_dtype=dtype,
    )
    initial_image_offset = (
        0
        if checkpoint is None
        else int(checkpoint["training_state"]["images_seen"])
    )
    initial_keys = _sample_keys(
        configuration,
        images_seen=initial_image_offset,
        microbatch_index=0,
        rank=rank,
        world_size=world_size,
        island_id=island_id,
        island_count=island_count,
    )
    initial_task = data_module.prepare(initial_keys)
    patch_dimensions = initial_task.model_input.patch_dimensions
    model = build_codec(
        model_values,
        patch_dimensions,
        device=device,
        dtype=dtype,
    )
    critical = _critical_configuration(configuration)
    estimator = OnlineCriticalBatchEstimator(critical)
    state = {
        "steps": 0,
        "optimizer_updates": 0,
        "images_seen": 0,
        "microbatches": 0,
        "training_seconds": 0.0,
    }
    if checkpoint is not None:
        if checkpoint["configuration_sha256"] != _digest(configuration):
            raise RuntimeError("checkpoint configuration differs")
        model.load_state_dict(checkpoint["model_state"], strict=True)
    physical = int(configuration["training"]["physical_microbatch"])
    model.prepare_compiled_execution_(
        maximum_documents=physical,
    ).train()
    torch._dynamo.utils.counters.clear()
    _compile_model_scopes(model, configuration)
    optimizer = FP32MasterAdamW(
        model.parameters(),
        lr=float(configuration["optimizer"]["learning_rate"]),
        betas=(
            float(configuration["optimizer"]["beta1"]),
            float(configuration["optimizer"]["beta2"]),
        ),
        eps=float(configuration["optimizer"]["epsilon"]),
        weight_decay=float(configuration["optimizer"]["weight_decay"]),
        fused=bool(configuration["optimizer"]["fused"]),
    )
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        estimator = OnlineCriticalBatchEstimator.from_state_dict(
            checkpoint["critical_batch_state"]
        )
        state = dict(checkpoint["training_state"])
        model.refresh_low_precision_training_state_()
    diloco_parameters = nn.ParameterList(optimizer.master_parameters)
    diloco = (
        DiLoCoIsland(
            diloco_parameters,
            rank=rank,
            world_size=world_size,
            device=device,
            configuration=diloco_configuration,
            deployment=deployment,
        )
        if diloco_enabled
        else None
    )
    if (
        diloco is not None
        and checkpoint is not None
        and checkpoint.get("diloco_state") is not None
    ):
        diloco.load_state_dict(checkpoint["diloco_state"])
    initial_path = _checkpoint_path(configuration, "initial", 0)
    if prepare_initial_checkpoint:
        _save(
            initial_path,
            model=model,
            optimizer=optimizer,
            estimator=estimator,
            state=state,
            configuration=configuration,
            patch_dimensions=patch_dimensions,
            role="initial",
            rank=rank,
            world_size=world_size,
            diloco=diloco,
        )
        return initial_path

    synchronizer = FlatGradientSynchronizer(
        model.parameters(),
        world_size=world_size,
        reduction_dtype=torch.float32,
    )
    sketch = GradientCoordinateSketch(
        model.parameters(),
        coordinates=critical.sketch_coordinates,
        seed=critical.sketch_seed,
    )
    observations = DeviceObservationBuffer(critical)
    loss_configuration = configuration["loss"]
    metadata_rvq_fit_loss_weight = (
        model.config.metadata_rvq_fit_loss_weight
    )

    warmup_started = time.perf_counter()
    initial_metadata_rows = spectral_metadata_rvq_rows(
        initial_task,
        descriptor_width=model.config.metadata_rvq.descriptor_width,
    )
    initial_encoding = model.encode(
        initial_task.model_input,
        initial_metadata_rows,
    )
    initial_decoded_metadata_rows = model.decode_metadata_tokens(
        initial_encoding
    )
    initial_prepared = prepare_spectral_metadata_token_input(
        initial_encoding.content_latents,
        initial_encoding.metadata_token_ids,
        initial_encoding.metadata_document_offsets,
        initial_decoded_metadata_rows,
    )
    output = model(initial_encoding, initial_prepared)
    losses = spectral_reconstruction_losses(
        output.decoding.scale_values,
        initial_task,
        configuration=loss_configuration,
        accumulation_dtype=DTYPES[
            str(loss_configuration["accumulation_dtype"])
        ],
    )
    projection_regularization = model.projection_regularization()
    (
        losses.total.mean()
        + metadata_rvq_fit_loss_weight
        * initial_encoding.metadata_rvq_fit_loss
        + projection_regularization.total
    ).backward()
    synchronizer.zero()
    torch.cuda.synchronize(device)
    warmup_seconds = time.perf_counter() - warmup_started
    compilation_counters = _compiler_counters()
    torch._dynamo.utils.counters.clear()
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
        telemetry.write(
            json.dumps(
                {
                    "phase": "initial",
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "world_size": world_size,
                    "patch_dimensions": patch_dimensions,
                    "diagnostic_source_scale_token_counts": [
                        offsets.diff().detach().cpu().tolist()
                        for offsets in (
                            initial_task.model_input.framing.scale_document_offsets
                        )
                    ],
                    "diagnostic_source_live_sequence_rows": int(
                        initial_task.model_input.framing.document_offsets[-1]
                    ),
                    "diagnostic_source_execution_rows": int(
                        initial_task.model_input.framing.positions.shape[0]
                    ),
                    "initial_literal_metadata_token_counts": (
                        initial_encoding.metadata_document_offsets.diff()
                        .detach()
                        .cpu()
                        .tolist()
                    ),
                    "initial_literal_metadata_tokens": int(
                        initial_encoding.metadata_token_ids.numel()
                    ),
                    "initial_metadata_rvq_fit_loss": float(
                        initial_encoding.metadata_rvq_fit_loss.detach()
                    ),
                    "metadata_rvq_fit_loss_weight": (
                        metadata_rvq_fit_loss_weight
                    ),
                    "kernel_warmup_seconds": warmup_seconds,
                    "compilation": {
                        "included_in_training_seconds": False,
                        "dynamo_counters": compilation_counters,
                    },
                    "training_state": state,
                },
                sort_keys=True,
            )
            + "\n"
        )
        telemetry.flush()

    prefetch_depth = int(configuration["training"]["prefetch_depth"])
    prefetch = _SpectralPrefetchQueue(
        data_module,
        device=device,
        depth=prefetch_depth,
    )
    cached = (initial_task, initial_keys)
    next_prefetch_image_offset = (
        initial_image_offset + physical * world_size
    )
    for _ in range(prefetch_depth):
        prefetch.submit(_sample_keys(
            configuration,
            images_seen=next_prefetch_image_offset,
            microbatch_index=0,
            rank=rank,
            world_size=world_size,
            island_id=island_id,
            island_count=island_count,
        ))
        next_prefetch_image_offset += physical * world_size
    carried_seconds = float(state["training_seconds"])
    run_started = time.perf_counter()
    synchronized_training_seconds = torch.zeros(
        (),
        device=device,
        dtype=torch.float64,
    )
    maximum_seconds = float(
        configuration["training"]["maximum_training_seconds"]
    )
    checkpoint_interval = float(
        configuration["checkpoint"]["save_every_training_seconds"]
    )
    next_checkpoint = (
        math.floor(carried_seconds / checkpoint_interval) + 1
    ) * checkpoint_interval
    minimum_accumulations = int(
        configuration["training"]["minimum_accumulation_steps"]
    )
    maximum_accumulations = int(
        configuration["training"]["maximum_accumulation_steps"]
    )

    while float(state["training_seconds"]) < maximum_seconds:
        step_started = time.perf_counter()
        compiler_counters_before = _compiler_counters()
        target_batch = estimator.report(0).target_effective_batch
        target_tensor = torch.tensor(target_batch, device=device)
        if world_size > 1:
            distributed.broadcast(target_tensor, src=0)
        accumulations = min(
            maximum_accumulations,
            max(
                minimum_accumulations,
                math.ceil(
                    int(target_tensor.item())
                    / (physical * world_size)
                ),
            ),
        )
        synchronizer.zero()
        totals = None
        position_statistics = None
        first_gradient = None
        pair = None
        preparation_timings = []
        model_timings = []
        step_sample_keys = []
        metadata_rvq_fit_total = torch.zeros(
            (),
            dtype=torch.float32,
            device=device,
        )
        literal_metadata_token_total = 0

        for microbatch in range(accumulations):
            task, sample_keys = cached
            step_sample_keys.extend(sample_keys)
            model_started = torch.cuda.Event(enable_timing=True)
            model_finished = torch.cuda.Event(enable_timing=True)
            model_started.record()
            metadata_rows = spectral_metadata_rvq_rows(
                task,
                descriptor_width=model.config.metadata_rvq.descriptor_width,
            )
            encoding = model.encode(task.model_input, metadata_rows)
            decoded_metadata_rows = model.decode_metadata_tokens(encoding)
            prepared = prepare_spectral_metadata_token_input(
                encoding.content_latents,
                encoding.metadata_token_ids,
                encoding.metadata_document_offsets,
                decoded_metadata_rows,
            )
            output = model(encoding, prepared)
            losses = spectral_reconstruction_losses(
                output.decoding.scale_values,
                task,
                configuration=loss_configuration,
                accumulation_dtype=DTYPES[
                    str(loss_configuration["accumulation_dtype"])
                ],
            )
            projection_regularization = model.projection_regularization()
            (
                losses.total.mean()
                + metadata_rvq_fit_loss_weight
                * encoding.metadata_rvq_fit_loss
                + projection_regularization.total
            ).div(accumulations).backward()
            metadata_rvq_fit_total = (
                metadata_rvq_fit_total
                + encoding.metadata_rvq_fit_loss.detach().float()
            )
            literal_metadata_token_total += int(
                encoding.metadata_token_ids.numel()
            )
            synchronizer.accumulate()
            if microbatch == 0:
                first_gradient = sketch.read(synchronizer.gradients())
            elif microbatch == 1:
                pair = gradient_pair_statistics(
                    first_gradient,
                    sketch.read(synchronizer.gradients()),
                    microbatch_examples=physical,
                    gradient_multiplier=(
                        accumulations * sketch.sum_estimator_multiplier
                    ),
                )
            model_finished.record()
            cached, timing = prefetch.receive()
            prefetch.submit(_sample_keys(
                configuration,
                images_seen=next_prefetch_image_offset,
                microbatch_index=0,
                rank=rank,
                world_size=world_size,
                island_id=island_id,
                island_count=island_count,
            ))
            next_prefetch_image_offset += physical * world_size
            model_timings.append((model_started, model_finished))
            preparation_timings.append(timing)
            values = torch.stack(
                (
                    losses.total,
                    (
                        losses.fsq_nll
                        if str(loss_configuration["name"])
                        == "factorized_fsq_nll"
                        else losses.coefficient
                    ),
                )
            ).detach().float()
            totals = values if totals is None else totals + values
            if str(loss_configuration["name"]) == "factorized_fsq_nll":
                statistics = torch.stack(tuple(
                    torch.stack(
                        (
                            rows.mean(),
                            rows.square().mean().sqrt(),
                            rows.max(),
                        )
                    )
                    for rows in losses.position_nll
                )).detach().float()
                position_statistics = (
                    statistics
                    if position_statistics is None
                    else position_statistics + statistics
                )

        synchronizer.synchronize()
        gradient_norm, finite = synchronizer.norm_and_finiteness()
        finite_tensor = finite.to(torch.int32)
        if world_size > 1:
            distributed.all_reduce(
                finite_tensor,
                op=distributed.ReduceOp.MIN,
            )
        gradient_norm_value = float(gradient_norm)
        gradient_geometry = None
        geometry_configuration = configuration["telemetry"].get(
            "gradient_geometry"
        )
        geometry_steps = (
            ()
            if geometry_configuration is None
            else tuple(
                int(value)
                for value in geometry_configuration.get("record_steps", ())
            )
        )
        next_step = int(state["steps"]) + 1
        if (
            geometry_configuration is not None
            and gradient_norm_value
            >= float(geometry_configuration["record_above_norm"])
            and (not geometry_steps or next_step in geometry_steps)
        ):
            local_keys = torch.tensor(
                step_sample_keys,
                dtype=torch.int64,
                device=device,
            )
            if world_size > 1:
                global_keys = torch.empty(
                    world_size * local_keys.numel(),
                    dtype=local_keys.dtype,
                    device=device,
                )
                distributed.all_gather_into_tensor(global_keys, local_keys)
            else:
                global_keys = local_keys
            if rank == 0:
                gradient_geometry = gradient_geometry_report(
                    model.named_parameters(),
                    synchronizer.gradients(),
                    maximum_parameters=int(
                        geometry_configuration["maximum_parameters"]
                    ),
                    maximum_groups=int(
                        geometry_configuration["maximum_groups"]
                    ),
                )
                gradient_geometry["sample_keys"] = (
                    global_keys.detach().cpu().tolist()
                )
        learning_rate = _learning_rate(
            optimizer,
            configuration,
            int(state["optimizer_updates"]),
        )
        global_batch = accumulations * physical * world_size
        if bool(finite_tensor.item()):
            optimizer.step(synchronizer.gradients())
            model.refresh_low_precision_training_state_()
            model.update_sparse_router_bias_()
            state["optimizer_updates"] = int(state["optimizer_updates"]) + 1
            outer_update = (
                diloco.maybe_exchange(
                    step_end=int(state["optimizer_updates"]),
                    example_end=int(state["images_seen"]) + global_batch,
                )
                if diloco is not None
                else None
            )
            if outer_update is not None:
                optimizer.refresh_model_parameters_()
                model.refresh_low_precision_training_state_()
        else:
            outer_update = None
        if pair is not None:
            observations.append(pair, rate_bins=0, clipped=False)
        estimator.update_many(observations.drain())
        synchronizer.zero()

        state["steps"] = int(state["steps"]) + 1
        state["images_seen"] = int(state["images_seen"]) + global_batch
        state["microbatches"] = int(state["microbatches"]) + (
            accumulations * world_size
        )
        torch.cuda.synchronize(device)
        if rank == 0:
            synchronized_training_seconds.fill_(
                carried_seconds + time.perf_counter() - run_started
            )
        if world_size > 1:
            distributed.broadcast(synchronized_training_seconds, src=0)
        state["training_seconds"] = float(
            synchronized_training_seconds.item()
        )
        step_seconds = time.perf_counter() - step_started
        compiler_counters_after = _compiler_counters()
        compiler_activity = _compiler_counter_delta(
            compiler_counters_before,
            compiler_counters_after,
        )
        model_seconds = sum(
            started.elapsed_time(finished)
            for started, finished in model_timings
        ) / 1000.0
        preparation_seconds = sum(
            started.elapsed_time(finished)
            for started, finished in preparation_timings
        ) / 1000.0
        means = totals / accumulations
        mean_metadata_rvq_fit_loss = (
            metadata_rvq_fit_total / accumulations
        )
        if rank == 0:
            telemetry.write(
                json.dumps(
                    {
                        "phase": "train",
                        "step": int(state["steps"]),
                        "seconds": float(state["training_seconds"]),
                        "loss": float(means[0].mean()),
                        "optimization_loss_without_projection": float(
                            means[0].mean()
                            + metadata_rvq_fit_loss_weight
                            * mean_metadata_rvq_fit_loss
                        ),
                        "scale_loss": {
                            str(index): {
                                "sequence_position_begin": int(begin),
                                "sequence_position_end": int(end),
                                "loss": float(means[0, index]),
                            }
                            for index, (begin, end) in enumerate(zip(
                                (0, *tuple(accumulate(
                                    scale_token_counts(model_values)
                                ))[:-1]),
                                accumulate(scale_token_counts(model_values)),
                            ))
                        },
                        "loss_components": {
                            name: [float(value) for value in means[index]]
                            for index, name in enumerate(
                                (
                                    "total",
                                    (
                                        "fsq_nll"
                                        if str(loss_configuration["name"])
                                        == "factorized_fsq_nll"
                                        else "coefficient"
                                    ),
                                )
                            )
                        },
                        "metadata_rvq": {
                            "fit_loss": float(mean_metadata_rvq_fit_loss),
                            "fit_loss_weight": metadata_rvq_fit_loss_weight,
                            "weighted_fit_loss": float(
                                metadata_rvq_fit_loss_weight
                                * mean_metadata_rvq_fit_loss
                            ),
                            "literal_token_count": (
                                literal_metadata_token_total
                            ),
                            "literal_tokens_per_image": (
                                literal_metadata_token_total / global_batch
                            ),
                        },
                        **(
                            {}
                            if position_statistics is None
                            else {
                                "position_fsq_nll": {
                                    str(index): {
                                        "mean": float(row[0]),
                                        "rms": float(row[1]),
                                        "maximum": float(row[2]),
                                    }
                                    for index, row in enumerate(
                                        position_statistics / accumulations
                                    )
                                }
                            }
                        ),
                        "gradient_norm": gradient_norm_value,
                        **(
                            {}
                            if gradient_geometry is None
                            else {"gradient_geometry": gradient_geometry}
                        ),
                        "finite_update": bool(finite_tensor.item()),
                        "projection_regularization": {
                            "total": float(
                                projection_regularization.total.detach()
                            ),
                            "strips": float(
                                projection_regularization.strips.detach()
                            ),
                            "bases": float(
                                projection_regularization.bases.detach()
                            ),
                        },
                        "outer_update": outer_update,
                        "diloco": (
                            None if diloco is None else diloco.telemetry()
                        ),
                        "learning_rate": learning_rate,
                        "gradient_accumulations": accumulations,
                        "effective_global_batch": global_batch,
                        "step_seconds": step_seconds,
                        "training_examples_per_second": global_batch / step_seconds,
                        "steady_state": not bool(compiler_activity),
                        "compiler_activity": compiler_activity,
                        "device_stage_seconds": {
                            "coefficient_prefetch": preparation_seconds,
                            "model_forward_backward": model_seconds,
                        },
                        "critical_batch": estimator.report(0).as_dict(),
                        "training_state": state,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            telemetry.flush()

        if (
            float(state["training_seconds"]) >= next_checkpoint
            and float(state["training_seconds"]) < maximum_seconds
        ):
            _save(
                _checkpoint_path(
                    configuration,
                    "periodic",
                    int(state["steps"]),
                ),
                model=model,
                optimizer=optimizer,
                estimator=estimator,
                state=state,
                configuration=configuration,
                patch_dimensions=patch_dimensions,
                role="periodic_evaluation",
                rank=rank,
                world_size=world_size,
                diloco=diloco,
                resume_capable=False,
            )
            next_checkpoint += checkpoint_interval

    prefetch.close()
    final_outer_updates = (
        diloco.finish(
            step_end=int(state["optimizer_updates"]),
            example_end=int(state["images_seen"]),
        )
        if diloco is not None
        else ()
    )
    final = _checkpoint_path(configuration, "final", int(state["steps"]))
    _save(
        final,
        model=model,
        optimizer=optimizer,
        estimator=estimator,
        state=state,
        configuration=configuration,
        patch_dimensions=patch_dimensions,
        role="final",
        rank=rank,
        world_size=world_size,
        diloco=diloco,
    )
    final_inference = final.with_name("final_inference.pt")
    _save(
        final_inference,
        model=model,
        optimizer=optimizer,
        estimator=estimator,
        state=state,
        configuration=configuration,
        patch_dimensions=patch_dimensions,
        role="final_evaluation",
        rank=rank,
        world_size=world_size,
        diloco=diloco,
        resume_capable=False,
    )
    if telemetry is not None:
        telemetry.write(
            json.dumps(
                {
                    "phase": "final",
                    "checkpoint": str(final),
                    "inference_checkpoint": str(final_inference),
                    "training_state": state,
                    "diloco": (
                        None if diloco is None else diloco.telemetry()
                    ),
                    "final_outer_updates": final_outer_updates,
                },
                sort_keys=True,
            )
            + "\n"
        )
        telemetry.close()
    if world_size > 1:
        distributed.destroy_process_group()
    return final


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prepare-initial-checkpoint", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--diloco-deployment", type=Path)
    parser.add_argument("--island")
    arguments = parser.parse_args()
    result = train(
        arguments.config.expanduser().resolve(),
        prepare_initial_checkpoint=arguments.prepare_initial_checkpoint,
        resume_path=(
            None
            if arguments.resume is None
            else arguments.resume.expanduser().resolve()
        ),
        deployment_path=arguments.diloco_deployment,
        island_name=arguments.island,
    )
    if int(os.environ.get("RANK", "0")) == 0:
        print(result)


if __name__ == "__main__":
    main()
