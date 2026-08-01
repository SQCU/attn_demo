"""Coefficient-native distributed pretraining for the SM120 MPSAE.

The trainer owns optimization mechanics, not image preparation or codec
architecture.  Every training sample enters through ``src.data.open_source``
and ``prepare_batch`` as one independently shaped coefficient document.
Documents are concatenated only by the packed ``CoefficientBatch`` boundary.

An initial checkpoint may be prepared without publishing telemetry so the
external strict evaluator can render it.  Normal training refuses to open its
JSONL stream until the configured initial strict-evaluation report exists.
"""

from argparse import ArgumentParser
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import random
import sys
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as distributed


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.critical_batch import (  # noqa: E402
    CriticalBatchConfig,
    DeviceObservationBuffer,
    GradientCoordinateSketch,
    OnlineCriticalBatchEstimator,
    gradient_pair_statistics,
)
from codec.diloco import DiLoCoIsland  # noqa: E402
from codec.distributed_gradients import FlatGradientSynchronizer  # noqa: E402
from codec.master_adamw import FP32MasterAdamW  # noqa: E402
from codec.mpsae import Codec  # noqa: E402
from codec.mpsae_configuration import mpsae_config_from_mapping  # noqa: E402
from codec.routed_interaction_schedule import (  # noqa: E402
    routed_interaction_fraction,
)
from src.data import (  # noqa: E402
    CoefficientBatch,
    CoefficientExecutionCapacity,
    EncoderCoefficientExecution,
    coefficient_execution_capacity,
    encoder_coefficient_training,
    open_source,
    prepare_batch,
)
from src.dnn.modules import (  # noqa: E402
    MPSAETrainingOutput,
    MPSAETrainingProgram,
    PackedReconstructionLosses,
    PackedSupportInformationLosses,
    coefficient_mse_reconstruction_losses,
    coefficient_reconstruction_losses,
    epsilon_support_information_losses,
)


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _compile_codec_training_scopes(
    codec: Codec,
    compiler: dict[str, Any],
) -> None:
    compile_arguments = {
        "backend": str(compiler["backend"]),
        "options": dict(compiler["options"]),
        "fullgraph": bool(compiler["fullgraph"]),
        "dynamic": bool(compiler["dynamic"]),
    }
    for backbone in (
        codec.encoder.backbone,
        codec.decoder.backbone,
    ):
        for block in backbone.blocks:
            block.compile(**compile_arguments)


def _merge_configuration(
    inherited: dict[str, Any],
    revision: dict[str, Any],
) -> dict[str, Any]:
    merged = dict(inherited)
    for key, value in revision.items():
        previous = merged.get(key)
        merged[key] = (
            _merge_configuration(previous, value)
            if isinstance(previous, dict) and isinstance(value, dict)
            else value
        )
    return merged


def _training_configuration(path: Path) -> dict[str, Any]:
    revision = json.loads(path.read_text())
    parent = revision.pop("extends", None)
    return (
        revision
        if parent is None
        else _merge_configuration(
            _training_configuration(_resolve(parent)),
            revision,
        )
    )


def _read_configuration(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    training = _training_configuration(path)
    codec_path = _resolve(training["codec_configuration"])
    codec = json.loads(codec_path.read_text())
    codec["model"] = _merge_configuration(
        codec["model"],
        training.get("codec_model", {}),
    )
    data_path = _resolve(training["data_configuration"])
    codec["data"] = json.loads(data_path.read_text())
    resolved = dict(training)
    resolved["codec"] = codec
    return resolved, codec


def _read_deployment(
    path: Path | None,
    island_name: str | None,
) -> dict[str, object] | None:
    if path is None:
        return None
    plan = json.loads(path.read_text())
    return dict(plan["islands"][island_name])


def _configuration_digest(configuration: dict[str, Any]) -> str:
    training_identity = {
        key: value
        for key, value in configuration.items()
        if key != "compiler"
    }
    payload = json.dumps(
        training_identity,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _initial_evaluation_reference(
    configuration: dict[str, Any],
    *,
    rank: int,
    world_size: int,
    device: torch.device,
) -> dict[str, str]:
    evaluation = configuration["evaluation"]
    output = _resolve(evaluation["output_directory"])
    report = output / str(evaluation["initial_report"])
    reference = None
    if rank == 0:
        payload = report.read_bytes()
        report_data = json.loads(payload)
        expected_checkpoint = _checkpoint_path(
            configuration,
            kind="initial",
            step=0,
        ).resolve()
        reported_checkpoint = Path(
            report_data["checkpoint"]
        ).expanduser().resolve()
        if (
            reported_checkpoint != expected_checkpoint
            or report_data["checkpoint_format"] != "mpsae_training_v1"
            or int(report_data["steps"]) != 0
            or not report_data["strict_image_evaluation"]["evidence"]
        ):
            raise RuntimeError(
                "initial strict evaluation does not describe the "
                f"configured initialization checkpoint: {report}"
            )
        reference = {
            "path": str(report),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    return _broadcast_rank_zero_object(
        reference,
        rank=rank,
        world_size=world_size,
        device=device,
    )


def _distributed_context(
    configuration: dict[str, Any],
) -> tuple[int, int, int, torch.device]:
    settings = configuration["distributed"]
    rank = int(
        os.environ.get("RANK", settings["single_process_rank"])
    )
    world_size = int(
        os.environ.get(
            "WORLD_SIZE",
            settings["single_process_world_size"],
        )
    )
    local_rank = int(
        os.environ.get(
            "LOCAL_RANK",
            settings["single_process_local_rank"],
        )
    )
    device = torch.device(str(settings["device_type"]), local_rank)
    torch.cuda.set_device(device)
    if world_size > 1:
        distributed.init_process_group(
            backend=str(settings["backend"]),
            timeout=timedelta(
                seconds=float(settings["timeout_seconds"])
            ),
            rank=rank,
            world_size=world_size,
        )
    return rank, world_size, local_rank, device


def _barrier(world_size: int) -> None:
    if world_size > 1:
        distributed.barrier()


def _model_batch(
    coefficients: CoefficientBatch,
    dtype: torch.dtype,
) -> CoefficientBatch:
    return CoefficientBatch(
        bricks=coefficients.bricks.to(dtype=dtype),
        geometry=coefficients.geometry,
        source_parameters=coefficients.source_parameters,
    )


def _fixed_execution_inputs(
    coefficients: CoefficientBatch,
    *,
    encoder_context_maximum_blocks: int,
    encoder_context_fraction: float,
) -> tuple[
    CoefficientBatch,
    EncoderCoefficientExecution,
    CoefficientExecutionCapacity,
]:
    target, stream = encoder_coefficient_training(
        coefficients,
        encoder_context_maximum_blocks,
        coefficients.document_count * encoder_context_maximum_blocks,
        encoder_context_fraction,
    )
    return (
        target,
        stream,
        coefficient_execution_capacity(
            target,
            target.document_count * encoder_context_maximum_blocks,
        ),
    )


class _CoefficientDoubleBuffer:
    """Prepare the next complete call on a host worker and CUDA stream."""

    def __init__(
        self,
        source: object,
        *,
        dtype: torch.dtype,
        device: torch.device,
        encoder_context_maximum_blocks: int,
        encoder_context_fraction: float,
    ) -> None:
        self.source = source
        self.dtype = dtype
        self.device = device
        self.encoder_context_maximum_blocks = (
            encoder_context_maximum_blocks
        )
        self.encoder_context_fraction = encoder_context_fraction
        self.stream = torch.cuda.Stream(device=device)
        self.executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="coefficient-prefetch",
        )
        self.future: Future[
            tuple[
                tuple[
                    CoefficientBatch,
                    EncoderCoefficientExecution,
                    CoefficientExecutionCapacity,
                ],
                torch.cuda.Event,
                torch.cuda.Event,
            ]
        ] | None = None

    def submit(self, sample_keys: tuple[int, ...]) -> None:
        self.future = self.executor.submit(self._prepare, sample_keys)

    def _prepare(
        self,
        sample_keys: tuple[int, ...],
    ) -> tuple[
        tuple[
            CoefficientBatch,
            EncoderCoefficientExecution,
            CoefficientExecutionCapacity,
        ],
        torch.cuda.Event,
        torch.cuda.Event,
    ]:
        torch.cuda.set_device(self.device)
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.stream):
            started.record()
            complete_coefficients = _model_batch(
                prepare_batch(self.source, sample_keys),
                self.dtype,
            )
            coefficients, stream = encoder_coefficient_training(
                complete_coefficients,
                self.encoder_context_maximum_blocks,
                len(sample_keys) * self.encoder_context_maximum_blocks,
                self.encoder_context_fraction,
            )
            capacity = coefficient_execution_capacity(
                coefficients,
                len(sample_keys) * self.encoder_context_maximum_blocks,
            )
            finished.record()
        return (coefficients, stream, capacity), started, finished

    def receive(
        self,
    ) -> tuple[
        tuple[
            CoefficientBatch,
            EncoderCoefficientExecution,
            CoefficientExecutionCapacity,
        ],
        tuple[torch.cuda.Event, torch.cuda.Event],
    ]:
        execution, started, finished = self.future.result()
        consumer_stream = torch.cuda.current_stream(self.device)
        consumer_stream.wait_event(finished)
        coefficients, stream, capacity = execution
        coefficients.bricks.record_stream(consumer_stream)
        coefficients.document_offsets.record_stream(consumer_stream)
        coefficients.layout_coordinates.record_stream(consumer_stream)
        stream.bricks.record_stream(consumer_stream)
        stream.document_offsets.record_stream(consumer_stream)
        stream.layout_coordinates.record_stream(consumer_stream)
        capacity.document_offsets.record_stream(consumer_stream)
        capacity.document_counts.record_stream(consumer_stream)
        capacity.packed_indices.record_stream(consumer_stream)
        self.future = None
        return execution, (started, finished)

    def close(self) -> None:
        self.executor.shutdown(wait=True)


def _sample_keys(
    *,
    sample_key_start: int,
    images_seen: int,
    microbatch_index: int,
    physical_microbatch: int,
    rank: int,
    world_size: int,
    island_id: int = 0,
    island_count: int = 1,
) -> tuple[int, ...]:
    local_first = (
        images_seen
        + (microbatch_index * world_size + rank)
        * physical_microbatch
    )
    return tuple(
        sample_key_start
        + (local_first + lane) * island_count
        + island_id
        for lane in range(physical_microbatch)
    )


def _critical_batch_configuration(
    configuration: dict[str, Any],
) -> CriticalBatchConfig:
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


def _accumulation_steps(
    configuration: dict[str, Any],
    *,
    requested_global_batch: int,
    physical_microbatch: int,
    world_size: int,
) -> int:
    training = configuration["training"]
    proposed = math.ceil(
        requested_global_batch / (physical_microbatch * world_size)
    )
    return min(
        int(training["maximum_accumulation_steps"]),
        max(int(training["minimum_accumulation_steps"]), proposed),
    )


def _coefficient_reconstruction_by_prefix(
    reconstruction: CoefficientBatch,
    target: CoefficientBatch,
    configuration: dict[str, Any],
    rates: int,
) -> PackedReconstructionLosses:
    """Return the configured coefficient-native metric bundle by token rate."""

    loss = configuration["loss"]
    accumulation_dtype = DTYPES[str(loss["accumulation_dtype"])]
    reconstruction = CoefficientBatch(
        bricks=reconstruction.bricks.to(dtype=accumulation_dtype),
        geometry=reconstruction.geometry,
        source_parameters=reconstruction.source_parameters,
    )
    target = CoefficientBatch(
        bricks=target.bricks.to(dtype=accumulation_dtype),
        geometry=target.geometry,
        source_parameters=target.source_parameters,
    )
    if str(loss["name"]) == "coefficient_cumulative_mse":
        return coefficient_mse_reconstruction_losses(
            reconstruction,
            target,
            rates=rates,
        )
    return coefficient_reconstruction_losses(
        reconstruction,
        target,
        rates=rates,
        charbonnier_weight=float(loss["charbonnier_weight"]),
        charbonnier_epsilon=float(loss["charbonnier_epsilon"]),
        document_mean_weight=float(loss["document_mean_weight"]),
        document_rms_weight=float(loss["document_rms_weight"]),
        document_covariance_weight=float(
            loss["document_covariance_weight"]
        ),
    )


def _support_information_by_prefix(
    output: MPSAETrainingOutput,
    configuration: dict[str, Any],
    rates: int,
) -> PackedSupportInformationLosses | None:
    """Return the named two-sided support objective at every token rate."""

    values = configuration["loss"].get("epsilon_support")
    predictions = output.support
    if values is None or predictions is None:
        return None
    return epsilon_support_information_losses(
        predictions,
        output.targets,
        rates=rates,
        encoder_nll_weight=float(values["encoder_nll_weight"]),
        decoder_nll_weight=float(values["decoder_nll_weight"]),
        information_gap_weight=float(
            values["information_gap_weight"]
        ),
        normalization_epsilon=float(
            values["normalization_epsilon"]
        ),
    )


def _training_objective_by_prefix(
    output: MPSAETrainingOutput,
    configuration: dict[str, Any],
    rates: int,
    include_encoder_indexer: bool = True,
) -> tuple[
    PackedReconstructionLosses,
    PackedSupportInformationLosses | None,
    torch.Tensor,
    torch.Tensor,
]:
    """Compose reconstruction and optional information-gap auxiliaries."""

    reconstruction = _coefficient_reconstruction_by_prefix(
        output.decoding.coefficients,
        output.targets,
        configuration,
        rates,
    )
    support = _support_information_by_prefix(
        output,
        configuration,
        rates,
    )
    indexer_statistics = output.decoding.indexer_distillation
    if include_encoder_indexer:
        indexer_statistics = (
            output.encoding.encoder.indexer_distillation
            + indexer_statistics
        )
    if indexer_statistics:
        indexer_loss = torch.stack(
            tuple(value.loss_sum for value in indexer_statistics)
        ).sum() / torch.stack(
            tuple(value.query_count for value in indexer_statistics)
        ).sum().clamp_min(1)
    else:
        indexer_loss = reconstruction.total.new_zeros(())
    indexer_loss = indexer_loss * float(
        configuration["loss"].get(
            "indexer_distillation_weight",
            0.0,
        )
    )
    prefix_total = (
        reconstruction.total
        if support is None
        else reconstruction.total + support.total
    )
    return reconstruction, support, indexer_loss, prefix_total


def _encoder_indexer_distillation_loss(
    encoding,
    configuration: dict[str, Any],
) -> torch.Tensor:
    statistics = encoding.encoder.indexer_distillation
    if not statistics:
        return encoding.encoder.code_latents.new_zeros(())
    return (
        torch.stack(tuple(value.loss_sum for value in statistics)).sum()
        / torch.stack(tuple(value.query_count for value in statistics))
        .sum()
        .clamp_min(1)
        * float(
            configuration["loss"].get(
                "indexer_distillation_weight",
                0.0,
            )
        )
    )


def _optimizer(
    model: torch.nn.Module,
    configuration: dict[str, Any],
) -> torch.optim.Optimizer | FP32MasterAdamW:
    values = configuration["optimizer"]
    optimizer_type = (
        FP32MasterAdamW
        if str(values.get("parameter_state", "native")) == "fp32_master"
        else torch.optim.AdamW
    )
    return optimizer_type(
        model.parameters(),
        lr=float(values["learning_rate"]),
        betas=(
            float(values["beta1"]),
            float(values["beta2"]),
        ),
        eps=float(values["epsilon"]),
        weight_decay=float(values["weight_decay"]),
        fused=bool(values["fused"]),
    )


def _set_learning_rate(
    optimizer: torch.optim.Optimizer,
    configuration: dict[str, Any],
    *,
    applied_examples: int,
    optimizer_updates: int,
) -> float:
    values = configuration["optimizer"]
    base = float(values["learning_rate"])
    if str(values["schedule"]) == "source_onecycle":
        total = int(values["onecycle_total_updates"])
        warmup = max(
            1,
            round(total * float(values["onecycle_pct_start"])),
        )
        initial = base / float(values["onecycle_div_factor"])
        final = initial / float(values["onecycle_final_div_factor"])
        if optimizer_updates < warmup:
            progress = optimizer_updates / warmup
            learning_rate = initial + 0.5 * (base - initial) * (
                1.0 - math.cos(math.pi * progress)
            )
        else:
            progress = min(
                (optimizer_updates - warmup) / max(1, total - warmup),
                1.0,
            )
            learning_rate = final + 0.5 * (base - final) * (
                1.0 + math.cos(math.pi * progress)
            )
    else:
        warmup_examples = float(values["warmup_examples"])
        learning_rate = base * min(
            1.0,
            float(applied_examples) / warmup_examples,
        )
    for parameter_group in optimizer.param_groups:
        parameter_group["lr"] = learning_rate
    return learning_rate


def _rng_state(device: torch.device) -> dict[str, object]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device),
    }


def _restore_rng_state(
    state: object,
    *,
    device: torch.device,
) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state(state["torch_cuda"], device)


def _restore_checkpoint_rng_state(
    states: object,
    *,
    rank: int,
    device: torch.device,
    runtime: dict[str, object],
) -> None:
    if isinstance(states, (tuple, list)) and rank < len(states):
        _restore_rng_state(states[rank], device=device)
        return
    if not isinstance(states, (tuple, list)):
        _restore_rng_state(states, device=device)
        return
    random.seed(int(runtime["python_seed"]) + rank)
    np.random.seed(int(runtime["numpy_seed"]) + rank)
    torch.manual_seed(int(runtime["torch_seed"]) + rank)
    torch.cuda.manual_seed(int(runtime["cuda_seed"]) + rank)


def _collect_rng_states(
    local_state: dict[str, object],
    *,
    world_size: int,
) -> tuple[object, ...]:
    if world_size == 1:
        return (local_state,)
    gathered: list[object] = [None for _ in range(world_size)]
    distributed.all_gather_object(gathered, local_state)
    return tuple(gathered)


def _broadcast_rank_zero_object(
    value: object,
    *,
    rank: int,
    world_size: int,
    device: torch.device,
) -> Any:
    if world_size == 1:
        return value
    values = [value if rank == 0 else None]
    distributed.broadcast_object_list(
        values,
        src=0,
        device=device,
    )
    return values[0]


def _checkpoint_path(
    configuration: dict[str, Any],
    *,
    kind: str,
    step: int,
) -> Path:
    settings = configuration["checkpoint"]
    directory = _resolve(settings["directory"])
    if kind == "periodic":
        filename = str(settings["step_filename_pattern"]).format(step=step)
    else:
        filename = str(settings[f"{kind}_filename"])
    return directory / filename


def _save_checkpoint(
    *,
    path: Path,
    codec: Codec,
    optimizer: torch.optim.Optimizer,
    estimator: OnlineCriticalBatchEstimator,
    training_state: dict[str, object],
    configuration: dict[str, Any],
    rank: int,
    world_size: int,
    device: torch.device,
    checkpoint_role: str,
    diloco: DiLoCoIsland | None = None,
) -> None:
    rng_states = _collect_rng_states(
        _rng_state(device),
        world_size=world_size,
    )
    if rank == 0:
        resume_capable = (
            diloco is None or not diloco.snapshot_live
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "mpsae_training_v1",
            "checkpoint_role": checkpoint_role,
            "resume_capable": resume_capable,
            "model_state": codec.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "critical_batch_state": estimator.state_dict(),
            "training_state": dict(training_state),
            "configuration": configuration,
            "rng_state": rng_states,
            "diloco_state": (
                diloco.state_dict()
                if diloco is not None and resume_capable
                else None
            ),
        }
        temporary = path.with_name(
            f"{path.name}.pending-{os.getpid()}"
        )
        torch.save(payload, temporary)
        os.replace(temporary, path)
    _barrier(world_size)


def _save_evaluation_checkpoint(
    *,
    path: Path,
    latest_path: Path,
    codec: Codec,
    estimator: OnlineCriticalBatchEstimator,
    training_state: dict[str, object],
    configuration: dict[str, Any],
    rank: int,
    world_size: int,
) -> None:
    """Write the model envelope consumed by strict checkpoint evaluation."""

    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "mpsae_training_v1",
            "checkpoint_role": "periodic_evaluation",
            "resume_capable": False,
            "model_state": codec.state_dict(),
            "critical_batch_state": estimator.state_dict(),
            "training_state": dict(training_state),
            "configuration": configuration,
        }
        temporary = path.with_name(
            f"{path.name}.pending-{os.getpid()}"
        )
        torch.save(payload, temporary)
        os.replace(temporary, path)
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        latest_temporary = latest_path.with_name(
            f"{latest_path.name}.pending-{os.getpid()}"
        )
        os.link(path, latest_temporary)
        os.replace(latest_temporary, latest_path)
    _barrier(world_size)


def _load_checkpoint(
    path: Path,
    *,
    configuration: dict[str, Any],
    rank: int,
    world_size: int,
    device: torch.device,
) -> dict[str, Any] | None:
    payload = None
    if rank == 0 and path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("format") != "mpsae_training_v1":
            raise RuntimeError(f"unsupported MPSAE checkpoint: {path}")
        if _configuration_digest(payload["configuration"]) != (
            _configuration_digest(configuration)
        ):
            raise RuntimeError(
                "checkpoint and requested training configuration differ: "
                f"{path}"
            )
        if not bool(payload.get("resume_capable", True)):
            raise RuntimeError(
                "evaluation-only checkpoint cannot resume training: "
                f"{path}"
            )
    return _broadcast_rank_zero_object(
        payload,
        rank=rank,
        world_size=world_size,
        device=device,
    )


def _training_state(
    *,
    checkpoint: dict[str, Any] | None,
    world_size: int,
) -> dict[str, object]:
    if checkpoint is not None:
        state = dict(checkpoint["training_state"])
        state["world_size"] = world_size
        return state
    return {
        "steps": 0,
        "images_seen": 0,
        "microbatches": 0,
        "optimizer_attempts": 0,
        "optimizer_updates": 0,
        "active_training_seconds": 0.0,
        "training_seconds": 0.0,
        "last_token_rate": None,
        "last_effective_global_batch": None,
        "world_size": world_size,
    }


def _write_json_line(handle, record: dict[str, object]) -> None:
    handle.write(json.dumps(record, sort_keys=True) + "\n")
    handle.flush()


class _CudaMicrobatchProgress:
    """Publish completed stream events without synchronizing the trainer."""

    def __init__(
        self,
        path: Path,
        *,
        rank: int,
        device: torch.device,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("w", encoding="utf-8")
        self._rank = rank
        self._device = device
        self._queue: SimpleQueue[
            tuple[torch.cuda.Event, dict[str, object]] | None
        ] = SimpleQueue()
        self._thread = threading.Thread(
            target=self._consume,
            name=f"cuda-progress-rank-{rank}",
            daemon=True,
        )
        self._thread.start()

    def submit(
        self,
        event: torch.cuda.Event,
        record: dict[str, object],
    ) -> None:
        _write_json_line(
            self._handle,
            {
                **record,
                "phase": "submitted",
                "rank": self._rank,
            },
        )
        self._queue.put((event, record))

    def _consume(self) -> None:
        pending: tuple[torch.cuda.Event, dict[str, object]] | None = None
        with torch.cuda.device(self._device):
            while True:
                if pending is None:
                    try:
                        pending = self._queue.get(timeout=0.05)
                    except Empty:
                        continue
                    if pending is None:
                        return
                event, record = pending
                if event.query():
                    _write_json_line(
                        self._handle,
                        {
                            **record,
                            "phase": "completed",
                            "rank": self._rank,
                        },
                    )
                    pending = None
                else:
                    time.sleep(0.005)

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        self._handle.close()


def _global_mean(value: torch.Tensor, world_size: int) -> torch.Tensor:
    result = value.detach().clone()
    if world_size > 1:
        distributed.all_reduce(
            result,
            op=distributed.ReduceOp.SUM,
        )
        result.div_(world_size)
    return result


def _global_gradient_sketch(
    gradient: torch.Tensor,
    *,
    world_size: int,
) -> torch.Tensor:
    result = gradient.detach().clone()
    if world_size == 1:
        return result
    distributed.all_reduce(
        result,
        op=distributed.ReduceOp.SUM,
    )
    return result.div_(world_size)


def train(
    configuration_path: Path,
    *,
    prepare_initial_checkpoint: bool,
    resume_override: Path | None,
    deployment_path: Path | None,
    island_name: str | None,
) -> Path:
    configuration, codec_configuration = _read_configuration(
        configuration_path
    )
    deployment = _read_deployment(deployment_path, island_name)
    rank, world_size, local_rank, device = _distributed_context(
        configuration
    )
    diloco_configuration = configuration.get("diloco")
    diloco_enabled = (
        diloco_configuration is not None
        and bool(diloco_configuration["enabled"])
        and not prepare_initial_checkpoint
    )
    island_id = (
        int(deployment["island_id"])
        if diloco_enabled
        else 0
    )
    island_count = (
        int(deployment["island_count"])
        if diloco_enabled
        else 1
    )
    data_rank = island_id * world_size + rank
    initial_evaluation = (
        None
        if prepare_initial_checkpoint
        else _initial_evaluation_reference(
            configuration,
            rank=rank,
            world_size=world_size,
            device=device,
        )
    )
    runtime = configuration["runtime"]
    torch.backends.cuda.matmul.allow_tf32 = bool(runtime["allow_tf32"])
    torch.set_float32_matmul_precision(
        str(runtime["float32_matmul_precision"])
    )
    random.seed(int(runtime["python_seed"]) + data_rank)
    np.random.seed(int(runtime["numpy_seed"]) + data_rank)
    torch.manual_seed(int(runtime["torch_seed"]))
    torch.cuda.manual_seed(int(runtime["cuda_seed"]))

    training = configuration["training"]
    checkpoint_settings = configuration["checkpoint"]
    resume_path = (
        _resolve(checkpoint_settings["resume_path"])
        if resume_override is None
        else resume_override.expanduser().resolve()
    )
    checkpoint = (
        None
        if prepare_initial_checkpoint
        else _load_checkpoint(
            resume_path,
            configuration=configuration,
            rank=rank,
            world_size=world_size,
            device=device,
        )
    )
    state = _training_state(
        checkpoint=checkpoint,
        world_size=world_size,
    )
    physical_microbatch = int(training["physical_microbatch_per_rank"])
    sample_key_start = int(training["sample_key_start"])

    data_configuration = codec_configuration["data"]
    source = open_source(
        str(data_configuration["source"]),
        config=data_configuration["config"],
        device=device,
    )
    construction_keys = _sample_keys(
        sample_key_start=sample_key_start,
        images_seen=int(state["images_seen"]),
        microbatch_index=0,
        physical_microbatch=physical_microbatch,
        rank=rank,
        world_size=world_size,
        island_id=island_id,
        island_count=island_count,
    )
    construction_batch = prepare_batch(source, construction_keys)
    model_dtype = DTYPES[str(codec_configuration["model"]["dtype"])]
    construction_batch = _model_batch(construction_batch, model_dtype)

    torch.manual_seed(int(codec_configuration["model"]["seed"]))
    torch.cuda.manual_seed(int(codec_configuration["model"]["seed"]))
    codec = Codec(
        mpsae_config_from_mapping(
            codec_configuration["model"],
            construction_batch.layouts[0].brick_width,
        ),
        device=device,
        dtype=model_dtype,
    )
    if checkpoint is not None:
        codec.load_state_dict(checkpoint["model_state"], strict=True)
    codec.prepare_compiled_execution_()

    content_tokens_per_document = int(
        training["content_tokens_per_document"]
    )
    prefixes_per_decoder_call = int(
        training["prefixes_per_decoder_call"]
    )
    token_capacity = (
        physical_microbatch * content_tokens_per_document
    )
    per_document_brick_capacity = (
        codec.config.encoder_context_maximum_blocks
    )
    training_program = MPSAETrainingProgram(
        codec,
        token_capacity=token_capacity,
        content_tokens_per_document=content_tokens_per_document,
    )
    compiler = configuration["compiler"]
    _compile_codec_training_scopes(codec, compiler)
    gradient_synchronizer = FlatGradientSynchronizer(
        codec.parameters(),
        world_size=world_size,
        reduction_dtype=DTYPES[
            str(
                configuration["optimizer"].get(
                    "gradient_reduction_dtype",
                    "float32",
                )
            )
        ],
    )
    optimizer = _optimizer(codec, configuration)
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    critical_configuration = _critical_batch_configuration(configuration)
    estimator = (
        OnlineCriticalBatchEstimator.from_state_dict(
            checkpoint["critical_batch_state"]
        )
        if checkpoint is not None
        else OnlineCriticalBatchEstimator(critical_configuration)
    )
    observation_buffer = DeviceObservationBuffer(critical_configuration)
    sketch = GradientCoordinateSketch(
        codec.parameters(),
        coordinates=critical_configuration.sketch_coordinates,
        seed=critical_configuration.sketch_seed,
    )
    training_program.train()
    if checkpoint is not None:
        _restore_checkpoint_rng_state(
            checkpoint["rng_state"],
            rank=rank,
            device=device,
            runtime=runtime,
        )

    initial_path = _checkpoint_path(
        configuration,
        kind="initial",
        step=int(state["steps"]),
    )
    if prepare_initial_checkpoint:
        _save_checkpoint(
            path=initial_path,
            codec=codec,
            optimizer=optimizer,
            estimator=estimator,
            training_state=state,
            configuration=configuration,
            rank=rank,
            world_size=world_size,
            device=device,
            checkpoint_role="initial",
        )
        if world_size > 1:
            distributed.destroy_process_group()
        return initial_path

    diloco = (
        DiLoCoIsland(
            codec,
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

    telemetry_path = _resolve(configuration["telemetry"]["path"])
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    telemetry_mode = (
        str(configuration["telemetry"]["resume_mode"])
        if checkpoint is not None
        else str(configuration["telemetry"]["fresh_mode"])
    )
    telemetry = (
        telemetry_path.open(telemetry_mode, encoding="utf-8")
        if rank == 0
        else None
    )
    configuration_hash = _configuration_digest(configuration)
    if telemetry is not None:
        _write_json_line(
            telemetry,
            {
                "phase": "initial",
                "configuration": str(configuration_path),
                "configuration_sha256": configuration_hash,
                "initial_strict_evaluation": initial_evaluation,
                "parameters": sum(
                    parameter.numel() for parameter in codec.parameters()
                ),
                "world_size": world_size,
                "island_id": island_id,
                "island_count": island_count,
                "physical_microbatch_per_rank": physical_microbatch,
                "training_state": state,
            },
        )

    warmup_rng_state = _rng_state(device)
    warmup_started = time.perf_counter()
    warmup_inputs = _fixed_execution_inputs(
        construction_batch,
        encoder_context_maximum_blocks=(
            codec.config.encoder_context_maximum_blocks
        ),
        encoder_context_fraction=codec.config.encoder_context_fraction,
    )
    warmup_fraction_value = routed_interaction_fraction(
        training.get("routed_interaction_relaxation"),
        examples_seen=int(state["images_seen"]),
        jitter=False,
    )
    warmup_fraction = (
        None
        if warmup_fraction_value is None
        else torch.tensor(
            warmup_fraction_value,
            dtype=torch.float32,
            device=device,
        )
    )
    for synchronize_gradients in (
        False,
        True,
    ):
        warmup_encoding = training_program.encode(
            warmup_inputs[0],
            warmup_inputs[1],
            warmup_fraction,
        )
        warmup_token_source = codec.intercode.read_tokenization(
            warmup_encoding.tokens
        )
        warmup_token_leaf = (
            warmup_token_source.detach().requires_grad_(True)
        )
        warmup_coefficient_source = (
            warmup_encoding.encoder.coefficient_states
        )
        warmup_coefficient_leaf = (
            warmup_coefficient_source.detach().requires_grad_(True)
        )
        for prefix_start in range(
            0,
            content_tokens_per_document,
            prefixes_per_decoder_call,
        ):
            prefix_count = min(
                prefixes_per_decoder_call,
                content_tokens_per_document - prefix_start,
            )
            warmup_output = training_program.decode_prefix_range(
                warmup_encoding,
                warmup_token_leaf,
                warmup_coefficient_leaf,
                warmup_inputs[0],
                warmup_inputs[2],
                prefix_start,
                prefix_count,
                warmup_fraction,
            )
            _, _, warmup_indexer, warmup_prefix_loss = (
                _training_objective_by_prefix(
                    warmup_output,
                    configuration,
                    prefix_count,
                    include_encoder_indexer=False,
                )
            )
            warmup_loss = (
                warmup_prefix_loss.sum()
                / content_tokens_per_document
                + warmup_indexer
                * prefix_count
                / content_tokens_per_document
                + warmup_coefficient_leaf.reshape(-1)[0] * 0.0
            )
            warmup_loss.backward()
        warmup_encoder_indexer = _encoder_indexer_distillation_loss(
            warmup_encoding,
            configuration,
        )
        warmup_boundary_loss = (
            (
                warmup_token_source
                * warmup_token_leaf.grad.detach()
            ).sum()
            + (
                warmup_coefficient_source
                * warmup_coefficient_leaf.grad.detach()
            ).sum()
            + warmup_encoder_indexer
        )
        warmup_boundary_loss.backward()
        gradient_synchronizer.accumulate()
        if synchronize_gradients:
            gradient_synchronizer.synchronize()
        gradient_synchronizer.zero()
        optimizer.zero_grad(set_to_none=True)
        del warmup_encoding, warmup_output, warmup_loss
        del warmup_token_source, warmup_token_leaf
        del warmup_coefficient_source, warmup_coefficient_leaf
        del warmup_encoder_indexer, warmup_boundary_loss
    torch.cuda.synchronize(device)
    warmup_seconds = time.perf_counter() - warmup_started
    _restore_rng_state(
        warmup_rng_state,
        device=device,
    )
    if diloco is not None:
        diloco.start()
    if telemetry is not None:
        _write_json_line(
            telemetry,
            {
                "phase": "kernel_warmup",
                "seconds": warmup_seconds,
                "documents": construction_batch.document_count,
            },
        )

    maximum_training_seconds = float(
        training["maximum_training_seconds"]
    )
    checkpoint_interval = float(
        checkpoint_settings["save_every_training_seconds"]
    )
    telemetry_interval = int(
        configuration["telemetry"]["log_every_optimizer_steps"]
    )
    run_started = time.perf_counter()
    carried_active_seconds = float(state["active_training_seconds"])
    carried_training_seconds = float(state["training_seconds"])
    cached_execution = (
        warmup_inputs[0],
        warmup_inputs[1],
        warmup_inputs[3],
    )
    cached_keys = construction_keys
    progress_pattern = configuration["telemetry"].get(
        "cuda_progress_path_pattern"
    )
    progress = (
        _CudaMicrobatchProgress(
            _resolve(str(progress_pattern).format(rank=rank)),
            rank=rank,
            device=device,
        )
        if progress_pattern is not None
        else None
    )
    coefficient_buffer = _CoefficientDoubleBuffer(
        source,
        dtype=model_dtype,
        device=device,
        encoder_context_maximum_blocks=(
            codec.config.encoder_context_maximum_blocks
        ),
        encoder_context_fraction=codec.config.encoder_context_fraction,
    )
    next_checkpoint_seconds = (
        math.floor(carried_training_seconds / checkpoint_interval) + 1
    ) * checkpoint_interval

    while float(state["training_seconds"]) < maximum_training_seconds:
        step = int(state["steps"])
        rate_bin = 0
        critical_report = estimator.report(rate_bin)
        accumulations = _accumulation_steps(
            configuration,
            requested_global_batch=(
                critical_report.target_effective_batch
            ),
            physical_microbatch=physical_microbatch,
            world_size=world_size,
        )
        effective_global_batch = (
            physical_microbatch * world_size * accumulations
        )
        optimizer.zero_grad(set_to_none=True)
        gradient_synchronizer.zero()
        first_gradient: torch.Tensor | None = None
        pair_statistics: torch.Tensor | None = None
        loss_total = torch.zeros(
            (),
            dtype=torch.float32,
            device=device,
        )
        reconstruction_total = torch.zeros_like(loss_total)
        indexer_distillation_total = torch.zeros_like(loss_total)
        prefix_loss_total = torch.zeros(
            content_tokens_per_document,
            dtype=torch.float32,
            device=device,
        )
        prefix_component_totals = torch.zeros(
            4,
            content_tokens_per_document,
            dtype=torch.float32,
            device=device,
        )
        prefix_support_totals = torch.zeros(
            5,
            content_tokens_per_document,
            dtype=torch.float32,
            device=device,
        )
        relative_quantization_total = torch.zeros_like(loss_total)
        finite_scalar_factors_total = torch.zeros_like(loss_total)
        routed_fraction_total = torch.zeros_like(loss_total)
        step_started = time.perf_counter()
        coefficient_timings: list[
            tuple[torch.cuda.Event, torch.cuda.Event]
        ] = []
        model_timings: list[
            tuple[torch.cuda.Event, torch.cuda.Event]
        ] = []

        for microbatch_index in range(accumulations):
            coefficients, stream, coefficient_capacity = cached_execution
            executing_keys = cached_keys
            if microbatch_index + 1 < accumulations:
                next_images_seen = int(state["images_seen"])
                next_microbatch_index = microbatch_index + 1
            else:
                next_images_seen = (
                    int(state["images_seen"]) + effective_global_batch
                )
                next_microbatch_index = 0
            next_keys = _sample_keys(
                sample_key_start=sample_key_start,
                images_seen=next_images_seen,
                microbatch_index=next_microbatch_index,
                physical_microbatch=physical_microbatch,
                rank=rank,
                world_size=world_size,
                island_id=island_id,
                island_count=island_count,
            )
            coefficient_buffer.submit(next_keys)
            synchronize = microbatch_index == accumulations - 1
            model_started = torch.cuda.Event(enable_timing=True)
            model_finished = torch.cuda.Event(enable_timing=True)
            model_started.record()
            routed_fraction_value = routed_interaction_fraction(
                training.get("routed_interaction_relaxation"),
                examples_seen=(
                    int(state["images_seen"])
                    + microbatch_index
                    * physical_microbatch
                    * world_size
                ),
                microbatch_index=microbatch_index,
                jitter=True,
            )
            routed_fraction = (
                None
                if routed_fraction_value is None
                else torch.tensor(
                    routed_fraction_value,
                    dtype=torch.float32,
                    device=device,
                )
            )
            encoding = training_program.encode(
                coefficients,
                stream,
                routed_fraction,
            )
            token_source = codec.intercode.read_tokenization(
                encoding.tokens
            )
            token_leaf = token_source.detach().requires_grad_(True)
            coefficient_source = encoding.encoder.coefficient_states
            coefficient_leaf = (
                coefficient_source.detach().requires_grad_(True)
            )
            microbatch_loss = loss_total.new_zeros(())
            microbatch_reconstruction = loss_total.new_zeros(())
            microbatch_indexer = loss_total.new_zeros(())
            for prefix_start in range(
                0,
                content_tokens_per_document,
                prefixes_per_decoder_call,
            ):
                prefix_count = min(
                    prefixes_per_decoder_call,
                    content_tokens_per_document - prefix_start,
                )
                output = training_program.decode_prefix_range(
                    encoding,
                    token_leaf,
                    coefficient_leaf,
                    coefficients,
                    coefficient_capacity,
                    prefix_start,
                    prefix_count,
                    routed_fraction,
                )
                (
                    reconstruction_losses,
                    support_losses,
                    indexer_distillation_loss,
                    prefix_losses,
                ) = _training_objective_by_prefix(
                    output,
                    configuration,
                    prefix_count,
                    include_encoder_indexer=False,
                )
                prefix_stop = prefix_start + prefix_count
                chunk_weight = (
                    prefix_count / content_tokens_per_document
                )
                chunk_loss = (
                    prefix_losses.sum()
                    / content_tokens_per_document
                    + indexer_distillation_loss * chunk_weight
                    + coefficient_leaf.reshape(-1)[0] * 0.0
                )
                (chunk_loss / accumulations).backward()
                microbatch_loss = microbatch_loss + chunk_loss.detach()
                microbatch_reconstruction = (
                    microbatch_reconstruction
                    + reconstruction_losses.total.sum().detach()
                    / content_tokens_per_document
                )
                microbatch_indexer = (
                    microbatch_indexer
                    + indexer_distillation_loss.detach() * chunk_weight
                )
                prefix_loss_total[prefix_start:prefix_stop] += (
                    prefix_losses.detach().float()
                )
                prefix_component_totals[
                    :, prefix_start:prefix_stop
                ] += torch.stack(
                    (
                        reconstruction_losses.charbonnier,
                        reconstruction_losses.document_mean,
                        reconstruction_losses.document_rms,
                        reconstruction_losses.document_covariance,
                    )
                ).detach().float()
                if support_losses is not None:
                    prefix_support_totals[
                        :, prefix_start:prefix_stop
                    ] += torch.stack(
                        (
                            support_losses.total,
                            support_losses.encoder_nll,
                            support_losses.decoder_nll,
                            support_losses.information_projection,
                            support_losses.excess_nll,
                        )
                    ).detach().float()
                del output, reconstruction_losses, support_losses
                del indexer_distillation_loss, prefix_losses, chunk_loss
            encoder_indexer_distillation_loss = (
                _encoder_indexer_distillation_loss(
                    encoding,
                    configuration,
                )
            )
            boundary_loss = (
                (token_source * token_leaf.grad.detach()).sum()
                + (
                    coefficient_source
                    * coefficient_leaf.grad.detach()
                ).sum()
                + encoder_indexer_distillation_loss / accumulations
            )
            boundary_loss.backward()
            microbatch_loss = (
                microbatch_loss
                + encoder_indexer_distillation_loss.detach()
            )
            microbatch_indexer = (
                microbatch_indexer
                + encoder_indexer_distillation_loss.detach()
            )
            gradient_synchronizer.accumulate()
            if synchronize:
                gradient_synchronizer.synchronize()
            model_finished.record()
            model_timings.append((model_started, model_finished))
            if progress is not None:
                progress.submit(
                    model_finished,
                    {
                        "step": step,
                        "microbatch": microbatch_index,
                        "sample_keys": list(executing_keys),
                        "synchronize_gradients": synchronize,
                    },
                )
            cached_execution, coefficient_timing = (
                coefficient_buffer.receive()
            )
            cached_keys = next_keys
            coefficient_timings.append(coefficient_timing)

            loss_total = loss_total + microbatch_loss.float()
            reconstruction_total = (
                reconstruction_total
                + microbatch_reconstruction.float()
            )
            indexer_distillation_total = (
                indexer_distillation_total
                + microbatch_indexer.float()
            )
            latent_energy = (
                encoding.encoder.code_latents.detach()
                .float()
                .square()
                .sum(dim=-1)
                .sqrt()
            )
            residual_energy = (
                encoding.tokens.commitment_residual.detach()
                .float()
                .square()
                .sum(dim=-1)
                .sqrt()
            )
            relative_quantization_total = (
                relative_quantization_total
                + (
                    residual_energy
                    / latent_energy.clamp_min(
                        float(
                            configuration["loss"][
                                "diagnostic_denominator_epsilon"
                            ]
                        )
                    )
                )[
                    encoding.encoder.token_execution.active_lanes
                ].mean()
            )
            finite_scalar_factors_total = (
                finite_scalar_factors_total
                + float(codec.config.finite_scalar.factors)
            )
            if routed_fraction is not None:
                routed_fraction_total = (
                    routed_fraction_total + routed_fraction.detach()
                )
            del encoding, token_source, token_leaf
            del coefficient_source, coefficient_leaf
            del encoder_indexer_distillation_loss, boundary_loss
            if microbatch_index == 0:
                first_gradient = _global_gradient_sketch(
                    sketch.read(gradient_synchronizer.gradients()),
                    world_size=world_size,
                )
            elif microbatch_index == 1:
                pair_statistics = gradient_pair_statistics(
                    first_gradient,
                    _global_gradient_sketch(
                        sketch.read(gradient_synchronizer.gradients()),
                        world_size=world_size,
                    ),
                    microbatch_examples=(
                        physical_microbatch * world_size
                    ),
                    gradient_multiplier=(
                        accumulations * sketch.sum_estimator_multiplier
                    ),
                )

        gradient_norm, finite_update = (
            gradient_synchronizer.norm_and_finiteness()
        )
        if world_size > 1:
            distributed.all_reduce(
                finite_update,
                op=distributed.ReduceOp.MIN,
            )
        learning_rate = _set_learning_rate(
            optimizer,
            configuration,
            applied_examples=(
                int(state["images_seen"]) + effective_global_batch
            ),
            optimizer_updates=int(state["optimizer_updates"]),
        )
        optimizer_started = torch.cuda.Event(enable_timing=True)
        optimizer_finished = torch.cuda.Event(enable_timing=True)
        optimizer_started.record()
        state["optimizer_attempts"] = int(
            state["optimizer_attempts"]
        ) + 1
        if bool(finite_update.item()):
            if isinstance(optimizer, FP32MasterAdamW):
                optimizer.step(gradient_synchronizer.gradients())
            else:
                gradient_synchronizer.install_model_gradients()
                optimizer.step()
            state["optimizer_updates"] = int(
                state["optimizer_updates"]
            ) + 1
        optimizer.zero_grad(set_to_none=True)
        gradient_synchronizer.zero()
        optimizer_finished.record()

        if pair_statistics is not None:
            observation_buffer.append(
                pair_statistics,
                rate_bins=rate_bin,
                clipped=False,
            )
        estimator.update_many(observation_buffer.drain())

        state["steps"] = step + 1
        state["images_seen"] = (
            int(state["images_seen"]) + effective_global_batch
        )
        state["microbatches"] = (
            int(state["microbatches"]) + accumulations * world_size
        )
        state["last_token_rate"] = {
            "minimum": 1,
            "maximum": content_tokens_per_document,
            "mean": (content_tokens_per_document + 1) / 2,
            "reconstructions_per_document": (
                content_tokens_per_document
            ),
        }
        state["last_effective_global_batch"] = effective_global_batch
        outer_update = (
            diloco.maybe_exchange(
                step_end=int(state["steps"]),
                example_end=int(state["images_seen"]),
            )
            if diloco is not None
            else None
        )

        (
            mean_loss,
            mean_reconstruction,
            mean_quantization,
            finite_scalar_factors,
            mean_indexer_distillation,
            mean_routed_fraction,
        ) = _global_mean(
            torch.stack(
                (
                    loss_total,
                    reconstruction_total,
                    relative_quantization_total,
                    finite_scalar_factors_total,
                    indexer_distillation_total,
                    routed_fraction_total,
                )
            )
            / accumulations,
            world_size,
        ).unbind()
        mean_prefix_losses = _global_mean(
            prefix_loss_total / accumulations,
            world_size,
        )
        mean_prefix_components = _global_mean(
            prefix_component_totals / accumulations,
            world_size,
        )
        mean_prefix_support = _global_mean(
            prefix_support_totals / accumulations,
            world_size,
        )
        torch.cuda.synchronize(device)
        step_seconds = time.perf_counter() - step_started
        elapsed = time.perf_counter() - run_started
        state["active_training_seconds"] = (
            carried_active_seconds + elapsed
        )
        state["training_seconds"] = carried_training_seconds + elapsed
        coefficient_device_seconds = sum(
            started.elapsed_time(finished)
            for started, finished in coefficient_timings
        ) / 1000.0
        model_device_seconds = sum(
            started.elapsed_time(finished)
            for started, finished in model_timings
        ) / 1000.0
        optimizer_device_seconds = (
            optimizer_started.elapsed_time(optimizer_finished) / 1000.0
        )
        if (
            telemetry is not None
            and int(state["steps"]) % telemetry_interval == 0
        ):
            current_report = estimator.report(rate_bin)
            _write_json_line(
                telemetry,
                {
                    "phase": "train",
                    "step": int(state["steps"]),
                    "seconds": float(state["training_seconds"]),
                    "loss": float(mean_loss.item()),
                    "reconstruction_loss": float(
                        mean_reconstruction.item()
                    ),
                    "indexer_distillation_loss": float(
                        mean_indexer_distillation.item()
                    ),
                    "mean_routed_interaction_fraction": (
                        None
                        if training.get("routed_interaction_relaxation")
                        is None
                        else float(mean_routed_fraction.item())
                    ),
                    "prefix_reconstruction_loss": {
                        str(prefix): float(
                            mean_prefix_losses[prefix - 1].item()
                        )
                        for prefix in range(
                            1,
                            content_tokens_per_document + 1,
                        )
                    },
                    "prefix_reconstruction_components": {
                        name: {
                            str(prefix): float(
                                mean_prefix_components[
                                    component,
                                    prefix - 1,
                                ].item()
                            )
                            for prefix in range(
                                1,
                                content_tokens_per_document + 1,
                            )
                        }
                        for component, name in enumerate(
                            (
                                "charbonnier",
                                "document_mean",
                                "document_rms",
                                "document_covariance",
                            )
                        )
                    },
                    "prefix_epsilon_support": {
                        name: {
                            str(prefix): float(
                                mean_prefix_support[
                                    component,
                                    prefix - 1,
                                ].item()
                            )
                            for prefix in range(
                                1,
                                content_tokens_per_document + 1,
                            )
                        }
                        for component, name in enumerate(
                            (
                                "weighted_auxiliary",
                                "encoder_nll",
                                "decoder_nll",
                                "information_projection",
                                "excess_nll",
                            )
                        )
                    },
                    "relative_quantization_error": float(
                        mean_quantization.item()
                    ),
                    "finite_scalar_factors": float(
                        finite_scalar_factors.item()
                    ),
                    "gradient_norm": float(gradient_norm.item()),
                    "finite_update": bool(finite_update.item()),
                    "token_rate": state["last_token_rate"],
                    "rate_bin": rate_bin,
                    "physical_microbatch_per_rank": physical_microbatch,
                    "gradient_accumulations": accumulations,
                    "effective_global_batch": effective_global_batch,
                    "learning_rate": learning_rate,
                    "decoder_contract": "causal_self_attention",
                    "step_seconds": step_seconds,
                    "device_stage_seconds": {
                        "coefficient_double_buffer": (
                            coefficient_device_seconds
                        ),
                        "model_forward_backward_and_reduction": (
                            model_device_seconds
                        ),
                        "optimizer_and_zero_grad": (
                            optimizer_device_seconds
                        ),
                    },
                    "training_examples_per_second": (
                        effective_global_batch / step_seconds
                    ),
                    "critical_batch": current_report.as_dict(),
                    "diloco": (
                        None if diloco is None else diloco.telemetry()
                    ),
                    "outer_update": outer_update,
                    "training_state": state,
                    "initial_strict_evaluation": initial_evaluation,
                },
            )

        if float(state["training_seconds"]) >= next_checkpoint_seconds:
            periodic_path = _checkpoint_path(
                configuration,
                kind="periodic",
                step=int(state["steps"]),
            )
            _save_evaluation_checkpoint(
                path=periodic_path,
                latest_path=_checkpoint_path(
                    configuration,
                    kind="latest_evaluation",
                    step=int(state["steps"]),
                ),
                codec=codec,
                estimator=estimator,
                training_state=state,
                configuration=configuration,
                rank=rank,
                world_size=world_size,
            )
            if telemetry is not None:
                _write_json_line(
                    telemetry,
                    {
                        "phase": "evaluation_checkpoint",
                        "step": int(state["steps"]),
                        "seconds": float(state["training_seconds"]),
                        "checkpoint": str(periodic_path),
                        "resume_capable": False,
                    },
                )
            next_checkpoint_seconds += checkpoint_interval

    coefficient_buffer.close()
    if progress is not None:
        progress.close()
    estimator.update_many(observation_buffer.drain(force=True))
    final_outer_updates = (
        diloco.finish(
            step_end=int(state["steps"]),
            example_end=int(state["images_seen"]),
        )
        if diloco is not None
        else ()
    )
    final_path = _checkpoint_path(
        configuration,
        kind="final",
        step=int(state["steps"]),
    )
    _save_checkpoint(
        path=final_path,
        codec=codec,
        optimizer=optimizer,
        estimator=estimator,
        training_state=state,
        configuration=configuration,
        rank=rank,
        world_size=world_size,
        device=device,
        checkpoint_role="final",
        diloco=diloco,
    )
    if telemetry is not None:
        _write_json_line(
            telemetry,
            {
                "phase": "final",
                "step": int(state["steps"]),
                "seconds": float(state["training_seconds"]),
                "training_state": state,
                "critical_batch_by_rate_bin": [
                    estimator.report(0).as_dict()
                ],
                "initial_strict_evaluation": initial_evaluation,
                "diloco": (
                    None if diloco is None else diloco.telemetry()
                ),
                "final_outer_updates": final_outer_updates,
                "final_checkpoint": str(final_path),
                "expected_final_strict_evaluation": str(
                    _resolve(
                        configuration["evaluation"][
                            "output_directory"
                        ]
                    )
                    / str(
                        configuration["evaluation"]["final_report"]
                    )
                ),
            },
        )
        telemetry.close()
    if world_size > 1:
        distributed.destroy_process_group()
    return final_path


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/mpsae_sm120_training.json",
    )
    parser.add_argument(
        "--prepare-initial-checkpoint",
        action="store_true",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--diloco-deployment", type=Path)
    parser.add_argument("--island")
    arguments = parser.parse_args()
    print(
        train(
            arguments.config,
            prepare_initial_checkpoint=(
                arguments.prepare_initial_checkpoint
            ),
            resume_override=arguments.resume,
            deployment_path=arguments.diloco_deployment,
            island_name=arguments.island,
        )
    )


if __name__ == "__main__":
    main()
