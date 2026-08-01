"""Train the Morton-causal LogSNRCat ablation on coefficient documents."""

from argparse import ArgumentParser
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.critical_batch import (  # noqa: E402
    CriticalBatchConfig,
    DeviceObservationBuffer,
    GradientCoordinateSketch,
    OnlineCriticalBatchEstimator,
    gradient_pair_statistics,
)
from codec.logsnrcat_ablation import build_logsnrcat_ablation  # noqa: E402
from src.data import (  # noqa: E402
    open_source,
    pack_documents,
    prepare_batch,
    prepare_morton_prefix_autoencoding,
    select_coefficient_target_prefix,
)
from src.dnn.modules import (  # noqa: E402
    coefficient_mse_reconstruction_losses,
    coefficient_reconstruction_losses,
)


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
CHECKPOINT_FORMAT = "logsnrcat_morton_training_v1"


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _configuration(path: Path) -> dict:
    configuration = json.loads(path.read_text())
    model_path = configuration.pop("model_configuration", None)
    if model_path is not None:
        model = json.loads(_resolve(model_path).read_text())
        model.update(configuration.get("model", {}))
        configuration["model"] = model
    return configuration


def _digest(configuration: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            configuration,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def _model_batch(coefficients, dtype: torch.dtype):
    return type(coefficients)(
        bricks=coefficients.bricks.to(dtype=dtype),
        geometry=coefficients.geometry,
        source_parameters=coefficients.source_parameters,
    )


class _FullCoefficientDoubleBuffer:
    """Prepare one heterogeneous coefficient batch ahead on another stream."""

    def __init__(
        self,
        source,
        *,
        dtype: torch.dtype,
        device: torch.device,
        maximum_blocks: int,
        context_fraction: float,
    ):
        self.source = source
        self.dtype = dtype
        self.device = device
        self.maximum_blocks = maximum_blocks
        self.context_fraction = context_fraction
        self.stream = torch.cuda.Stream(device=device)
        self.executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="logsnrcat-coefficients",
        )
        self.future: Future | None = None

    def submit(self, sample_keys: tuple[int, ...]) -> None:
        self.future = self.executor.submit(self._prepare, sample_keys)

    def _prepare(self, sample_keys: tuple[int, ...]):
        torch.cuda.set_device(self.device)
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.stream):
            started.record()
            model_input, target = prepare_morton_prefix_autoencoding(
                prepare_batch(self.source, sample_keys),
                maximum_blocks=self.maximum_blocks,
                context_fraction=self.context_fraction,
            )
            model_input = _model_batch(model_input, self.dtype)
            target = _model_batch(target, self.dtype)
            finished.record()
        return (model_input, target), started, finished

    def receive(self):
        batches, started, finished = self.future.result()
        consumer = torch.cuda.current_stream(self.device)
        consumer.wait_event(finished)
        for coefficients in batches:
            coefficients.bricks.record_stream(consumer)
            coefficients.document_offsets.record_stream(consumer)
            coefficients.layout_coordinates.record_stream(consumer)
        self.future = None
        return batches, (started, finished)

    def close(self) -> None:
        self.executor.shutdown(wait=True)


def _sample_keys(
    configuration: dict,
    *,
    images_seen: int,
    microbatch_index: int,
) -> tuple[int, ...]:
    training = configuration["training"]
    physical = int(training["physical_microbatch"])
    first = images_seen + microbatch_index * physical
    return tuple(
        int(training["sample_key_start"]) + first + lane
        for lane in range(physical)
    )


def _critical_configuration(configuration: dict) -> CriticalBatchConfig:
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


def _prefix_losses(output, target, configuration: dict):
    levels = tuple(
        int(level) - 1
        for level in configuration["training"]["reconstruction_levels"]
    )
    selected_reconstructions = tuple(
        select_coefficient_target_prefix(
            output.level_reconstructions[level],
            target,
        )
        for level in levels
    )
    reconstruction_documents = tuple(
        selected_reconstructions[level_index].document(document)
        for document in range(target.document_count)
        for level_index in range(len(levels))
    )
    target_documents = tuple(
        target.document(document)
        for document in range(target.document_count)
        for _ in levels
    )
    reconstruction = pack_documents(reconstruction_documents)
    repeated_target = pack_documents(target_documents)
    loss = configuration["loss"]
    if str(loss["name"]) == "coefficient_cumulative_mse":
        return coefficient_mse_reconstruction_losses(
            reconstruction,
            repeated_target,
            rates=len(levels),
        )
    return coefficient_reconstruction_losses(
        reconstruction,
        repeated_target,
        rates=len(levels),
        charbonnier_weight=float(loss["charbonnier_weight"]),
        charbonnier_epsilon=float(loss["charbonnier_epsilon"]),
        document_mean_weight=float(loss["document_mean_weight"]),
        document_rms_weight=float(loss["document_rms_weight"]),
        document_covariance_weight=float(
            loss["document_covariance_weight"]
        ),
    )


def _active_dimensions(configuration: dict, optimizer_updates: int) -> int:
    values = configuration["training"]
    ending = int(configuration["model"]["active_dimensions"])
    starting = int(values.get("active_dimensions_start", ending))
    anneal_steps = int(values.get("active_dimensions_anneal_steps", 0))
    if starting <= ending or anneal_steps <= 0:
        return ending
    progress = min(optimizer_updates / anneal_steps, 1.0)
    active = starting * ((ending / starting) ** progress)
    return max(round(active), ending)


def _optimizer(model: torch.nn.Module, configuration: dict):
    values = configuration["optimizer"]
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(values["learning_rate"]),
        betas=(float(values["beta1"]), float(values["beta2"])),
        eps=float(values["epsilon"]),
        weight_decay=float(values["weight_decay"]),
        fused=bool(values["fused"]),
    )


def _learning_rate(
    optimizer: torch.optim.Optimizer,
    configuration: dict,
    examples: int,
    optimizer_updates: int,
) -> float:
    values = configuration["optimizer"]
    maximum = float(values["learning_rate"])
    if str(values["schedule"]) == "source_onecycle":
        total = int(values["onecycle_total_updates"])
        warmup = max(1, round(total * float(values["onecycle_pct_start"])))
        initial = maximum / float(values["onecycle_div_factor"])
        final = initial / float(values["onecycle_final_div_factor"])
        if optimizer_updates < warmup:
            progress = optimizer_updates / warmup
            result = initial + 0.5 * (maximum - initial) * (
                1.0 - math.cos(math.pi * progress)
            )
        else:
            progress = min(
                (optimizer_updates - warmup) / max(1, total - warmup),
                1.0,
            )
            result = final + 0.5 * (maximum - final) * (
                1.0 + math.cos(math.pi * progress)
            )
    else:
        result = maximum * min(
            1.0,
            examples / float(values["warmup_examples"]),
        )
    for group in optimizer.param_groups:
        group["lr"] = result
    return result


def _gradient_state(model: torch.nn.Module):
    device = next(model.parameters()).device
    energy = torch.zeros((), dtype=torch.float32, device=device)
    finite = torch.ones((), dtype=torch.bool, device=device)
    for parameter in model.parameters():
        if parameter.grad is not None:
            gradient = parameter.grad.detach().float()
            energy = energy + gradient.square().sum()
            finite = finite & torch.isfinite(gradient).all()
    return energy.sqrt(), finite


def _checkpoint_path(configuration: dict, kind: str, step: int) -> Path:
    values = configuration["checkpoint"]
    directory = _resolve(values["directory"])
    name = (
        str(values["step_filename_pattern"]).format(step=step)
        if kind == "periodic"
        else str(values[f"{kind}_filename"])
    )
    return directory / name


def _save(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    estimator: OnlineCriticalBatchEstimator,
    state: dict,
    configuration: dict,
    role: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.pending-{os.getpid()}")
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "checkpoint_role": role,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "critical_batch_state": estimator.state_dict(),
            "training_state": dict(state),
            "configuration": configuration,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state(),
            },
        },
        temporary,
    )
    os.replace(temporary, path)


def _initial_state() -> dict:
    return {
        "steps": 0,
        "images_seen": 0,
        "microbatches": 0,
        "optimizer_updates": 0,
        "training_seconds": 0.0,
    }


def train(
    configuration_path: Path,
    *,
    prepare_initial_checkpoint: bool,
    resume_path: Path | None,
) -> Path:
    configuration = _configuration(configuration_path)
    device = torch.device(str(configuration["runtime"]["device"]))
    torch.cuda.set_device(device)
    runtime = configuration["runtime"]
    random.seed(int(runtime["python_seed"]))
    np.random.seed(int(runtime["numpy_seed"]))
    torch.manual_seed(int(runtime["torch_seed"]))
    torch.cuda.manual_seed(int(runtime["cuda_seed"]))
    torch.backends.cuda.matmul.allow_tf32 = bool(runtime["allow_tf32"])
    torch.set_float32_matmul_precision(
        str(runtime["float32_matmul_precision"])
    )

    checkpoint = None
    if resume_path is not None:
        checkpoint = torch.load(
            resume_path,
            map_location="cpu",
            weights_only=False,
        )
        if checkpoint["format"] != CHECKPOINT_FORMAT:
            raise RuntimeError(f"unsupported checkpoint {resume_path}")
        if _digest(checkpoint["configuration"]) != _digest(configuration):
            raise RuntimeError("checkpoint configuration differs")
    state = (
        dict(checkpoint["training_state"])
        if checkpoint is not None
        else _initial_state()
    )
    data = configuration["data"]
    source = open_source(
        str(data["source"]),
        config=data["config"],
        device=device,
    )
    model_values = configuration["model"]
    dtype = DTYPES[str(model_values["dtype"])]
    model = build_logsnrcat_ablation(
        model_values,
        device=device,
        dtype=dtype,
    )
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"], strict=True)
    model.prepare_compiled_execution_().train()
    optimizer = _optimizer(model, configuration)
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    critical_config = _critical_configuration(configuration)
    estimator = (
        OnlineCriticalBatchEstimator.from_state_dict(
            checkpoint["critical_batch_state"]
        )
        if checkpoint is not None
        else OnlineCriticalBatchEstimator(critical_config)
    )
    observation_buffer = DeviceObservationBuffer(critical_config)
    sketch = GradientCoordinateSketch(
        model.parameters(),
        coordinates=critical_config.sketch_coordinates,
        seed=critical_config.sketch_seed,
    )

    initial_path = _checkpoint_path(configuration, "initial", 0)
    if prepare_initial_checkpoint:
        _save(
            initial_path,
            model=model,
            optimizer=optimizer,
            estimator=estimator,
            state=state,
            configuration=configuration,
            role="initial",
        )
        return initial_path

    initial_report = (
        _resolve(configuration["evaluation"]["output_directory"])
        / "initial"
        / "eval.json"
    )
    initial_report.read_bytes()
    telemetry_path = _resolve(configuration["telemetry"]["path"])
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    telemetry = telemetry_path.open(
        "a" if checkpoint is not None else "w",
        encoding="utf-8",
    )
    telemetry.write(
        json.dumps(
            {
                "phase": "initial",
                "configuration": str(configuration_path),
                "configuration_sha256": _digest(configuration),
                "parameters": sum(
                    parameter.numel() for parameter in model.parameters()
                ),
                "training_state": state,
            },
            sort_keys=True,
        )
        + "\n"
    )
    telemetry.flush()

    physical = int(configuration["training"]["physical_microbatch"])
    first_keys = _sample_keys(
        configuration,
        images_seen=int(state["images_seen"]),
        microbatch_index=0,
    )
    task = configuration["task"]
    first_input, first_target = prepare_morton_prefix_autoencoding(
        prepare_batch(source, first_keys),
        maximum_blocks=int(task["encoder_context_maximum_blocks"]),
        context_fraction=float(task["encoder_context_fraction"]),
    )
    first_input = _model_batch(first_input, dtype)
    first_target = _model_batch(first_target, dtype)
    warmup_started = time.perf_counter()
    for _ in range(2):
        output = model(
            first_input,
            active_dimensions=_active_dimensions(
                configuration,
                int(state["optimizer_updates"]),
            ),
        )
        loss = _prefix_losses(output, first_target, configuration)
        loss.total.mean().backward()
        optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    telemetry.write(
        json.dumps(
            {
                "phase": "kernel_warmup",
                "seconds": time.perf_counter() - warmup_started,
                "documents": first_input.document_count,
            },
            sort_keys=True,
        )
        + "\n"
    )
    telemetry.flush()

    buffer = _FullCoefficientDoubleBuffer(
        source,
        dtype=dtype,
        device=device,
        maximum_blocks=int(task["encoder_context_maximum_blocks"]),
        context_fraction=float(task["encoder_context_fraction"]),
    )
    cached_batches = (first_input, first_target)
    cached_keys = first_keys
    run_started = time.perf_counter()
    carried_seconds = float(state["training_seconds"])
    maximum_seconds = float(
        configuration["training"]["maximum_training_seconds"]
    )
    checkpoint_interval = float(
        configuration["checkpoint"]["save_every_training_seconds"]
    )
    next_checkpoint = (
        math.floor(carried_seconds / checkpoint_interval) + 1
    ) * checkpoint_interval
    maximum_accumulations = int(
        configuration["training"]["maximum_accumulation_steps"]
    )

    while float(state["training_seconds"]) < maximum_seconds:
        step_started = time.perf_counter()
        report = estimator.report(0)
        accumulations = min(
            maximum_accumulations,
            max(1, math.ceil(report.target_effective_batch / physical)),
        )
        effective_batch = accumulations * physical
        optimizer.zero_grad(set_to_none=True)
        totals = None
        first_gradient = None
        pair_statistics = None
        coefficient_timings = []
        model_timings = []

        for microbatch in range(accumulations):
            executing_input, executing_target = cached_batches
            executing_keys = cached_keys
            next_images_seen = (
                int(state["images_seen"])
                if microbatch + 1 < accumulations
                else int(state["images_seen"]) + effective_batch
            )
            next_microbatch = (
                microbatch + 1 if microbatch + 1 < accumulations else 0
            )
            next_keys = _sample_keys(
                configuration,
                images_seen=next_images_seen,
                microbatch_index=next_microbatch,
            )
            buffer.submit(next_keys)
            model_started = torch.cuda.Event(enable_timing=True)
            model_finished = torch.cuda.Event(enable_timing=True)
            model_started.record()
            active_dimensions = _active_dimensions(
                configuration,
                int(state["optimizer_updates"]),
            )
            output = model(
                executing_input,
                active_dimensions=active_dimensions,
            )
            losses = _prefix_losses(output, executing_target, configuration)
            (losses.total.mean() / accumulations).backward()
            model_finished.record()
            cached_batches, coefficient_timing = buffer.receive()
            cached_keys = next_keys
            coefficient_timings.append(coefficient_timing)
            model_timings.append((model_started, model_finished))
            totals = (
                torch.stack(
                    (
                        losses.total,
                        losses.charbonnier,
                        losses.document_mean,
                        losses.document_rms,
                        losses.document_covariance,
                    )
                ).detach().float()
                if totals is None
                else totals
                + torch.stack(
                    (
                        losses.total,
                        losses.charbonnier,
                        losses.document_mean,
                        losses.document_rms,
                        losses.document_covariance,
                    )
                ).detach().float()
            )
            if microbatch == 0:
                first_gradient = sketch.read()
            elif microbatch == 1:
                pair_statistics = gradient_pair_statistics(
                    first_gradient,
                    sketch.read(),
                    microbatch_examples=physical,
                    gradient_multiplier=(
                        accumulations * sketch.sum_estimator_multiplier
                    ),
                )
        gradient_norm, finite = _gradient_state(model)
        learning_rate = _learning_rate(
            optimizer,
            configuration,
            int(state["images_seen"]) + effective_batch,
            int(state["optimizer_updates"]),
        )
        if bool(finite.item()):
            optimizer.step()
            state["optimizer_updates"] = int(
                state["optimizer_updates"]
            ) + 1
        optimizer.zero_grad(set_to_none=True)
        if pair_statistics is not None:
            observation_buffer.append(
                pair_statistics,
                rate_bins=0,
                clipped=False,
            )
        estimator.update_many(observation_buffer.drain())

        state["steps"] = int(state["steps"]) + 1
        state["images_seen"] = int(state["images_seen"]) + effective_batch
        state["microbatches"] = int(state["microbatches"]) + accumulations
        state["training_seconds"] = (
            carried_seconds + time.perf_counter() - run_started
        )
        torch.cuda.synchronize(device)
        step_seconds = time.perf_counter() - step_started
        model_seconds = sum(
            started.elapsed_time(finished)
            for started, finished in model_timings
        ) / 1000.0
        coefficient_seconds = sum(
            started.elapsed_time(finished)
            for started, finished in coefficient_timings
        ) / 1000.0
        mean = totals / accumulations
        levels = configuration["training"]["reconstruction_levels"]
        telemetry.write(
            json.dumps(
                {
                    "phase": "train",
                    "step": int(state["steps"]),
                    "seconds": float(state["training_seconds"]),
                    "loss": float(mean[0].mean().item()),
                    "prefix_reconstruction_loss": {
                        str(level): float(mean[0, index].item())
                        for index, level in enumerate(levels)
                    },
                    "prefix_reconstruction_components": {
                        name: {
                            str(level): float(mean[component, index].item())
                            for index, level in enumerate(levels)
                        }
                        for component, name in enumerate(
                            (
                                "total",
                                "charbonnier",
                                "document_mean",
                                "document_rms",
                                "document_covariance",
                            )
                        )
                    },
                    "sample_keys": list(executing_keys),
                    "gradient_norm": float(gradient_norm.item()),
                    "finite_update": bool(finite.item()),
                    "learning_rate": learning_rate,
                    "active_dimensions": active_dimensions,
                    "gradient_accumulations": accumulations,
                    "effective_global_batch": effective_batch,
                    "step_seconds": step_seconds,
                    "training_examples_per_second": (
                        effective_batch / step_seconds
                    ),
                    "device_stage_seconds": {
                        "coefficient_double_buffer": coefficient_seconds,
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

        if float(state["training_seconds"]) >= next_checkpoint:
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
                role="periodic_evaluation",
            )
            next_checkpoint += checkpoint_interval

    buffer.close()
    telemetry.close()
    final = _checkpoint_path(configuration, "final", int(state["steps"]))
    _save(
        final,
        model=model,
        optimizer=optimizer,
        estimator=estimator,
        state=state,
        configuration=configuration,
        role="final",
    )
    return final


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prepare-initial-checkpoint", action="store_true")
    parser.add_argument("--resume", type=Path)
    arguments = parser.parse_args()
    print(
        train(
            arguments.config.expanduser().resolve(),
            prepare_initial_checkpoint=arguments.prepare_initial_checkpoint,
            resume_path=(
                None
                if arguments.resume is None
                else arguments.resume.expanduser().resolve()
            ),
        )
    )


if __name__ == "__main__":
    main()
