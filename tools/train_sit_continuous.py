"""Distributed coefficient-native training for continuous Morton-causal SIT."""

from argparse import ArgumentParser
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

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
from codec.compiled_execution import compile_codec_model  # noqa: E402
from codec.async_inference_checkpoint import (  # noqa: E402
    AsyncInferenceCheckpointWriter,
    checkpoint_evaluation_callback,
)
from de_fault_transformer.train import (  # noqa: E402
    OverlappedGradientAccumulator,
)
from de_fault_transformer.optimizer import FP32MasterAdamW  # noqa: E402
from codec.diloco import DiLoCoIsland  # noqa: E402
from codec.gradient_geometry import gradient_geometry_report  # noqa: E402
from src.terminal_host import terminal_host_values  # noqa: E402
from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    load_configuration,
)
from codec.sit_reference_oracle import (  # noqa: E402
    CHECKPOINT_FORMAT,
    build_reference_codec,
    prepare_decoder_execution,
)
from src.data import (  # noqa: E402
    EpsilonTreeDistribution,
    ScaleFSQLikelihoodLosses,
    SpectralAutoencodingDataModule,
    add_epsilon_tree_distributions,
    compare_epsilon_tree_distributions,
    epsilon_tree_distribution,
    open_spectral_autoencoding_data_module,
    reconstructed_epsilon_successor_targets,
    spectral_reconstruction_loss_components,
    spectral_reconstruction_losses,
)
from src.losses import epsilon_successor_losses  # noqa: E402


def _add_tree_distribution_pairs(
    accumulated: dict[
        str,
        tuple[EpsilonTreeDistribution, EpsilonTreeDistribution],
    ],
    observed: dict[
        str,
        tuple[EpsilonTreeDistribution, EpsilonTreeDistribution],
    ],
) -> None:
    for name, (target, reconstruction) in observed.items():
        if name not in accumulated:
            accumulated[name] = (target, reconstruction)
            continue
        previous_target, previous_reconstruction = accumulated[name]
        accumulated[name] = (
            add_epsilon_tree_distributions(previous_target, target),
            add_epsilon_tree_distributions(
                previous_reconstruction,
                reconstruction,
            ),
        )


def _epsilon_tree_observations(
    predictions: tuple[torch.Tensor, ...],
    training_context: dict[str, object],
    configuration: dict[str, object],
) -> dict[
    str,
    tuple[EpsilonTreeDistribution, EpsilonTreeDistribution],
]:
    """Measure target/reconstruction tree laws for each opaque mixture arm."""

    telemetry_configuration = configuration["telemetry"].get(
        "epsilon_tree_distribution"
    )
    if telemetry_configuration is None:
        return {}
    target = training_context["epsilon_successor_targets"]
    epsilon_configuration = configuration["data"][
        "epsilon_successor_targets"
    ]
    reconstruction = reconstructed_epsilon_successor_targets(
        predictions,
        training_context,
        relative_epsilons=tuple(
            float(value)
            for value in epsilon_configuration["relative_epsilons"]
        ),
        normalization_epsilon=float(
            epsilon_configuration["normalization_epsilon"]
        ),
    )
    source_parameters = training_context["source_parameters"]
    names = tuple(
        str(getattr(parameters, "mixture_member", "unmixed"))
        for parameters in source_parameters
    )
    groups = ("all", *tuple(sorted(set(names))))
    result = {}
    for name in groups:
        selection = (
            None
            if name == "all"
            else torch.tensor(
                tuple(item == name for item in names),
                dtype=torch.bool,
                device=target.mask_ids.device,
            )
        )
        arguments = {
            "relative_epsilon": float(
                telemetry_configuration["relative_epsilon"]
            ),
            "histogram_bins": int(
                telemetry_configuration["histogram_bins"]
            ),
            "document_selection": selection,
        }
        result[name] = (
            epsilon_tree_distribution(target, **arguments),
            epsilon_tree_distribution(reconstruction, **arguments),
        )
    return result


def _serialize_tree_comparison(
    distributions: tuple[
        EpsilonTreeDistribution,
        EpsilonTreeDistribution,
    ],
) -> dict[str, object]:
    compared = compare_epsilon_tree_distributions(*distributions)
    feature_names = (
        "occupied_row_fraction",
        "occupied_successor_fraction",
        "conditional_live_arity",
        "deepest_occupied_scale_fraction",
    )
    return {
        "document_count": float(compared["document_count"]),
        "target_feature_means": {
            name: float(value)
            for name, value in zip(
                feature_names,
                compared["target_feature_means"],
                strict=True,
            )
        },
        "reconstruction_feature_means": {
            name: float(value)
            for name, value in zip(
                feature_names,
                compared["reconstruction_feature_means"],
                strict=True,
            )
        },
        "target_scale_occupied_row_fraction": [
            float(value)
            for value in compared["target_scale_occupied_row_fraction"]
        ],
        "reconstruction_scale_occupied_row_fraction": [
            float(value)
            for value in compared[
                "reconstruction_scale_occupied_row_fraction"
            ]
        ],
        "scale_occupancy_l1": float(compared["scale_occupancy_l1"]),
        "occupied_row_js_nats": float(
            compared["occupied_row_js_nats"]
        ),
        "occupied_row_wasserstein": float(
            compared["occupied_row_wasserstein"]
        ),
        "occupied_successor_js_nats": float(
            compared["occupied_successor_js_nats"]
        ),
        "conditional_arity_js_nats": float(
            compared["conditional_arity_js_nats"]
        ),
        "target_occupied_row_histogram": [
            float(value)
            for value in compared["target_occupied_row_histogram"]
        ],
        "reconstruction_occupied_row_histogram": [
            float(value)
            for value in compared[
                "reconstruction_occupied_row_histogram"
            ]
        ],
    }


def _metadata_token_partition(model, token_ids: torch.Tensor) -> dict[str, int]:
    """Separate fixed framing, selected RVQ stages, and exact residuals."""

    layout = model.encoder.metadata_rvq.token_layout
    first_stage_token = (
        layout.exact_coordinate_digit_offset
        if not layout.stage_offsets
        else layout.stage_offsets[0]
    )
    stage_tokens = token_ids.ge(first_stage_token) & token_ids.lt(
        layout.exact_coordinate_digit_offset
    )
    exact_residual_tokens = token_ids.ge(
        layout.exact_coordinate_digit_offset
    )
    stage_count = int(stage_tokens.sum())
    residual_count = int(exact_residual_tokens.sum())
    return {
        "framing": token_ids.numel() - stage_count - residual_count,
        "stages": stage_count,
        "exact_residual": residual_count,
    }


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


def _position_loss_statistics(rows: torch.Tensor) -> torch.Tensor:
    """Reduce a physically present FSQ row span for telemetry."""

    if rows.numel() == 0:
        return rows.new_zeros(3)
    return torch.stack(
        (rows.mean(), rows.square().mean().sqrt(), rows.max())
    )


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

    def submit(
        self,
        keys: tuple[int, ...],
    ) -> None:
        stream = self.streams[self.submissions % len(self.streams)]
        self.futures.append(
            self.executor.submit(
                self._prepare,
                keys,
                stream,
            )
        )
        self.submissions += 1

    def _prepare(
        self,
        keys: tuple[int, ...],
        stream: torch.cuda.Stream,
    ):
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
        prepared, _ = batch
        encoder_tensors, training_context = prepared
        self._record_tensor_values(encoder_tensors, consumer)
        self._record_tensor_values(training_context, consumer)
        return batch, (started, finished)

    def _record_tensor_values(
        self,
        value: object,
        consumer: torch.cuda.Stream,
    ) -> None:
        if isinstance(value, torch.Tensor):
            value.record_stream(consumer)
        elif isinstance(value, dict):
            for item in value.values():
                self._record_tensor_values(item, consumer)
        elif isinstance(value, (tuple, list)):
            for item in value:
                self._record_tensor_values(item, consumer)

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
        temporary = path.with_name(f"{path.name}.streaming")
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
    runtime = configuration["runtime"]
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank_cpu_affinity = tuple(
        int(value)
        for value in runtime["cpu_affinity_by_local_rank"][local_rank]
    )
    os.sched_setaffinity(0, rank_cpu_affinity)
    torch.set_num_threads(
        int(runtime["intraop_threads_by_local_rank"][local_rank])
    )
    torch.set_num_interop_threads(int(runtime["interop_threads"]))
    deployment = _diloco_deployment(deployment_path, island_name)
    rank, world_size, device = _distributed_context(configuration)
    diloco_configuration = configuration["diloco"]
    diloco_enabled = (
        diloco_configuration is not None
        and bool(diloco_configuration["enabled"])
        and not prepare_initial_checkpoint
    )
    island_id = int(deployment["island_id"]) if diloco_enabled else 0
    island_count = int(deployment["island_count"]) if diloco_enabled else 1
    runtime = configuration["runtime"]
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
    initial_prepared = data_module.prepare(initial_keys)
    initial_encoder_tensors, initial_training_context = initial_prepared
    patch_dimensions = tuple(
        int(values.shape[-1])
        for values in initial_encoder_tensors[0]
    )
    model = build_reference_codec(
        model_values,
        patch_dimensions,
        device=device,
        dtype=dtype,
    )
    if (
        checkpoint is None
        and model.config.metadata_rvq_data_supported_initialization
    ):
        if rank == 0:
            model.initialize_metadata_rvq_from_rows_(
                initial_encoder_tensors[3]
            )
        if world_size > 1:
            for codebook in model.encoder.metadata_rvq.codebooks:
                distributed.broadcast(codebook.data, src=0)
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
    torch._dynamo.utils.counters.clear()
    compile_codec_model(model, configuration)
    gradient_reduction_configuration = configuration["distributed"][
        "gradient_reduction"
    ]
    synchronizer = OverlappedGradientAccumulator(
        model.parameters(),
        world_size=world_size,
        reduction_dtype=DTYPES[
            str(gradient_reduction_configuration["dtype"])
        ],
        overlap_final_backward={
            "blocking_allreduce": False,
            "final_backward_bucket_allreduce": True,
        }[str(gradient_reduction_configuration["mode"])],
        bucket_bytes=int(
            gradient_reduction_configuration["bucket_megabytes"]
        )
        * 1024
        * 1024,
    )
    optimizer = FP32MasterAdamW(
        model,
        synchronizer.gradients(),
        lr=float(configuration["optimizer"]["learning_rate"]),
        betas=(
            float(configuration["optimizer"]["beta1"]),
            float(configuration["optimizer"]["beta2"]),
        ),
        eps=float(configuration["optimizer"]["epsilon"]),
        weight_decay=float(configuration["optimizer"]["weight_decay"]),
    )
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        estimator = OnlineCriticalBatchEstimator.from_state_dict(
            checkpoint["critical_batch_state"]
        )
        state = dict(checkpoint["training_state"])
    diloco = (
        DiLoCoIsland(
            optimizer.master_parameters,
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
        and checkpoint["diloco_state"] is not None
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

    sketch = GradientCoordinateSketch(
        model.parameters(),
        coordinates=critical.sketch_coordinates,
        seed=critical.sketch_seed,
    )
    observations = DeviceObservationBuffer(critical)
    loss_configuration = configuration["loss"]
    epsilon_successor_configuration = configuration[
        "auxiliary_losses"
    ]["epsilon_successor"]
    metadata_rvq_fit_loss_weight = (
        model.config.metadata_rvq_fit_loss_weight
    )

    warmup_started = time.perf_counter()
    initial_encoded = model.encode_with_auxiliary(initial_encoder_tensors)
    initial_encoding = initial_encoded.encoding
    initial_metadata_token_partition = _metadata_token_partition(
        model,
        initial_encoding.metadata_token_ids,
    )
    (
        initial_decoder_tensors,
        initial_decoder_context,
    ) = prepare_decoder_execution(model, initial_encoding)
    output = model(initial_encoding, initial_decoder_tensors)
    losses = spectral_reconstruction_losses(
        output.decoding.scale_values,
        initial_training_context,
        configuration=loss_configuration,
        accumulation_dtype=DTYPES[
            str(loss_configuration["accumulation_dtype"])
        ],
    )
    initial_epsilon_successor_losses = None
    if epsilon_successor_configuration is not None:
        initial_epsilon_successor_targets = initial_training_context[
            "epsilon_successor_targets"
        ]
        initial_epsilon_successor_predictions = (
            model.predict_epsilon_successors(
                initial_encoded,
                output.decoding,
                initial_decoder_tensors,
                initial_epsilon_successor_targets.conditions,
            )
        )
        initial_epsilon_successor_losses = epsilon_successor_losses(
            initial_epsilon_successor_predictions.teacher_logits,
            initial_epsilon_successor_predictions.student_logits,
            initial_epsilon_successor_predictions.decoder_logits,
            initial_epsilon_successor_targets.mask_ids,
            initial_epsilon_successor_targets.validity,
            initial_epsilon_successor_targets.rate_ids,
            initial_epsilon_successor_targets.rate_count,
            teacher_weight=float(
                epsilon_successor_configuration["teacher_weight"]
            ),
            student_weight=float(
                epsilon_successor_configuration["student_weight"]
            ),
            decoder_weight=float(
                epsilon_successor_configuration["decoder_weight"]
            ),
            information_gap_weight=float(
                epsilon_successor_configuration[
                    "information_gap_weight"
                ]
            ),
            accumulation_dtype=DTYPES[
                str(
                    epsilon_successor_configuration[
                        "accumulation_dtype"
                    ]
                )
            ],
        )
    (
        losses.total.mean()
        + (
            0.0
            if initial_epsilon_successor_losses is None
            else initial_epsilon_successor_losses.total
        )
        + metadata_rvq_fit_loss_weight
        * initial_encoding.metadata_rvq_fit_loss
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
                        terminal_host_values(offsets.diff())
                        for offsets in initial_training_context[
                            "scale_document_offsets"
                        ]
                    ],
                    "diagnostic_source_live_sequence_rows": int(
                        initial_encoder_tensors[1][-1]
                    ),
                    "diagnostic_source_execution_rows": int(
                        initial_decoder_context[
                            "decoder_geometry"
                        ].positions.shape[0]
                    ),
                    "initial_literal_metadata_token_counts": (
                        terminal_host_values(
                            initial_encoding.metadata_document_offsets.diff()
                        )
                    ),
                    "initial_literal_metadata_tokens": int(
                        initial_encoding.metadata_token_ids.numel()
                    ),
                    "initial_metadata_descriptor_rows": int(
                        initial_encoder_tensors[3].shape[0]
                    ),
                    "initial_metadata_framing_tokens": (
                        initial_metadata_token_partition["framing"]
                    ),
                    "initial_metadata_stage_tokens": (
                        initial_metadata_token_partition["stages"]
                    ),
                    "initial_metadata_exact_residual_tokens": (
                        initial_metadata_token_partition[
                            "exact_residual"
                        ]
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
    cached = (initial_prepared, initial_keys)
    next_prefetch_image_offset = (
        initial_image_offset + physical * world_size
    )
    for _ in range(prefetch_depth):
        prefetch.submit(
            _sample_keys(
                configuration,
                images_seen=next_prefetch_image_offset,
                microbatch_index=0,
                rank=rank,
                world_size=world_size,
                island_id=island_id,
                island_count=island_count,
            ),
        )
        next_prefetch_image_offset += physical * world_size
    carried_seconds = float(state["training_seconds"])
    run_started = time.perf_counter()
    maximum_seconds = float(
        configuration["training"]["maximum_training_seconds"]
    )
    checkpoint_interval = float(
        configuration["checkpoint"]["save_every_training_seconds"]
    )
    next_checkpoint = (
        math.floor(carried_seconds / checkpoint_interval) + 1
    ) * checkpoint_interval
    intermittent_configuration = configuration["evaluation"]["intermittent"]
    intermittent_island = island_id in tuple(
        int(value) for value in intermittent_configuration["island_ids"]
    )
    intermittent_writer = (
        AsyncInferenceCheckpointWriter(
            model,
            device=device,
            after_save=(
                checkpoint_evaluation_callback(
                    project_root=ROOT,
                    device=str(intermittent_configuration["device"]),
                    cuda_visible_devices=str(
                        intermittent_configuration[
                            "cuda_visible_devices"
                        ]
                    ),
                    cpu_affinity=tuple(
                        int(value)
                        for value in intermittent_configuration[
                            "cpu_affinity"
                        ]
                    ),
                    intraop_threads=int(
                        intermittent_configuration["intraop_threads"]
                    ),
                    profile=str(intermittent_configuration["profile"]),
                    last_complete_scales=int(
                        intermittent_configuration["last_complete_scales"]
                    ),
                )
                if bool(intermittent_configuration["enabled"])
                else None
            ),
        )
        if rank == 0 and intermittent_island
        else None
    )
    minimum_accumulations = int(
        configuration["training"]["minimum_accumulation_steps"]
    )
    maximum_accumulations = int(
        configuration["training"]["maximum_accumulation_steps"]
    )
    structured_statistics_interval = int(
        configuration["training"][
            "structured_statistics_every_optimizer_steps"
        ]
    )
    structured_statistics = None

    while float(state["training_seconds"]) < maximum_seconds:
        step_started = time.perf_counter()
        compiler_counters_before = _compiler_counters()
        target_batch = estimator.report(0).target_effective_batch
        if world_size > 1:
            target_tensor = torch.tensor(target_batch, device=device)
            distributed.broadcast(target_tensor, src=0)
            target_batch = int(target_tensor.item())
        accumulations = min(
            maximum_accumulations,
            max(
                minimum_accumulations,
                math.ceil(
                    target_batch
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
        metadata_descriptor_row_total = 0
        metadata_framing_token_total = 0
        metadata_stage_token_total = 0
        metadata_exact_residual_token_total = 0
        epsilon_successor_totals = None
        epsilon_successor_gap_by_rate_totals = None
        epsilon_tree_distribution_totals = {}

        for microbatch in range(accumulations):
            prepared, sample_keys = cached
            encoder_tensors, training_context = prepared
            step_sample_keys.extend(sample_keys)
            synchronizer.begin_microbatch(
                final=microbatch == accumulations - 1
            )
            model_started = torch.cuda.Event(enable_timing=True)
            model_finished = torch.cuda.Event(enable_timing=True)
            model_started.record()
            encoded = model.encode_with_auxiliary(encoder_tensors)
            encoding = encoded.encoding
            decoder_tensors, _decoder_context = (
                prepare_decoder_execution(model, encoding)
            )
            output = model(encoding, decoder_tensors)
            losses = spectral_reconstruction_losses(
                output.decoding.scale_values,
                training_context,
                configuration=loss_configuration,
                accumulation_dtype=DTYPES[
                    str(loss_configuration["accumulation_dtype"])
                ],
            )
            successor_losses = None
            if epsilon_successor_configuration is not None:
                successor_targets = training_context[
                    "epsilon_successor_targets"
                ]
                successor_predictions = model.predict_epsilon_successors(
                    encoded,
                    output.decoding,
                    decoder_tensors,
                    successor_targets.conditions,
                )
                successor_losses = epsilon_successor_losses(
                    successor_predictions.teacher_logits,
                    successor_predictions.student_logits,
                    successor_predictions.decoder_logits,
                    successor_targets.mask_ids,
                    successor_targets.validity,
                    successor_targets.rate_ids,
                    successor_targets.rate_count,
                    teacher_weight=float(
                        epsilon_successor_configuration[
                            "teacher_weight"
                        ]
                    ),
                    student_weight=float(
                        epsilon_successor_configuration[
                            "student_weight"
                        ]
                    ),
                    decoder_weight=float(
                        epsilon_successor_configuration[
                            "decoder_weight"
                        ]
                    ),
                    information_gap_weight=float(
                        epsilon_successor_configuration[
                            "information_gap_weight"
                        ]
                    ),
                    accumulation_dtype=DTYPES[
                        str(
                            epsilon_successor_configuration[
                                "accumulation_dtype"
                            ]
                        )
                    ],
                )
            (
                losses.total.mean()
                + (
                    0.0
                    if successor_losses is None
                    else successor_losses.total
                )
                + metadata_rvq_fit_loss_weight
                * encoding.metadata_rvq_fit_loss
            ).div(accumulations).backward()
            metadata_rvq_fit_total = (
                metadata_rvq_fit_total
                + encoding.metadata_rvq_fit_loss.detach().float()
            )
            literal_metadata_token_total += int(
                encoding.metadata_token_ids.numel()
            )
            metadata_partition = _metadata_token_partition(
                model,
                encoding.metadata_token_ids,
            )
            metadata_framing_token_total += metadata_partition["framing"]
            metadata_stage_token_total += metadata_partition["stages"]
            metadata_exact_residual_token_total += metadata_partition[
                "exact_residual"
            ]
            metadata_descriptor_row_total += int(
                encoder_tensors[3].shape[0]
            )
            if successor_losses is not None:
                successor_values = torch.stack(
                    (
                        successor_losses.total,
                        successor_losses.teacher_nll,
                        successor_losses.student_nll,
                        successor_losses.decoder_nll,
                        successor_losses.information_gap,
                        successor_losses.teacher_perplexity,
                        successor_losses.teacher_accuracy,
                        successor_losses.student_perplexity,
                        successor_losses.student_accuracy,
                        successor_losses.predicted_live_fraction,
                        successor_losses.target_live_fraction,
                        successor_losses.student_live_precision,
                        successor_losses.student_live_recall,
                        successor_losses.student_mask_distribution_js,
                        successor_losses.decoder_perplexity,
                        successor_losses.decoder_accuracy,
                    )
                ).detach().float()
                epsilon_successor_totals = (
                    successor_values
                    if epsilon_successor_totals is None
                    else epsilon_successor_totals + successor_values
                )
                epsilon_successor_gap_by_rate_totals = (
                    successor_losses.information_gap_by_rate.detach().float()
                    if epsilon_successor_gap_by_rate_totals is None
                    else epsilon_successor_gap_by_rate_totals
                    + successor_losses.information_gap_by_rate.detach().float()
                )
            _add_tree_distribution_pairs(
                epsilon_tree_distribution_totals,
                _epsilon_tree_observations(
                    output.decoding.scale_values,
                    training_context,
                    configuration,
                ),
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
            prefetch.submit(
                _sample_keys(
                    configuration,
                    images_seen=next_prefetch_image_offset,
                    microbatch_index=0,
                    rank=rank,
                    world_size=world_size,
                    island_id=island_id,
                    island_count=island_count,
                ),
            )
            next_prefetch_image_offset += physical * world_size
            model_timings.append((model_started, model_finished))
            preparation_timings.append(timing)
            loss_components = spectral_reconstruction_loss_components(losses)
            loss_component_names = tuple(
                name for name, _ in loss_components
            )
            values = torch.stack(
                tuple(value for _, value in loss_components)
            ).detach().float()
            totals = values if totals is None else totals + values
            if isinstance(losses, ScaleFSQLikelihoodLosses):
                statistics = torch.stack(tuple(
                    _position_loss_statistics(rows)
                    for rows in losses.position_nll
                )).detach().float()
                position_statistics = (
                    statistics
                    if position_statistics is None
                    else position_statistics + statistics
                )

        synchronizer.finish()
        gradient_norm, finite = synchronizer.norm_and_finiteness()
        finite_tensor = finite.to(torch.int32)
        if world_size > 1:
            distributed.all_reduce(
                finite_tensor,
                op=distributed.ReduceOp.MIN,
            )
        gradient_status = terminal_host_values(
            torch.stack((gradient_norm, finite_tensor.to(torch.float32)))
        )
        gradient_norm_value = float(gradient_status[0])
        finite_update = bool(gradient_status[1])
        gradient_geometry = None
        geometry_configuration = configuration["telemetry"][
            "gradient_geometry"
        ]
        geometry_steps = (
            ()
            if geometry_configuration is None
            else tuple(
                int(value)
                for value in geometry_configuration["record_steps"]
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
                    terminal_host_values(global_keys)
                )
        learning_rate = _learning_rate(
            optimizer,
            configuration,
            int(state["optimizer_updates"]),
        )
        global_batch = accumulations * physical * world_size
        if finite_update:
            optimizer.step()
            state["optimizer_updates"] = int(state["optimizer_updates"]) + 1
            if (
                int(state["optimizer_updates"]) - 1
            ) % structured_statistics_interval == 0:
                structured_statistics = optimizer.structured_statistics()
            adoption = (
                diloco.maybe_exchange(
                    step_end=int(state["optimizer_updates"]),
                    example_end=int(state["images_seen"]) + global_batch,
                )
                if diloco is not None
                else None
            )
            if adoption is not None:
                optimizer.apply_master_deltas_(adoption.parameter_deltas)
            outer_update = None if adoption is None else adoption.telemetry
        else:
            adoption = None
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
        state["training_seconds"] = (
            carried_seconds + time.perf_counter() - run_started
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
        mean_epsilon_successor = (
            None
            if epsilon_successor_totals is None
            else epsilon_successor_totals / accumulations
        )
        mean_epsilon_successor_gap_by_rate = (
            None
            if epsilon_successor_gap_by_rate_totals is None
            else epsilon_successor_gap_by_rate_totals / accumulations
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
                            + (
                                0.0
                                if mean_epsilon_successor is None
                                else mean_epsilon_successor[0]
                            )
                            + metadata_rvq_fit_loss_weight
                            * mean_metadata_rvq_fit_loss
                        ),
                        "scale_loss": {
                            str(index): {
                                "rows_per_document": (
                                    terminal_host_values(offsets.diff())
                                ),
                                "loss": float(means[0, index]),
                            }
                            for index, offsets in enumerate(
                                training_context["scale_document_offsets"]
                            )
                        },
                        "loss_components": {
                            name: [float(value) for value in means[index]]
                            for index, name in enumerate(loss_component_names)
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
                                literal_metadata_token_total
                                / (accumulations * physical)
                            ),
                            "descriptor_row_count": (
                                metadata_descriptor_row_total
                            ),
                            "descriptor_rows_per_image": (
                                metadata_descriptor_row_total
                                / (accumulations * physical)
                            ),
                            "literal_tokens_per_descriptor_row": (
                                literal_metadata_token_total
                                / max(metadata_descriptor_row_total, 1)
                            ),
                            "framing_token_count": (
                                metadata_framing_token_total
                            ),
                            "selected_stage_token_count": (
                                metadata_stage_token_total
                            ),
                            "exact_residual_token_count": (
                                metadata_exact_residual_token_total
                            ),
                            "complexity_contract": (
                                "O(serialized scale count) = "
                                "O(log coefficient-tree node count)"
                            ),
                        },
                        "epsilon_successor": (
                            None
                            if mean_epsilon_successor is None
                            else {
                                "weighted_total": float(
                                    mean_epsilon_successor[0]
                                ),
                                "teacher_nll": float(
                                    mean_epsilon_successor[1]
                                ),
                                "student_nll": float(
                                    mean_epsilon_successor[2]
                                ),
                                "decoder_nll": float(
                                    mean_epsilon_successor[3]
                                ),
                                "information_gap": float(
                                    mean_epsilon_successor[4]
                                ),
                                "teacher_perplexity": float(
                                    mean_epsilon_successor[5]
                                ),
                                "teacher_accuracy": float(
                                    mean_epsilon_successor[6]
                                ),
                                "student_perplexity": float(
                                    mean_epsilon_successor[7]
                                ),
                                "student_accuracy": float(
                                    mean_epsilon_successor[8]
                                ),
                                "predicted_live_fraction": float(
                                    mean_epsilon_successor[9]
                                ),
                                "target_live_fraction": float(
                                    mean_epsilon_successor[10]
                                ),
                                "live_fraction_error": float(
                                    mean_epsilon_successor[9]
                                    - mean_epsilon_successor[10]
                                ),
                                "student_live_precision": float(
                                    mean_epsilon_successor[11]
                                ),
                                "student_live_recall": float(
                                    mean_epsilon_successor[12]
                                ),
                                "student_mask_distribution_js": float(
                                    mean_epsilon_successor[13]
                                ),
                                "decoder_perplexity": float(
                                    mean_epsilon_successor[14]
                                ),
                                "decoder_accuracy": float(
                                    mean_epsilon_successor[15]
                                ),
                                "information_gap_by_rate": [
                                    float(value)
                                    for value in (
                                        mean_epsilon_successor_gap_by_rate
                                    )
                                ],
                            }
                        ),
                        "epsilon_tree_distribution": (
                            None
                            if not epsilon_tree_distribution_totals
                            else {
                                "relative_epsilon": float(
                                    configuration["telemetry"][
                                        "epsilon_tree_distribution"
                                    ]["relative_epsilon"]
                                ),
                                "histogram_bins": int(
                                    configuration["telemetry"][
                                        "epsilon_tree_distribution"
                                    ]["histogram_bins"]
                                ),
                                "scope": (
                                    "rank-local unbiased mixture draws"
                                ),
                                "mixture": {
                                    name: _serialize_tree_comparison(pair)
                                    for name, pair in sorted(
                                        epsilon_tree_distribution_totals.items()
                                    )
                                },
                            }
                        ),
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
                        "finite_update": finite_update,
                        "projection_regularization": (
                            None
                            if structured_statistics is None
                            else {
                                "total": float(
                                    structured_statistics.total
                                ),
                                "strips": float(
                                    structured_statistics.strips
                                ),
                                "bases": float(
                                    structured_statistics.bases
                                ),
                                "exact_support_fraction": float(
                                    structured_statistics
                                    .exact_support_fraction
                                ),
                                "measurement_interval_optimizer_steps": (
                                    structured_statistics_interval
                                ),
                            }
                        ),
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
            intermittent_enqueue_started = time.perf_counter()
            intermittent_enqueued = (
                False
                if intermittent_writer is None
                else intermittent_writer.enqueue(
                    _checkpoint_path(
                        configuration,
                        "periodic",
                        int(state["steps"]),
                    ),
                    model=model,
                    envelope={
                        "format": CHECKPOINT_FORMAT,
                        "checkpoint_role": "periodic_evaluation",
                        "resume_capable": False,
                        "configuration": configuration,
                        "configuration_sha256": _digest(configuration),
                        "patch_dimensions": patch_dimensions,
                        "critical_batch_state": estimator.state_dict(),
                        "training_state": dict(state),
                    },
                )
            )
            intermittent_enqueue_seconds = (
                time.perf_counter() - intermittent_enqueue_started
            )
            if telemetry is not None:
                telemetry.write(
                    json.dumps(
                        {
                            "phase": "intermittent_evaluation",
                            "enqueued": intermittent_enqueued,
                            "enqueue_wall_seconds": (
                                intermittent_enqueue_seconds
                            ),
                            "training_state": state,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                telemetry.flush()
            next_checkpoint += checkpoint_interval

    prefetch.close()
    if intermittent_writer is not None:
        intermittent_writer.finish()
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
