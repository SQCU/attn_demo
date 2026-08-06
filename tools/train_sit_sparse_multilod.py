"""Distributed training over causally sampled sparse multi-LOD frontiers."""

from argparse import ArgumentParser
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta
import json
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
    open_sparse_multilod_autoencoding_data_module,
)
from src.losses import (  # noqa: E402
    sparse_frontier_losses,
    sparse_multilod_losses,
)


CHECKPOINT_FORMAT = "sit_sparse_multilod_training_v1"


class _SparseCursorPrefetchQueue:
    """Coefficientify future source programs before estimator sampling."""

    def __init__(self, data_module, *, device: torch.device, depth: int) -> None:
        self.data_module = data_module
        self.device = device
        self.streams = tuple(
            torch.cuda.Stream(device=device) for _ in range(depth)
        )
        self.executor = ThreadPoolExecutor(
            max_workers=depth,
            thread_name_prefix="sit-sparse-cursor",
        )
        self.futures: deque[Future] = deque()
        self.submissions = 0

    def submit(self, keys, *, maximum_scale_count: int) -> None:
        stream = self.streams[self.submissions % len(self.streams)]
        self.futures.append(
            self.executor.submit(
                self._prepare,
                keys,
                stream,
                maximum_scale_count,
            )
        )
        self.submissions += 1

    def _prepare(self, keys, stream, maximum_scale_count):
        torch.cuda.set_device(self.device)
        with torch.cuda.stream(stream):
            cursors = self.data_module.cursors(
                keys,
                maximum_scale_count=maximum_scale_count,
            )
            finished = torch.cuda.Event()
            finished.record(stream)
        return cursors, keys, finished

    def receive(self):
        cursors, keys, finished = self.futures.popleft().result()
        torch.cuda.current_stream(self.device).wait_event(finished)
        return cursors, keys

    def close(self) -> None:
        self.executor.shutdown(wait=True)
        self.futures.clear()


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
        maximum_content_events=int(values["maximum_content_events"]),
        sampling_temperature=float(values["sampling_temperature"]),
        category_count=int(values["category_count"]),
    )


def _mask_counts(traces, device):
    targets = torch.cat(
        tuple(target for trace in traces for target in trace.scale_target_masks)
    ).to(torch.int64)
    return torch.bincount(targets, minlength=16).to(device=device)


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
        device=device,
    )
    training = configuration["training"]
    curriculum = ScaleSupportCurriculum.from_configuration(
        training["resolution_curriculum"],
        scale_count=int(model_values["scale_count"]),
    )
    state = {
        "steps": 0,
        "optimizer_updates": 0,
        "images_seen": 0,
        "training_seconds": 0.0,
        "frontier_perplexity_ema": float(
            training["frontier_sampling"]["category_count"]
        ),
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
            scale_count=int(model_values["scale_count"]),
            state=state["resolution_curriculum"],
        )

    initial_keys = _sample_keys(
        configuration,
        images_seen=int(state["images_seen"]),
        rank=rank,
        island_id=0 if deployment is None else int(deployment["island_id"]),
        island_count=1 if deployment is None else int(deployment["island_count"]),
    )
    initial = data_module.prepare_sampled_frontiers(
        initial_keys,
        model.predict_frontier_successors,
        _sampling_configuration(configuration, curriculum.active_scale_count),
        estimator_perplexity=float(state["frontier_perplexity_ema"]),
        device=device,
    )
    if checkpoint is None:
        counts = _mask_counts(initial.frontier_traces, device)
        if world_size > 1:
            distributed.all_reduce(counts)
        model.initialize_frontier_estimator_from_mask_counts_(counts)
        if model.config.metadata_rvq_data_supported_initialization:
            if rank == 0:
                model.initialize_metadata_rvq_from_rows_(
                    initial.prepared.metadata_rvq_rows.values
                )
            if world_size > 1:
                for codebook in model.encoder.metadata_rvq.codebooks:
                    distributed.broadcast(codebook.data, src=0)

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
    reduction = configuration["distributed"]["gradient_reduction"]
    synchronizer = OverlappedGradientAccumulator(
        model.parameters(),
        world_size=world_size,
        reduction_dtype=DTYPES[str(reduction["dtype"])],
        overlap_final_backward={
            "blocking_allreduce": False,
            "final_backward_bucket_allreduce": True,
        }[str(reduction["mode"])],
        bucket_bytes=int(reduction["bucket_megabytes"]) * 1024 * 1024,
    )
    optimizer.prepare_structured_execution_(synchronizer.gradients())

    diloco_values = configuration["diloco"]
    diloco_enabled = (
        deployment is not None
        and diloco_values is not None
        and bool(diloco_values["enabled"])
    )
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
    global_batch = physical * world_size
    prefetch_depth = int(training["cursor_prefetch_depth"])

    def open_prefetch(first_image_offset: int):
        queue = _SparseCursorPrefetchQueue(
            data_module,
            device=device,
            depth=prefetch_depth,
        )
        next_offset = first_image_offset
        for _ in range(prefetch_depth):
            queue.submit(
                _sample_keys(
                    configuration,
                    images_seen=next_offset,
                    rank=rank,
                    island_id=(
                        0 if deployment is None else int(deployment["island_id"])
                    ),
                    island_count=(
                        1 if deployment is None else int(deployment["island_count"])
                    ),
                ),
                maximum_scale_count=curriculum.active_scale_count,
            )
            next_offset += global_batch
        return queue, next_offset

    prefetch, next_prefetch_offset = open_prefetch(int(state["images_seen"]))
    while float(state["training_seconds"]) < maximum_seconds:
        step_started = time.perf_counter()
        preparation_started = time.perf_counter()
        cursors, keys = prefetch.receive()
        cursor_wait_seconds = time.perf_counter() - preparation_started
        prefetch.submit(
            _sample_keys(
                configuration,
                images_seen=next_prefetch_offset,
                rank=rank,
                island_id=(
                    0 if deployment is None else int(deployment["island_id"])
                ),
                island_count=(
                    1 if deployment is None else int(deployment["island_count"])
                ),
            ),
            maximum_scale_count=curriculum.active_scale_count,
        )
        next_prefetch_offset += global_batch
        sampled = data_module.prepare_sampled_cursors(
            cursors,
            model.predict_frontier_successors,
            _sampling_configuration(configuration, curriculum.active_scale_count),
            estimator_perplexity=float(state["frontier_perplexity_ema"]),
            device=device,
        )
        preparation_seconds = time.perf_counter() - preparation_started
        synchronizer.zero()
        synchronizer.begin_microbatch(final=True)
        encoded = model.encode_with_auxiliary(sampled.prepared)
        decoded = model.decode(encoded.encoding)
        reconstruction = sparse_multilod_losses(
            encoded,
            decoded,
            sampled.prepared,
            route_weight=float(training["route_loss_weight"]),
            metadata_rvq_weight=model.config.metadata_rvq_fit_loss_weight,
        )
        frontier = sparse_frontier_losses(sampled.frontier_traces)
        total = reconstruction.total + float(
            training["frontier_loss_weight"]
        ) * frontier.nll
        total.backward()
        synchronizer.accumulate()
        synchronizer.finish()
        gradient_norm, finite = synchronizer.norm_and_finiteness()
        finite_value = finite.to(torch.int32)
        if world_size > 1:
            distributed.all_reduce(finite_value, op=distributed.ReduceOp.MIN)
        if bool(finite_value.item()):
            optimizer.step(synchronizer.gradients())
            model.refresh_low_precision_training_state_()
            model.update_sparse_router_bias_()
            state["optimizer_updates"] = int(state["optimizer_updates"]) + 1
            outer = (
                None
                if diloco is None
                else diloco.maybe_exchange(
                    step_end=int(state["optimizer_updates"]),
                    example_end=int(state["images_seen"]) + physical * world_size,
                )
            )
            if outer is not None:
                optimizer.refresh_model_parameters_()
                model.refresh_low_precision_training_state_()
        else:
            outer = None
        synchronizer.zero()

        observed_perplexity = frontier.perplexity.detach()
        if world_size > 1:
            distributed.all_reduce(observed_perplexity)
            observed_perplexity.div_(world_size)
        perplexity_value = float(observed_perplexity)
        ema_weight = float(training["perplexity_ema_new_weight"])
        state["frontier_perplexity_ema"] = (
            (1.0 - ema_weight) * float(state["frontier_perplexity_ema"])
            + ema_weight * perplexity_value
        )
        estimator_probability = sampled.frontier_traces[0].estimator_probability
        curriculum_observation = None
        if estimator_probability >= float(
            training["minimum_estimator_probability_for_scale_admission"]
        ):
            metadata_counts = encoded.encoding.metadata_document_offsets.diff()
            curriculum_observation = curriculum.observe_sparse_multilod(
                document_scale_capacities=tuple(
                    trace.scale_capacities for trace in sampled.frontier_traces
                ),
                document_scale_ground_truth_events=tuple(
                    trace.scale_ground_truth_event_counts
                    for trace in sampled.frontier_traces
                ),
                document_scale_executed_events=(
                    sampled.prepared.coefficients.document_scale_event_counts()
                ),
                route_tokens_per_document=(
                    (model.sparse_config.route_codec.token_count,) * physical
                ),
                semantic_metadata_tokens_per_document=tuple(
                    int(value) for value in metadata_counts
                ),
            )
        torch.cuda.synchronize(device)
        state["resolution_curriculum"] = curriculum.state_dict()
        state["steps"] = int(state["steps"]) + 1
        state["images_seen"] = int(state["images_seen"]) + global_batch
        state["training_seconds"] = (
            carried_seconds + time.perf_counter() - run_started
        )
        step_seconds = time.perf_counter() - step_started
        if telemetry is not None:
            telemetry.write(json.dumps({
                "phase": "training",
                "step": state["steps"],
                "optimizer_updates": state["optimizer_updates"],
                "images_seen": state["images_seen"],
                "training_seconds": state["training_seconds"],
                "step_seconds": step_seconds,
                "preparation_seconds": preparation_seconds,
                "cursor_wait_seconds": cursor_wait_seconds,
                "images_per_second": physical * world_size / step_seconds,
                "active_scale_count": curriculum.active_scale_count,
                "content_events": sampled.prepared.coefficients.event_count,
                "dense_capacity": sampled.prepared.coefficients.dense_capacity,
                "frontier_event_count": frontier.event_count,
                "frontier_nll": float(frontier.nll.detach()),
                "frontier_perplexity": perplexity_value,
                "frontier_perplexity_ema": state["frontier_perplexity_ema"],
                "frontier_accuracy": float(frontier.accuracy.detach()),
                "frontier_target_live_fraction": float(frontier.target_live_fraction.detach()),
                "frontier_predicted_live_fraction": float(frontier.predicted_live_fraction.detach()),
                "estimator_probability": estimator_probability,
                "estimator_selection_fraction": float(frontier.estimator_selection_fraction.detach()),
                "coefficient_loss": float(reconstruction.coefficient.detach()),
                "route_nll": float(reconstruction.route_nll.detach()),
                "route_perplexity": float(reconstruction.route_perplexity.detach()),
                "route_exception_fraction": float(reconstruction.route_exception_fraction.detach()),
                "metadata_tokens": int(encoded.encoding.metadata_token_ids.numel()),
                "route_tokens": int(encoded.encoding.tree_route_code.token_ids.numel()),
                "gradient_norm": float(gradient_norm.detach()),
                "finite_update": bool(finite_value.item()),
                "curriculum": curriculum_observation,
                "diloco": None if diloco is None else diloco.telemetry(),
                "outer_update": outer,
            }, sort_keys=True) + "\n")
            telemetry.flush()
        if (
            curriculum_observation is not None
            and bool(curriculum_observation["admitted_next_scale"])
        ):
            prefetch.close()
            prefetch, next_prefetch_offset = open_prefetch(
                int(state["images_seen"])
            )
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

    prefetch.close()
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
