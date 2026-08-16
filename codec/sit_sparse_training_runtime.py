"""Process, source, and checkpoint functionals for sparse SIT training."""

from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as distributed


def distributed_context(configuration):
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


def activate_model_execution_stream(
    device: torch.device,
) -> torch.cuda.Stream:
    """Make model work preempt independently staged source-production tiles."""

    producer = torch.cuda.current_stream(device)
    execution = torch.cuda.Stream(device=device, priority=-1)
    execution.wait_stream(producer)
    torch.cuda.set_stream(execution)
    return execution


def load_deployment(path: Path | None, island_name: str | None):
    if path is None:
        return None
    return dict(
        json.loads(path.expanduser().resolve().read_text())["islands"][
            island_name
        ]
    )


def rank_path(path: Path, rank: int) -> Path:
    if rank == 0:
        return path
    return path.with_name(f"{path.stem}.rank{rank}{path.suffix}")


def checkpoint_path(project_root: Path, configuration, name: str) -> Path:
    return project_root / str(configuration["checkpoint"]["directory"]) / name


def save_training_checkpoint(
    path,
    model,
    optimizer,
    state,
    configuration,
    diloco,
    rank,
    *,
    checkpoint_format: str,
) -> None:
    path = rank_path(path, rank)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f"{path.name}.streaming")
    torch.save(
        {
            "format": checkpoint_format,
            "configuration": configuration,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "training_state": state,
            "diloco_state": None if diloco is None else diloco.state_dict(),
        },
        pending,
    )
    os.replace(pending, path)


def sample_ids(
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


def stage_source(
    data_module,
    configuration,
    *,
    images_seen: int,
    scale_count: int,
    rank: int,
    island_id: int,
    island_count: int,
    a_estimator_probability: float,
    b_estimator_probability: float,
    rvq_sampling_temperature: float,
    rvq_prefix_dropout_probability: float,
    minimum_rvq_prefix_tokens: int,
    maximum_rvq_prefix_tokens: int,
    policy_rng_counter: int,
    policy_seed: int,
):
    physical = int(configuration["training"]["physical_microbatch"])
    staged = data_module.acquire_coefficient_program(physical)
    sample_ids(
        configuration,
        images_seen=images_seen,
        rank=rank,
        island_id=island_id,
        island_count=island_count,
        output=staged.sample_ids,
    )
    data_module.stage_coefficient_program(staged, scale_count)
    data_module.stage_policy_operands(
        staged,
        a_estimator_probability=a_estimator_probability,
        b_estimator_probability=b_estimator_probability,
        rvq_sampling_temperature=rvq_sampling_temperature,
        rvq_prefix_dropout_probability=rvq_prefix_dropout_probability,
        minimum_rvq_prefix_tokens=minimum_rvq_prefix_tokens,
        maximum_rvq_prefix_tokens=maximum_rvq_prefix_tokens,
        active_scale_count=scale_count,
        rng_counter=policy_rng_counter,
        seed=policy_seed,
    )
    return images_seen, scale_count, staged


def retire_source(data_module, staged):
    return data_module.retire_coefficient_program(staged)


__all__ = [
    "activate_model_execution_stream",
    "checkpoint_path",
    "distributed_context",
    "load_deployment",
    "rank_path",
    "retire_source",
    "sample_ids",
    "save_training_checkpoint",
    "stage_source",
]
