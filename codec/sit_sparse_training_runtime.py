"""Process, source, and checkpoint functionals for sparse SIT training."""

from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as distributed

from src.data import (
    acquire_sparse_coefficient_program,
    plan_sparse_coefficient_programs,
    retire_sparse_coefficient_program,
    stage_sparse_coefficient_program,
    stage_sparse_policy_operands,
)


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


def sample_id_horizon(
    configuration,
    *,
    images_seen: int,
    image_stride: int,
    horizon_batches: int,
    rank: int,
    island_id: int,
    island_count: int,
) -> torch.Tensor:
    """Author future sample identities once, preserving presentation order."""

    physical = int(configuration["training"]["physical_microbatch"])
    batches = torch.arange(horizon_batches, dtype=torch.int64)[:, None]
    documents = torch.arange(physical, dtype=torch.int64)[None, :]
    identities = images_seen + batches * image_stride + rank * physical + documents
    return identities.mul(island_count).add(
        int(configuration["training"]["sample_key_start"]) + island_id
    )


def plan_source_horizon(
    data_module,
    configuration,
    *,
    images_seen: int,
    scale_count: int,
    image_stride: int,
    rank: int,
    island_id: int,
    island_count: int,
):
    horizon_batches = data_module.sample_schedule_horizon_batches
    begin = data_module.sample_schedule_begin
    end = data_module.sample_schedule_end
    if (
        begin <= images_seen < end
        and data_module.sample_schedule_scale_count == scale_count
    ):
        return data_module
    relation = sample_id_horizon(
        configuration,
        images_seen=images_seen,
        image_stride=image_stride,
        horizon_batches=horizon_batches,
        rank=rank,
        island_id=island_id,
        island_count=island_count,
    )
    data_module = plan_sparse_coefficient_programs(
        data_module, relation, scale_count
    )
    return data_module._replace(
        sample_schedule_begin=images_seen,
        sample_schedule_end=images_seen + horizon_batches * image_stride,
        sample_schedule_scale_count=scale_count,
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
    image_stride: int,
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
    data_module = plan_source_horizon(
        data_module,
        configuration,
        images_seen=images_seen,
        scale_count=scale_count,
        image_stride=image_stride,
        rank=rank,
        island_id=island_id,
        island_count=island_count,
    )
    data_module, staged = acquire_sparse_coefficient_program(
        data_module, physical
    )
    sample_ids(
        configuration,
        images_seen=images_seen,
        rank=rank,
        island_id=island_id,
        island_count=island_count,
        output=staged.sample_ids,
    )
    data_module, staged = stage_sparse_coefficient_program(
        data_module, staged, scale_count
    )
    data_module = stage_sparse_policy_operands(
        data_module,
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
    return data_module, (images_seen, scale_count, staged)


def retire_source(data_module, staged):
    return retire_sparse_coefficient_program(data_module, staged)


__all__ = [
    "checkpoint_path",
    "distributed_context",
    "load_deployment",
    "rank_path",
    "retire_source",
    "sample_id_horizon",
    "sample_ids",
    "save_training_checkpoint",
    "stage_source",
]
