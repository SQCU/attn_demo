"""Compile counted AVC macroblocks into sparse packet/address spans."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryRelation
from .video_prediction_dependency import AvcPredictionDependencyState


class AvcSampleScheduleRelation(NamedTuple):
    unsorted_task_keys: torch.Tensor
    unsorted_task_rows: torch.Tensor
    sorted_task_keys: torch.Tensor
    task_rows: torch.Tensor
    epoch_keys: torch.Tensor
    epoch_lengths: torch.Tensor
    epoch_offsets: torch.Tensor
    epoch_count: torch.Tensor
    workspace: torch.Tensor
    status: torch.Tensor


def allocate_avc_sample_schedule_relation(
    queries: AvcMomentQueryRelation,
) -> AvcSampleScheduleRelation:
    capacity = 2 * queries.unique_macroblock_keys.shape[0]
    unsorted_task_keys = torch.empty(
        capacity,
        dtype=torch.int64,
        device=queries.unique_macroblock_keys.device,
    )
    workspace_bytes = int(
        torch.ops.attn_demo_video_cuda
        .avc_sample_schedule_workspace_bytes(unsorted_task_keys)
    )
    return AvcSampleScheduleRelation(
        unsorted_task_keys=unsorted_task_keys,
        unsorted_task_rows=torch.empty_like(unsorted_task_keys),
        sorted_task_keys=torch.empty_like(unsorted_task_keys),
        task_rows=torch.empty_like(unsorted_task_keys),
        epoch_keys=torch.empty_like(unsorted_task_keys),
        epoch_lengths=torch.empty_like(unsorted_task_keys),
        epoch_offsets=torch.empty(
            capacity + 1,
            dtype=torch.int64,
            device=unsorted_task_keys.device,
        ),
        epoch_count=torch.empty(
            (), dtype=torch.int64, device=unsorted_task_keys.device
        ),
        workspace=torch.empty(
            workspace_bytes,
            dtype=torch.uint8,
            device=unsorted_task_keys.device,
        ),
        status=torch.empty(
            (), dtype=torch.int32, device=unsorted_task_keys.device
        ),
    )


def compile_avc_sample_schedule_out(
    queries: AvcMomentQueryRelation,
    dependencies: AvcPredictionDependencyState,
    output: AvcSampleScheduleRelation,
) -> AvcSampleScheduleRelation:
    torch.ops.attn_demo_video_cuda.compile_avc_sample_schedule_out(
        queries.unique_count,
        queries.unique_sample_requirements,
        dependencies.predeblock_depths,
        dependencies.deblocked_depths,
        output.unsorted_task_keys,
        output.unsorted_task_rows,
        output.sorted_task_keys,
        output.task_rows,
        output.epoch_keys,
        output.epoch_lengths,
        output.epoch_offsets,
        output.epoch_count,
        output.workspace,
        output.status,
    )
    return output


__all__ = [
    "AvcSampleScheduleRelation",
    "allocate_avc_sample_schedule_relation",
    "compile_avc_sample_schedule_out",
]
