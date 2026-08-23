"""Compile counted AVC sample work into exact dependency-rank epochs."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryWorkspace


class AvcSampleScheduleRelation(NamedTuple):
    unsorted_task_keys: torch.Tensor
    unsorted_task_rows: torch.Tensor
    sorted_task_keys: torch.Tensor
    ordered_task_rows: torch.Tensor
    epoch_keys: torch.Tensor
    epoch_lengths: torch.Tensor
    epoch_offsets: torch.Tensor
    epoch_count: torch.Tensor
    workspace: torch.Tensor


def allocate_avc_sample_schedule_relation(
    queries: AvcMomentQueryWorkspace,
) -> AvcSampleScheduleRelation:
    """Allocate three typed tasks per physical sparse sample row."""

    capacity = 3 * queries.relation.unique_macroblock_keys.shape[0]
    device = queries.relation.unique_macroblock_keys.device
    unsorted_task_keys = torch.empty(
        capacity, dtype=torch.int64, device=device
    )
    workspace_bytes = int(
        torch.ops.attn_demo_video_cuda.avc_sample_schedule_workspace_bytes(
            unsorted_task_keys
        )
    )
    return AvcSampleScheduleRelation(
        unsorted_task_keys=unsorted_task_keys,
        unsorted_task_rows=torch.empty_like(unsorted_task_keys),
        sorted_task_keys=torch.empty_like(unsorted_task_keys),
        ordered_task_rows=torch.empty_like(unsorted_task_keys),
        epoch_keys=torch.empty_like(unsorted_task_keys),
        epoch_lengths=torch.empty_like(unsorted_task_keys),
        epoch_offsets=torch.empty(
            capacity + 1, dtype=torch.int64, device=device
        ),
        epoch_count=torch.empty((), dtype=torch.int64, device=device),
        workspace=torch.empty(
            workspace_bytes, dtype=torch.uint8, device=device
        ),
    )


def compile_avc_sample_schedule_out(
    queries: AvcMomentQueryWorkspace,
    image_sizes: torch.Tensor,
    demand_offsets: torch.Tensor,
    *,
    macroblocks_per_packet: int,
    output: AvcSampleScheduleRelation,
) -> AvcSampleScheduleRelation:
    """Rank sparse rows by demand-local packet, AVC wave, and phase."""

    relation = queries.relation
    torch.ops.attn_demo_video_cuda.compile_avc_sample_schedule_out(
        relation.unique_count,
        relation.unique_macroblock_keys,
        relation.unique_sample_requirements,
        image_sizes,
        demand_offsets,
        macroblocks_per_packet,
        output.unsorted_task_keys,
        output.unsorted_task_rows,
        output.sorted_task_keys,
        output.ordered_task_rows,
        output.epoch_keys,
        output.epoch_lengths,
        output.epoch_offsets,
        output.epoch_count,
        output.workspace,
        relation.status,
    )
    return output


__all__ = [
    "AvcSampleScheduleRelation",
    "allocate_avc_sample_schedule_relation",
    "compile_avc_sample_schedule_out",
]
