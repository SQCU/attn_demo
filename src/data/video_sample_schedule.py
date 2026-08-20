"""Compile counted AVC macroblocks into sparse packet/address spans."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryRelation


class AvcSampleScheduleRelation(NamedTuple):
    wave_counts: torch.Tensor
    wave_offsets: torch.Tensor
    wave_cursors: torch.Tensor
    wave_rows: torch.Tensor
    scan_workspace: torch.Tensor
    task_valid: torch.Tensor
    task_prefix: torch.Tensor
    round_tile_counts: torch.Tensor
    round_tile_offsets: torch.Tensor
    round_tile_cursors: torch.Tensor
    tile_tasks: torch.Tensor
    round_count: torch.Tensor
    reconstruction_scan_workspace: torch.Tensor
    status: torch.Tensor
    reconstruction_status: torch.Tensor
    packet_capacity: int
    macroblocks_per_packet: int
    wave_count: int


def allocate_avc_sample_schedule_relation(
    queries: AvcMomentQueryRelation,
    *,
    packet_capacity: int,
    macroblocks_per_packet: int,
    maximum_macroblock_height: int,
    maximum_macroblock_width: int,
) -> AvcSampleScheduleRelation:
    wave_count = (
        2 * (maximum_macroblock_height - 1)
        + maximum_macroblock_width
    )
    bucket_count = packet_capacity * wave_count
    wave_counts = torch.empty(
        bucket_count,
        dtype=torch.int64,
        device=queries.unique_macroblock_keys.device,
    )
    workspace_bytes = int(
        torch.ops.attn_demo_video_cuda
        .avc_sample_schedule_workspace_bytes(wave_counts)
    )
    task_count = 2 * bucket_count
    task_valid = torch.empty(
        task_count, dtype=torch.int64, device=wave_counts.device
    )
    round_tile_counts = torch.empty_like(task_valid)
    reconstruction_workspace_bytes = int(
        torch.ops.attn_demo_video_cuda
        .avc_reconstruction_schedule_workspace_bytes(
            task_valid, round_tile_counts
        )
    )
    return AvcSampleScheduleRelation(
        wave_counts=wave_counts,
        wave_offsets=torch.empty(
            bucket_count + 1,
            dtype=torch.int64,
            device=wave_counts.device,
        ),
        wave_cursors=torch.empty_like(wave_counts),
        wave_rows=torch.empty_like(queries.unique_macroblock_keys),
        scan_workspace=torch.empty(
            workspace_bytes,
            dtype=torch.uint8,
            device=wave_counts.device,
        ),
        task_valid=task_valid,
        task_prefix=torch.empty(
            task_count + 1, dtype=torch.int64, device=wave_counts.device
        ),
        round_tile_counts=round_tile_counts,
        round_tile_offsets=torch.empty(
            task_count + 1, dtype=torch.int64, device=wave_counts.device
        ),
        round_tile_cursors=torch.empty_like(round_tile_counts),
        tile_tasks=torch.empty(
            2 * queries.unique_macroblock_keys.shape[0],
            dtype=torch.int64,
            device=wave_counts.device,
        ),
        round_count=torch.empty(
            (), dtype=torch.int64, device=wave_counts.device
        ),
        reconstruction_scan_workspace=torch.empty(
            reconstruction_workspace_bytes,
            dtype=torch.uint8,
            device=wave_counts.device,
        ),
        status=torch.empty((), dtype=torch.int32, device=wave_counts.device),
        reconstruction_status=torch.empty(
            (), dtype=torch.int32, device=wave_counts.device
        ),
        packet_capacity=packet_capacity,
        macroblocks_per_packet=macroblocks_per_packet,
        wave_count=wave_count,
    )


def compile_avc_sample_schedule_out(
    queries: AvcMomentQueryRelation,
    image_sizes: torch.Tensor,
    demand_offsets: torch.Tensor,
    output: AvcSampleScheduleRelation,
) -> AvcSampleScheduleRelation:
    torch.ops.attn_demo_video_cuda.compile_avc_sample_schedule_out(
        queries.unique_count,
        queries.unique_macroblock_keys,
        image_sizes,
        output.packet_capacity,
        output.macroblocks_per_packet,
        output.wave_count,
        output.wave_counts,
        output.wave_offsets,
        output.wave_cursors,
        output.wave_rows,
        output.scan_workspace,
        output.status,
    )
    torch.ops.attn_demo_video_cuda.compile_avc_reconstruction_schedule_out(
        demand_offsets,
        output.wave_offsets,
        output.wave_count,
        output.task_valid,
        output.task_prefix,
        output.round_tile_counts,
        output.round_tile_offsets,
        output.round_tile_cursors,
        output.tile_tasks,
        output.round_count,
        output.reconstruction_scan_workspace,
        output.reconstruction_status,
    )
    return output


__all__ = [
    "AvcSampleScheduleRelation",
    "allocate_avc_sample_schedule_relation",
    "compile_avc_sample_schedule_out",
]
