"""Compile sparse AVC macroblocks into globally wide causal task levels."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryRelation


class AvcPackedWaveTaskRelation(NamedTuple):
    """Device relation consumed by the persistent reconstruction executor."""

    packet_depths: torch.Tensor
    level_counts: torch.Tensor
    level_offsets: torch.Tensor
    level_cursors: torch.Tensor
    level_flags: torch.Tensor
    active_levels: torch.Tensor
    active_level_count: torch.Tensor
    task_rows: torch.Tensor
    maximum_level_width: torch.Tensor
    scan_workspace: torch.Tensor
    status: torch.Tensor
    maximum_packet_depth: int
    wave_count: int


def allocate_avc_packed_wave_task_relation(
    queries: AvcMomentQueryRelation,
    *,
    packet_capacity: int,
    maximum_packet_depth: int,
    maximum_macroblock_height: int,
    maximum_macroblock_width: int,
) -> AvcPackedWaveTaskRelation:
    """Allocate O(packets + causal levels + live sparse macroblocks)."""

    if packet_capacity < 1 or maximum_packet_depth < 1:
        raise ValueError("AVC packed tasks require positive packet depths")
    wave_count = (
        2 * (maximum_macroblock_height - 1)
        + maximum_macroblock_width
    )
    level_capacity = 2 * maximum_packet_depth * wave_count
    device = queries.unique_macroblock_keys.device
    level_counts = torch.empty(
        level_capacity, dtype=torch.int64, device=device
    )
    level_flags = torch.empty(
        level_capacity, dtype=torch.uint8, device=device
    )
    workspace_bytes = int(
        torch.ops.attn_demo_video_cuda
        .avc_packed_wave_task_workspace_bytes(level_counts, level_flags)
    )
    return AvcPackedWaveTaskRelation(
        packet_depths=torch.empty(
            packet_capacity, dtype=torch.int64, device=device
        ),
        level_counts=level_counts,
        level_offsets=torch.empty(
            level_capacity + 1, dtype=torch.int64, device=device
        ),
        level_cursors=torch.empty_like(level_counts),
        level_flags=level_flags,
        active_levels=torch.empty_like(level_counts),
        active_level_count=torch.empty((), dtype=torch.int64, device=device),
        task_rows=torch.empty(
            2 * queries.unique_macroblock_keys.shape[0],
            dtype=torch.int64,
            device=device,
        ),
        maximum_level_width=torch.empty(
            (), dtype=torch.int64, device=device
        ),
        scan_workspace=torch.empty(
            workspace_bytes, dtype=torch.uint8, device=device
        ),
        status=torch.empty((), dtype=torch.int32, device=device),
        maximum_packet_depth=maximum_packet_depth,
        wave_count=wave_count,
    )


def compile_avc_packed_wave_tasks_out(
    demand_offsets: torch.Tensor,
    queries: AvcMomentQueryRelation,
    image_sizes: torch.Tensor,
    output: AvcPackedWaveTaskRelation,
    *,
    macroblocks_per_packet: int,
) -> AvcPackedWaveTaskRelation:
    """Compile one stable, globally packed reconstruction/deblock schedule."""

    torch.ops.attn_demo_video_cuda.compile_avc_packed_wave_tasks_out(
        demand_offsets,
        queries.unique_count,
        queries.unique_macroblock_keys,
        queries.unique_sample_requirements,
        image_sizes,
        macroblocks_per_packet,
        output.maximum_packet_depth,
        output.wave_count,
        output.packet_depths,
        output.level_counts,
        output.level_offsets,
        output.level_cursors,
        output.level_flags,
        output.active_levels,
        output.active_level_count,
        output.task_rows,
        output.maximum_level_width,
        output.scan_workspace,
        output.status,
    )
    return output


__all__ = [
    "AvcPackedWaveTaskRelation",
    "allocate_avc_packed_wave_task_relation",
    "compile_avc_packed_wave_tasks_out",
]
