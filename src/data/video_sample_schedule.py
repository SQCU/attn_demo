"""Compile counted AVC macroblocks into sparse packet/address spans."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryRelation


class AvcSampleScheduleRelation(NamedTuple):
    tile_counts: torch.Tensor
    tile_offsets: torch.Tensor
    tile_cursors: torch.Tensor
    tile_rows: torch.Tensor
    scan_workspace: torch.Tensor
    status: torch.Tensor
    packet_capacity: int
    macroblocks_per_packet: int
    tile_count: int


def allocate_avc_sample_schedule_relation(
    queries: AvcMomentQueryRelation,
    *,
    packet_capacity: int,
    macroblocks_per_packet: int,
) -> AvcSampleScheduleRelation:
    tile_count = (macroblocks_per_packet + 4095) // 4096
    bucket_count = packet_capacity * tile_count
    tile_counts = torch.empty(
        bucket_count,
        dtype=torch.int64,
        device=queries.unique_macroblock_keys.device,
    )
    workspace_bytes = int(
        torch.ops.attn_demo_video_cuda
        .avc_sample_schedule_workspace_bytes(tile_counts)
    )
    return AvcSampleScheduleRelation(
        tile_counts=tile_counts,
        tile_offsets=torch.empty(
            bucket_count + 1,
            dtype=torch.int64,
            device=tile_counts.device,
        ),
        tile_cursors=torch.empty_like(tile_counts),
        tile_rows=torch.empty_like(queries.unique_macroblock_keys),
        scan_workspace=torch.empty(
            workspace_bytes,
            dtype=torch.uint8,
            device=tile_counts.device,
        ),
        status=torch.empty((), dtype=torch.int32, device=tile_counts.device),
        packet_capacity=packet_capacity,
        macroblocks_per_packet=macroblocks_per_packet,
        tile_count=tile_count,
    )


def compile_avc_sample_schedule_out(
    queries: AvcMomentQueryRelation,
    output: AvcSampleScheduleRelation,
) -> AvcSampleScheduleRelation:
    torch.ops.attn_demo_video_cuda.compile_avc_sample_schedule_out(
        queries.unique_count,
        queries.unique_macroblock_keys,
        output.packet_capacity,
        output.macroblocks_per_packet,
        output.tile_counts,
        output.tile_offsets,
        output.tile_cursors,
        output.tile_rows,
        output.scan_workspace,
        output.status,
    )
    return output


__all__ = [
    "AvcSampleScheduleRelation",
    "allocate_avc_sample_schedule_relation",
    "compile_avc_sample_schedule_out",
]
