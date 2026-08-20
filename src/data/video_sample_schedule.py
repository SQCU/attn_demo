"""Compile counted AVC macroblocks into sparse packet/address spans."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryRelation


class AvcSampleScheduleRelation(NamedTuple):
    sample_rows: torch.Tensor
    wave_counts: torch.Tensor
    wave_offsets: torch.Tensor
    wave_cursors: torch.Tensor
    wave_rows: torch.Tensor
    scan_workspace: torch.Tensor
    status: torch.Tensor
    packet_capacity: int
    macroblocks_per_packet: int
    wave_count: int
    maximum_wave_population: int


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
    return AvcSampleScheduleRelation(
        sample_rows=torch.empty(
            packet_capacity * macroblocks_per_packet,
            dtype=torch.int64,
            device=wave_counts.device,
        ),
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
        status=torch.empty((), dtype=torch.int32, device=wave_counts.device),
        packet_capacity=packet_capacity,
        macroblocks_per_packet=macroblocks_per_packet,
        wave_count=wave_count,
        maximum_wave_population=min(
            maximum_macroblock_height,
            (maximum_macroblock_width + 1) // 2,
        ),
    )


def compile_avc_sample_schedule_out(
    queries: AvcMomentQueryRelation,
    image_sizes: torch.Tensor,
    output: AvcSampleScheduleRelation,
) -> AvcSampleScheduleRelation:
    torch.ops.attn_demo_video_cuda.compile_avc_sample_schedule_out(
        queries.unique_count,
        queries.unique_macroblock_keys,
        image_sizes,
        output.packet_capacity,
        output.macroblocks_per_packet,
        output.wave_count,
        output.sample_rows,
        output.wave_counts,
        output.wave_offsets,
        output.wave_cursors,
        output.wave_rows,
        output.scan_workspace,
        output.status,
    )
    return output


__all__ = [
    "AvcSampleScheduleRelation",
    "allocate_avc_sample_schedule_relation",
    "compile_avc_sample_schedule_out",
]
