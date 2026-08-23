"""Compile counted AVC macroblocks into sparse packet/address spans."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryRelation


class AvcSampleScheduleRelation(NamedTuple):
    unsorted_bucket_keys: torch.Tensor
    unsorted_rows: torch.Tensor
    sorted_bucket_keys: torch.Tensor
    wave_rows: torch.Tensor
    epoch_keys: torch.Tensor
    epoch_lengths: torch.Tensor
    epoch_offsets: torch.Tensor
    epoch_count: torch.Tensor
    demand_epoch_offsets: torch.Tensor
    workspace: torch.Tensor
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
    demand_capacity: int,
) -> AvcSampleScheduleRelation:
    wave_count = (
        2 * (maximum_macroblock_height - 1)
        + maximum_macroblock_width
    )
    capacity = queries.unique_macroblock_keys.shape[0]
    unsorted_bucket_keys = torch.empty(
        capacity,
        dtype=torch.int64,
        device=queries.unique_macroblock_keys.device,
    )
    workspace_bytes = int(
        torch.ops.attn_demo_video_cuda
        .avc_sample_schedule_workspace_bytes(unsorted_bucket_keys)
    )
    return AvcSampleScheduleRelation(
        unsorted_bucket_keys=unsorted_bucket_keys,
        unsorted_rows=torch.empty_like(unsorted_bucket_keys),
        sorted_bucket_keys=torch.empty_like(unsorted_bucket_keys),
        wave_rows=torch.empty_like(queries.unique_macroblock_keys),
        epoch_keys=torch.empty_like(unsorted_bucket_keys),
        epoch_lengths=torch.empty_like(unsorted_bucket_keys),
        epoch_offsets=torch.empty(
            capacity + 1,
            dtype=torch.int64,
            device=unsorted_bucket_keys.device,
        ),
        epoch_count=torch.empty(
            (), dtype=torch.int64, device=unsorted_bucket_keys.device
        ),
        demand_epoch_offsets=torch.empty(
            demand_capacity + 1,
            dtype=torch.int64,
            device=unsorted_bucket_keys.device,
        ),
        workspace=torch.empty(
            workspace_bytes,
            dtype=torch.uint8,
            device=unsorted_bucket_keys.device,
        ),
        status=torch.empty(
            (), dtype=torch.int32, device=unsorted_bucket_keys.device
        ),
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
    demand_offsets: torch.Tensor,
    output: AvcSampleScheduleRelation,
) -> AvcSampleScheduleRelation:
    torch.ops.attn_demo_video_cuda.compile_avc_sample_schedule_out(
        queries.unique_count,
        queries.unique_macroblock_keys,
        image_sizes,
        demand_offsets,
        output.packet_capacity,
        output.macroblocks_per_packet,
        output.wave_count,
        output.unsorted_bucket_keys,
        output.unsorted_rows,
        output.sorted_bucket_keys,
        output.wave_rows,
        output.epoch_keys,
        output.epoch_lengths,
        output.epoch_offsets,
        output.epoch_count,
        output.demand_epoch_offsets,
        output.workspace,
        output.status,
    )
    return output


__all__ = [
    "AvcSampleScheduleRelation",
    "allocate_avc_sample_schedule_relation",
    "compile_avc_sample_schedule_out",
]
