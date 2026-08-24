"""Reconstruct counted AVC macroblock samples without a raster frame."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_reference_program import AvcReferenceProgramRelation
from .video_sample_schedule import AvcSampleScheduleRelation
from .video_serial_ring import AvcScheduledVideoProgram
from .video_sparse_demand import AvcSparseDemandRelation


class AvcMacroblockSampleRelation(NamedTuple):
    values: torch.Tensor
    states: torch.Tensor
    status: torch.Tensor
    live_task_count: torch.Tensor
    completed_task_count: torch.Tensor
    resident_worker_blocks: int
    maximum_cluster_blocks: int
    maximum_rank_population: int


def allocate_avc_macroblock_sample_relation(
    demand: AvcSparseDemandRelation,
    *,
    image_height: int,
    image_width: int,
) -> AvcMacroblockSampleRelation:
    capacity = demand.unique_keys.shape[0]
    device = demand.unique_keys.device
    return AvcMacroblockSampleRelation(
        values=torch.empty(capacity, 384, dtype=torch.uint8, device=device),
        states=torch.empty(capacity, dtype=torch.uint8, device=device),
        status=demand.status,
        live_task_count=torch.empty((), dtype=torch.int64, device=device),
        completed_task_count=torch.empty((), dtype=torch.int64, device=device),
        resident_worker_blocks=int(
            torch.ops.attn_demo_video_cuda
            .avc_sparse_sample_reconstruction_worker_blocks(demand.unique_keys)
        ),
        maximum_cluster_blocks=int(
            torch.ops.attn_demo_video_cuda
            .avc_sparse_sample_reconstruction_cluster_blocks(
                demand.unique_keys
            )
        ),
        maximum_rank_population=(
            ((image_height + 15) // 16) * ((image_width + 15) // 16)
        ),
    )


def reconstruct_avc_macroblock_samples_out(
    program: AvcScheduledVideoProgram,
    demand: AvcSparseDemandRelation,
    schedule: AvcSampleScheduleRelation,
    references: AvcReferenceProgramRelation,
    image_sizes: torch.Tensor,
    pictures: torch.Tensor,
    output: AvcMacroblockSampleRelation,
) -> AvcMacroblockSampleRelation:
    decoded = program.decoded
    metadata = decoded.prediction_metadata
    torch.ops.attn_demo_video_cuda.reconstruct_avc_sparse_samples_out(
        schedule.task_count,
        schedule.sorted_task_keys,
        schedule.ordered_task_rows,
        schedule.demand_task_offsets,
        program.demand_access_unit_offsets.numel() - 1,
        demand.unique_count,
        demand.unique_keys,
        demand.unique_sample_requirements,
        demand.hash_keys,
        demand.hash_rows,
        decoded.topology.macroblocks_per_packet,
        image_sizes,
        decoded.topology.macroblocks,
        decoded.blocks.predictions,
        decoded.blocks.transforms,
        decoded.slices.values,
        pictures,
        metadata.prediction_weights,
        metadata.prediction_weight_page_lengths,
        metadata.prediction_weight_page_next,
        metadata.nal_page_heads,
        references.slice_reference_ids,
        references.frame_poc,
        references.frame_long_term,
        decoded.blocks.coefficient_positions,
        decoded.blocks.coefficient_values,
        output.values,
        output.states,
        output.status,
        output.live_task_count,
        output.completed_task_count,
        output.resident_worker_blocks,
        output.maximum_cluster_blocks,
        output.maximum_rank_population,
    )
    return output


__all__ = [
    "AvcMacroblockSampleRelation",
    "allocate_avc_macroblock_sample_relation",
    "reconstruct_avc_macroblock_samples_out",
]
