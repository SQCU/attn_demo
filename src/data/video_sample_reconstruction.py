"""Reconstruct counted AVC macroblock samples without a raster frame."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_macroblock_residual import AvcMacroblockResidualRelation
from .video_moment_query import AvcMomentQueryWorkspace
from .video_reference_program import AvcReferenceProgramRelation
from .video_sample_schedule import AvcSampleScheduleRelation
from .video_serial_ring import AvcScheduledVideoProgram


class AvcMacroblockSampleRelation(NamedTuple):
    values: torch.Tensor
    states: torch.Tensor
    demand_status: torch.Tensor
    task_states: torch.Tensor
    task_completions: torch.Tensor
    finished_demand_count: torch.Tensor
    resident_worker_blocks: int


def allocate_avc_macroblock_sample_relation(
    queries: AvcMomentQueryWorkspace,
    demand_offsets: torch.Tensor,
) -> AvcMacroblockSampleRelation:
    capacity = queries.relation.unique_macroblock_keys.shape[0]
    device = queries.relation.unique_macroblock_keys.device
    return AvcMacroblockSampleRelation(
        values=torch.empty(capacity, 384, dtype=torch.uint8, device=device),
        states=torch.empty(capacity, dtype=torch.uint8, device=device),
        demand_status=torch.empty(
            demand_offsets.shape[0] - 1,
            dtype=torch.int32,
            device=device,
        ),
        task_states=torch.empty(
            demand_offsets.shape[0] - 1,
            dtype=torch.int64,
            device=device,
        ),
        task_completions=torch.empty(
            demand_offsets.shape[0] - 1,
            dtype=torch.int32,
            device=device,
        ),
        finished_demand_count=torch.empty(
            (), dtype=torch.int32, device=device
        ),
        resident_worker_blocks=int(
            torch.ops.attn_demo_video_cuda
            .avc_sparse_sample_reconstruction_worker_blocks(
                queries.relation.unique_macroblock_keys
            )
        ),
    )


def reconstruct_avc_macroblock_samples_out(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    schedule: AvcSampleScheduleRelation,
    references: AvcReferenceProgramRelation,
    residuals: AvcMacroblockResidualRelation,
    image_sizes: torch.Tensor,
    pictures: torch.Tensor,
    output: AvcMacroblockSampleRelation,
) -> AvcMacroblockSampleRelation:
    decoded = program.decoded
    relation = queries.relation
    metadata = decoded.prediction_metadata
    torch.ops.attn_demo_video_cuda.reconstruct_avc_sparse_samples_out(
        program.demand_access_unit_offsets,
        relation.unique_count,
        relation.unique_macroblock_keys,
        relation.unique_sample_requirements,
        queries.identity_hash_keys,
        queries.identity_hash_rows,
        schedule.wave_offsets,
        schedule.wave_rows,
        schedule.wave_count,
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
        residuals.values,
        output.values,
        output.states,
        output.demand_status,
        output.task_states,
        output.task_completions,
        output.finished_demand_count,
        output.resident_worker_blocks,
    )
    return output


__all__ = [
    "AvcMacroblockSampleRelation",
    "allocate_avc_macroblock_sample_relation",
    "reconstruct_avc_macroblock_samples_out",
]
