"""Reconstruct counted AVC macroblock samples without a raster frame."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .device_transition_program import (
    DeviceTransitionWorkspace,
    allocate_device_transition_workspace,
)
from .video_macroblock_residual import AvcMacroblockResidualRelation
from .video_moment_query import AvcMomentQueryWorkspace
from .video_reference_program import AvcReferenceProgramRelation
from .video_sample_schedule import AvcSampleScheduleRelation
from .video_serial_ring import AvcScheduledVideoProgram


class AvcMacroblockSampleRelation(NamedTuple):
    values: torch.Tensor
    states: torch.Tensor
    demand_status: torch.Tensor
    transitions: DeviceTransitionWorkspace
    packet_depths: torch.Tensor
    waves: torch.Tensor
    phases: torch.Tensor
    pending_rows: torch.Tensor


def allocate_avc_macroblock_sample_relation(
    queries: AvcMomentQueryWorkspace,
    *,
    demand_capacity: int,
) -> AvcMacroblockSampleRelation:
    capacity = queries.relation.unique_macroblock_keys.shape[0]
    device = queries.relation.unique_macroblock_keys.device
    transition_reference = torch.empty(
        capacity + demand_capacity,
        dtype=torch.int64,
        device=device,
    )
    return AvcMacroblockSampleRelation(
        values=torch.empty(capacity, 384, dtype=torch.uint8, device=device),
        states=torch.empty(capacity, dtype=torch.uint8, device=device),
        demand_status=torch.empty(
            demand_capacity,
            dtype=torch.int32,
            device=device,
        ),
        transitions=allocate_device_transition_workspace(
            transition_reference
        ),
        packet_depths=torch.empty(
            demand_capacity, dtype=torch.int64, device=device
        ),
        waves=torch.empty(demand_capacity, dtype=torch.int64, device=device),
        phases=torch.empty(demand_capacity, dtype=torch.uint8, device=device),
        pending_rows=torch.empty(
            demand_capacity, dtype=torch.int64, device=device
        ),
    )


def reconstruct_avc_macroblock_samples_out(
    program: AvcScheduledVideoProgram,
    demand_begins: torch.Tensor,
    demand_terminals: torch.Tensor,
    active_demand_count: torch.Tensor,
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
    transitions = output.transitions
    torch.ops.attn_demo_video_cuda.reconstruct_avc_sparse_samples_out(
        demand_begins,
        demand_terminals,
        active_demand_count,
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
        transitions.queue_rows,
        transitions.queue_sequence,
        transitions.queue_head,
        transitions.queue_tail,
        transitions.outstanding_count,
        transitions.complete,
        output.packet_depths,
        output.waves,
        output.phases,
        output.pending_rows,
    )
    return output


__all__ = [
    "AvcMacroblockSampleRelation",
    "allocate_avc_macroblock_sample_relation",
    "reconstruct_avc_macroblock_samples_out",
]
