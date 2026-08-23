"""Bounded AVC sample-ring reconstruction into sparse Haar moments."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .device_transition_program import (
    DeviceTransitionWorkspace,
    allocate_device_transition_workspace,
)
from .sparse_haar_moment_relation import HaarCoefficientMomentRelation
from .video_moment_query import AvcMomentQueryWorkspace
from .video_packet_moment_schedule import (
    AvcPacketMomentSchedule,
    allocate_avc_packet_moment_schedule,
    compile_avc_packet_moment_schedule_out,
)
from .video_query_child_moments import (
    AvcQueryChildMomentWorkspace,
    finish_avc_query_child_moments_out,
    initialize_avc_query_child_moments_out,
)
from .video_reference_program import AvcReferenceProgramRelation
from .video_serial_ring import AvcScheduledVideoProgram


class AvcStreamingMomentWorkspace(NamedTuple):
    packet_schedule: AvcPacketMomentSchedule
    sample_values: torch.Tensor
    sample_states: torch.Tensor
    transitions: DeviceTransitionWorkspace
    next_demand: torch.Tensor
    lane_demands: torch.Tensor
    packet_depths: torch.Tensor
    waves: torch.Tensor
    phases: torch.Tensor
    pending_tokens: torch.Tensor
    moment_cursors: torch.Tensor
    lane_status: torch.Tensor


def allocate_avc_streaming_moment_workspace(
    queries: AvcMomentQueryWorkspace,
    *,
    packet_capacity: int,
    macroblocks_per_packet: int,
    maximum_macroblock_height: int,
) -> AvcStreamingMomentWorkspace:
    """Allocate a fixed demand-lane × DPB-slot macroblock sample ring."""

    reference = queries.relation.work_ids
    device = reference.device
    demand_lanes = int(
        torch.ops.attn_demo_video_cuda.avc_streaming_demand_lanes()
    )
    sample_slots = int(
        torch.ops.attn_demo_video_cuda.avc_streaming_sample_slots()
    )
    transition_capacity = int(
        torch.ops.attn_demo_video_cuda.avc_streaming_transition_capacity(
            maximum_macroblock_height
        )
    )
    sample_rows = demand_lanes * sample_slots * macroblocks_per_packet
    transition_reference = torch.empty(
        transition_capacity, dtype=torch.int64, device=device
    )
    lane_reference = torch.empty(
        demand_lanes, dtype=torch.int64, device=device
    )
    return AvcStreamingMomentWorkspace(
        packet_schedule=allocate_avc_packet_moment_schedule(
            queries.relation, packet_capacity=packet_capacity
        ),
        sample_values=torch.empty(
            sample_rows, 384, dtype=torch.uint8, device=device
        ),
        sample_states=torch.empty(
            sample_rows, dtype=torch.uint8, device=device
        ),
        transitions=allocate_device_transition_workspace(
            transition_reference
        ),
        next_demand=torch.empty((), dtype=torch.int64, device=device),
        lane_demands=torch.empty_like(lane_reference),
        packet_depths=torch.empty_like(lane_reference),
        waves=torch.empty_like(lane_reference),
        phases=torch.empty(
            demand_lanes, dtype=torch.uint8, device=device
        ),
        pending_tokens=torch.empty_like(lane_reference),
        moment_cursors=torch.empty_like(lane_reference),
        lane_status=torch.empty(
            demand_lanes, dtype=torch.int32, device=device
        ),
    )


def reconstruct_avc_streaming_moments_out(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    demand_begins: torch.Tensor,
    demand_terminals: torch.Tensor,
    active_demand_count: torch.Tensor,
    packet_image_sizes: torch.Tensor,
    pictures: torch.Tensor,
    references: AvcReferenceProgramRelation,
    color_transform: torch.Tensor,
    work_group_ids: torch.Tensor,
    active_scale_count: torch.Tensor,
    moments: AvcQueryChildMomentWorkspace,
    workspace: AvcStreamingMomentWorkspace,
) -> HaarCoefficientMomentRelation:
    """Decode causal spans through a bounded ring and consume target packets."""

    decoded = program.decoded
    metadata = decoded.prediction_metadata
    schedule = compile_avc_packet_moment_schedule_out(
        queries.relation, workspace.packet_schedule
    )
    initialize_avc_query_child_moments_out(moments)
    transitions = workspace.transitions
    relation = queries.relation
    torch.ops.attn_demo_video_cuda.reconstruct_avc_streaming_moments_out(
        demand_begins,
        demand_terminals,
        active_demand_count,
        schedule.packet_offsets,
        schedule.contribution_rows,
        references.frame_sample_slots,
        packet_image_sizes,
        decoded.topology.macroblocks,
        decoded.topology.macroblocks_per_packet,
        decoded.blocks.predictions,
        decoded.blocks.transforms,
        decoded.blocks.coefficient_positions,
        decoded.blocks.coefficient_values,
        decoded.slices.values,
        pictures,
        metadata.prediction_weights,
        metadata.prediction_weight_page_lengths,
        metadata.prediction_weight_page_next,
        metadata.nal_page_heads,
        references.slice_reference_ids,
        references.frame_poc,
        references.frame_long_term,
        relation.document_ids,
        relation.work_ids,
        relation.cells,
        relation.quadrants,
        relation.bounds,
        relation.contribution_query_ids,
        relation.contribution_unique_rows,
        relation.unique_macroblock_keys,
        color_transform,
        queries.document_capacity,
        queries.cells_per_brick,
        moments.child_sums,
        moments.pixel_square_sums,
        moments.pixel_counts,
        workspace.sample_values,
        workspace.sample_states,
        transitions.queue_rows,
        transitions.queue_sequence,
        transitions.queue_head,
        transitions.queue_tail,
        transitions.outstanding_count,
        transitions.complete,
        workspace.next_demand,
        workspace.lane_demands,
        workspace.packet_depths,
        workspace.waves,
        workspace.phases,
        workspace.pending_tokens,
        workspace.moment_cursors,
        workspace.lane_status,
    )
    return finish_avc_query_child_moments_out(
        queries, work_group_ids, active_scale_count, moments
    )


__all__ = [
    "AvcStreamingMomentWorkspace",
    "allocate_avc_streaming_moment_workspace",
    "reconstruct_avc_streaming_moments_out",
]
