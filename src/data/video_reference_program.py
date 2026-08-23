"""Resolve AVC decode-span reference lists entirely on the device."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .device_transition_program import (
    DeviceTransitionWorkspace,
    allocate_device_transition_workspace,
    bounded_transition_worker_blocks,
)
from .video_serial_ring import AvcScheduledVideoProgram


class AvcReferenceProgramRelation(NamedTuple):
    frame_poc: torch.Tensor
    frame_reference: torch.Tensor
    frame_long_term: torch.Tensor
    frame_sample_slots: torch.Tensor
    packet_demand_ids: torch.Tensor
    slice_reference_ids: torch.Tensor
    slice_reference_counts: torch.Tensor
    demand_status: torch.Tensor
    state_arena: torch.Tensor
    transitions: DeviceTransitionWorkspace
    worker_blocks: int


def allocate_avc_reference_program(
    program: AvcScheduledVideoProgram,
    *,
    demand_capacity: int,
) -> AvcReferenceProgramRelation:
    """Allocate one counted lookup relation for a scheduled decode span."""

    decoded = program.decoded
    device = decoded.slices.values.device
    packet_capacity = decoded.nal.packet_counts.shape[0]
    nal_capacity = decoded.slices.values.shape[0]
    state_bytes = int(
        torch.ops.attn_demo_video_cuda.avc_reference_transition_state_bytes()
    )
    transition_reference = torch.empty(
        demand_capacity, dtype=torch.int64, device=device
    )
    return AvcReferenceProgramRelation(
        frame_poc=torch.empty(
            packet_capacity, dtype=torch.int32, device=device
        ),
        frame_reference=torch.empty(
            packet_capacity, dtype=torch.uint8, device=device
        ),
        frame_long_term=torch.empty(
            packet_capacity, dtype=torch.uint8, device=device
        ),
        frame_sample_slots=torch.empty(
            packet_capacity, dtype=torch.int32, device=device
        ),
        packet_demand_ids=torch.empty(
            packet_capacity, dtype=torch.int32, device=device
        ),
        slice_reference_ids=torch.empty(
            nal_capacity, 2, 32, dtype=torch.int64, device=device
        ),
        slice_reference_counts=torch.empty(
            nal_capacity, 2, dtype=torch.uint8, device=device
        ),
        demand_status=torch.empty(
            demand_capacity, dtype=torch.int32, device=device
        ),
        state_arena=torch.empty(
            demand_capacity,
            state_bytes,
            dtype=torch.uint8,
            device=device,
        ),
        transitions=allocate_device_transition_workspace(
            transition_reference
        ),
        worker_blocks=bounded_transition_worker_blocks(
            torch.ops.attn_demo_video_cuda
            .avc_reference_compiled_properties(transition_reference),
            demand_capacity,
        ),
    )


def resolve_avc_reference_program_out(
    program: AvcScheduledVideoProgram,
    output: AvcReferenceProgramRelation,
) -> AvcReferenceProgramRelation:
    """Resolve every slice list and DPB transition within each decode span."""

    decoded = program.decoded
    metadata = decoded.prediction_metadata
    demand_count = program.demand_access_unit_offsets.shape[0] - 1
    transitions = output.transitions
    torch.ops.attn_demo_video_cuda.resolve_avc_reference_program_out(
        program.demand_access_unit_offsets,
        decoded.nal.packet_offsets,
        decoded.slices.valid,
        decoded.slices.values,
        decoded.sequence_values,
        decoded.picture_values,
        metadata.reference_modifications,
        metadata.reference_markings,
        metadata.reference_modification_page_lengths,
        metadata.reference_marking_page_lengths,
        metadata.reference_modification_page_next,
        metadata.reference_marking_page_next,
        metadata.nal_page_heads,
        output.frame_poc,
        output.frame_reference,
        output.frame_long_term,
        output.frame_sample_slots,
        output.packet_demand_ids,
        output.slice_reference_ids,
        output.slice_reference_counts,
        output.demand_status[:demand_count],
        output.state_arena[:demand_count],
        transitions.queue_rows,
        transitions.queue_sequence,
        transitions.queue_head,
        transitions.queue_tail,
        transitions.outstanding_count,
        transitions.complete,
        output.worker_blocks,
    )
    return output


__all__ = [
    "AvcReferenceProgramRelation",
    "allocate_avc_reference_program",
    "resolve_avc_reference_program_out",
]
