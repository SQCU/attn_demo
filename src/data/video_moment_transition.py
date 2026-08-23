"""AVC syntax relations to counted rectangle-valued moment transitions."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .device_transition_program import (
    DeviceTransitionWorkspace,
    allocate_device_transition_workspace,
)
from .video_moment_query import AvcMomentQueryWorkspace
from .video_reference_program import AvcReferenceProgramRelation
from .video_serial_ring import AvcScheduledVideoProgram


class AvcMomentTransitionWorkspace(NamedTuple):
    """Caller-owned work relation for prediction adjoints and corrections."""

    query_ids: torch.Tensor
    packet_ids: torch.Tensor
    bounds: torch.Tensor
    free_rows: torch.Tensor
    free_count: torch.Tensor
    active_count: torch.Tensor
    peak_count: torch.Tensor
    transitions: DeviceTransitionWorkspace
    translated_count: torch.Tensor
    worker_blocks: int


def allocate_avc_moment_transition_workspace(
    queries: AvcMomentQueryWorkspace,
    *,
    transition_capacity: int,
) -> AvcMomentTransitionWorkspace:
    """Allocate a high-water work arena independent of logical liveness."""

    query_capacity = queries.relation.document_ids.numel()
    if transition_capacity < query_capacity:
        raise ValueError("moment transition capacity is below query capacity")
    device = queries.relation.document_ids.device
    query_ids = torch.empty(
        transition_capacity, dtype=torch.int64, device=device
    )
    return AvcMomentTransitionWorkspace(
        query_ids=query_ids,
        packet_ids=torch.empty_like(query_ids),
        bounds=torch.empty(
            transition_capacity, 4, dtype=torch.int32, device=device
        ),
        free_rows=torch.empty_like(query_ids),
        free_count=torch.empty((), dtype=torch.int64, device=device),
        active_count=torch.empty((), dtype=torch.int64, device=device),
        peak_count=torch.empty((), dtype=torch.int64, device=device),
        transitions=allocate_device_transition_workspace(query_ids),
        translated_count=torch.empty((), dtype=torch.int64, device=device),
        worker_blocks=int(
            torch.ops.attn_demo_video_cuda.avc_moment_transition_worker_blocks(
                queries.relation.document_ids
            )
        ),
    )


def compile_avc_moment_transitions_out(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    document_packet_ids: torch.Tensor,
    packet_image_sizes: torch.Tensor,
    references: AvcReferenceProgramRelation,
    output: AvcMomentTransitionWorkspace,
) -> AvcMomentTransitionWorkspace:
    """Propagate exact translations and publish only nonlinear corrections."""

    decoded = program.decoded
    relation = queries.relation
    transitions = output.transitions
    torch.ops.attn_demo_video_cuda.compile_avc_moment_transitions_out(
        relation.document_ids,
        relation.bounds,
        relation.valid,
        document_packet_ids,
        packet_image_sizes,
        decoded.topology.macroblocks,
        decoded.topology.macroblocks_per_packet,
        decoded.blocks.predictions,
        decoded.slices.values,
        decoded.picture_values,
        references.slice_reference_ids,
        output.query_ids,
        output.packet_ids,
        output.bounds,
        output.free_rows,
        output.free_count,
        output.active_count,
        output.peak_count,
        queries.identity_hash_keys,
        queries.identity_hash_rows,
        relation.unique_macroblock_keys,
        relation.unique_program_rows,
        relation.unique_sample_requirements,
        relation.processed_sample_requirements,
        relation.unique_count,
        relation.contribution_query_ids,
        relation.contribution_unique_rows,
        relation.contribution_bounds,
        relation.contribution_count,
        transitions.queue_rows,
        transitions.queue_sequence,
        transitions.queue_head,
        transitions.queue_tail,
        transitions.outstanding_count,
        transitions.complete,
        output.translated_count,
        relation.status,
        output.worker_blocks,
    )
    return output


__all__ = [
    "AvcMomentTransitionWorkspace",
    "allocate_avc_moment_transition_workspace",
    "compile_avc_moment_transitions_out",
]
