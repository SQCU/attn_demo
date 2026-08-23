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
from .video_sample_dependency_graph import AvcSampleDependencyGraph
from .video_serial_ring import AvcScheduledVideoProgram


class AvcMacroblockSampleRelation(NamedTuple):
    values: torch.Tensor
    states: torch.Tensor
    status: torch.Tensor
    transitions: DeviceTransitionWorkspace
    live_task_count: torch.Tensor
    completed_task_count: torch.Tensor
    resident_worker_blocks: int


def allocate_avc_macroblock_sample_relation(
    queries: AvcMomentQueryWorkspace,
) -> AvcMacroblockSampleRelation:
    capacity = queries.relation.unique_macroblock_keys.shape[0]
    device = queries.relation.unique_macroblock_keys.device
    return AvcMacroblockSampleRelation(
        values=torch.empty(capacity, 384, dtype=torch.uint8, device=device),
        states=torch.empty(capacity, dtype=torch.uint8, device=device),
        status=queries.relation.status,
        transitions=allocate_device_transition_workspace(
            torch.empty(2 * capacity, dtype=torch.int64, device=device)
        ),
        live_task_count=torch.empty((), dtype=torch.int64, device=device),
        completed_task_count=torch.empty((), dtype=torch.int64, device=device),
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
    graph: AvcSampleDependencyGraph,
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
        relation.unique_count,
        relation.unique_macroblock_keys,
        relation.unique_sample_requirements,
        queries.identity_hash_keys,
        queries.identity_hash_rows,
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
        graph.successor_offsets,
        graph.successors,
        graph.edge_count,
        graph.task_indegrees,
        output.values,
        output.states,
        output.status,
        transitions.queue_rows,
        transitions.queue_sequence,
        transitions.queue_head,
        transitions.queue_tail,
        transitions.outstanding_count,
        transitions.complete,
        output.live_task_count,
        output.completed_task_count,
        output.resident_worker_blocks,
    )
    return output


__all__ = [
    "AvcMacroblockSampleRelation",
    "allocate_avc_macroblock_sample_relation",
    "reconstruct_avc_macroblock_samples_out",
]
