"""Compile sparse AVC sample dependencies into a device CSR relation."""

from __future__ import annotations

from typing import NamedTuple

import torch

from src.terminal_host import terminal_host_scalar

from .video_moment_query import AvcMomentQueryWorkspace
from .video_reference_program import AvcReferenceProgramRelation
from .video_serial_ring import AvcScheduledVideoProgram


class AvcSampleDependencyGraph(NamedTuple):
    predecessor_counts: torch.Tensor
    successor_offsets: torch.Tensor
    successor_cursors: torch.Tensor
    task_indegrees: torch.Tensor
    successors: torch.Tensor
    edge_count: torch.Tensor
    scan_workspace: torch.Tensor


def allocate_avc_sample_dependency_graph(
    queries: AvcMomentQueryWorkspace,
) -> AvcSampleDependencyGraph:
    reference = queries.relation.unique_macroblock_keys
    unique_capacity = reference.shape[0]
    task_capacity = 3 * unique_capacity
    predecessor_counts = torch.empty(
        task_capacity + 1, dtype=torch.int64, device=reference.device
    )
    scan_workspace_bytes = int(
        torch.ops.attn_demo_video_cuda
        .avc_sample_dependency_scan_workspace_bytes(predecessor_counts)
    )
    return AvcSampleDependencyGraph(
        predecessor_counts=predecessor_counts,
        successor_offsets=torch.empty_like(predecessor_counts),
        successor_cursors=torch.empty(
            task_capacity, dtype=torch.int64, device=reference.device
        ),
        task_indegrees=torch.empty(
            task_capacity, dtype=torch.int32, device=reference.device
        ),
        successors=torch.empty(
            max(unique_capacity, 1),
            dtype=torch.int32,
            device=reference.device,
        ),
        edge_count=torch.empty((), dtype=torch.int64, device=reference.device),
        scan_workspace=torch.empty(
            scan_workspace_bytes, dtype=torch.uint8, device=reference.device
        ),
    )


def _compile_avc_sample_dependency_graph_out(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    references: AvcReferenceProgramRelation,
    image_sizes: torch.Tensor,
    output: AvcSampleDependencyGraph,
) -> AvcSampleDependencyGraph:
    decoded = program.decoded
    relation = queries.relation
    torch.ops.attn_demo_video_cuda.compile_avc_sample_dependency_graph_out(
        relation.unique_count,
        relation.unique_macroblock_keys,
        relation.unique_sample_requirements,
        queries.identity_hash_keys,
        queries.identity_hash_rows,
        decoded.topology.macroblocks_per_packet,
        image_sizes,
        decoded.topology.macroblocks,
        decoded.blocks.predictions,
        decoded.slices.values,
        references.slice_reference_ids,
        output.predecessor_counts,
        output.successor_offsets,
        output.successor_cursors,
        output.task_indegrees,
        output.successors,
        output.edge_count,
        output.scan_workspace,
        relation.status,
    )
    return output


def compile_avc_sample_dependency_graph_out(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    references: AvcReferenceProgramRelation,
    image_sizes: torch.Tensor,
    output: AvcSampleDependencyGraph,
) -> AvcSampleDependencyGraph:
    """Compile exact CSR storage, growing only its exhausted edge carrier."""

    output = _compile_avc_sample_dependency_graph_out(
        program, queries, references, image_sizes, output
    )
    required_edges = int(terminal_host_scalar(output.edge_count))
    if required_edges <= output.successors.numel():
        return output
    grown = output._replace(
        successors=torch.empty(
            required_edges, dtype=torch.int32, device=output.successors.device
        )
    )
    return _compile_avc_sample_dependency_graph_out(
        program, queries, references, image_sizes, grown
    )


__all__ = [
    "AvcSampleDependencyGraph",
    "allocate_avc_sample_dependency_graph",
    "compile_avc_sample_dependency_graph_out",
]
