"""Sparse Haar-moment queries compiled against a device AVC program."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_serial_cuda import AvcMacroblockPublicationOperand


class AvcMomentQueryRelation(NamedTuple):
    document_ids: torch.Tensor
    work_ids: torch.Tensor
    cells: torch.Tensor
    quadrants: torch.Tensor
    bounds: torch.Tensor
    normalization_spans: torch.Tensor
    valid: torch.Tensor
    contribution_begins: torch.Tensor
    contribution_lengths: torch.Tensor
    contribution_unique_rows: torch.Tensor
    contribution_query_ids: torch.Tensor
    contribution_count: torch.Tensor
    unique_macroblock_keys: torch.Tensor
    unique_program_rows: torch.Tensor
    unique_sample_requirements: torch.Tensor
    processed_sample_requirements: torch.Tensor
    unique_count: torch.Tensor
    status: torch.Tensor


class AvcMomentQueryWorkspace(NamedTuple):
    relation: AvcMomentQueryRelation
    identity_hash_keys: torch.Tensor
    identity_hash_rows: torch.Tensor
    contribution_scan_workspace: torch.Tensor
    publish_all: torch.Tensor
    document_capacity: int
    cells_per_brick: int


def _power_of_two_at_least(value: int) -> int:
    return 1 << max(1, value - 1).bit_length()


def allocate_avc_moment_query_workspace(
    reference: torch.Tensor,
    *,
    work_capacity: int,
    document_capacity: int,
    cells_per_brick: int,
    contribution_capacity: int,
    unique_macroblock_capacity: int,
) -> AvcMomentQueryWorkspace:
    """Allocate O(queried moments + intersected sparse macroblocks)."""

    device = reference.device
    query_capacity = work_capacity * cells_per_brick * 4
    hash_capacity = _power_of_two_at_least(2 * unique_macroblock_capacity)
    contribution_lengths = torch.empty(
        query_capacity, dtype=torch.int64, device=device
    )
    relation = AvcMomentQueryRelation(
            document_ids=torch.empty(
                query_capacity, dtype=torch.int64, device=device
            ),
            work_ids=torch.empty(
                query_capacity, dtype=torch.int64, device=device
            ),
            cells=torch.empty(
                query_capacity, dtype=torch.int32, device=device
            ),
            quadrants=torch.empty(
                query_capacity, dtype=torch.int32, device=device
            ),
            bounds=torch.empty(
                query_capacity, 4, dtype=torch.int32, device=device
            ),
            normalization_spans=torch.empty(
                query_capacity, dtype=torch.float32, device=device
            ),
            valid=torch.empty(
                query_capacity, dtype=torch.uint8, device=device
            ),
            contribution_begins=torch.empty(
                query_capacity + 1, dtype=torch.int64, device=device
            ),
            contribution_lengths=contribution_lengths,
            contribution_unique_rows=torch.empty(
                contribution_capacity, dtype=torch.int64, device=device
            ),
            contribution_query_ids=torch.empty(
                contribution_capacity, dtype=torch.int64, device=device
            ),
            contribution_count=torch.empty(
                (), dtype=torch.int64, device=device
            ),
            unique_macroblock_keys=torch.empty(
                unique_macroblock_capacity, dtype=torch.int64, device=device
            ),
            unique_program_rows=torch.empty(
                unique_macroblock_capacity, dtype=torch.int64, device=device
            ),
            unique_sample_requirements=torch.empty(
                unique_macroblock_capacity, dtype=torch.int32, device=device
            ),
            processed_sample_requirements=torch.empty(
                unique_macroblock_capacity, dtype=torch.int32, device=device
            ),
            unique_count=torch.empty((), dtype=torch.int64, device=device),
            status=torch.empty((), dtype=torch.int32, device=device),
        )
    scan_workspace_bytes = int(
        torch.ops.attn_demo_video_cuda.avc_moment_query_scan_workspace_bytes(
            contribution_lengths
        )
    )
    return AvcMomentQueryWorkspace(
        relation=relation,
        identity_hash_keys=torch.empty(
            hash_capacity, dtype=torch.int64, device=device
        ),
        identity_hash_rows=torch.empty(
            hash_capacity, dtype=torch.int64, device=device
        ),
        contribution_scan_workspace=torch.empty(
            scan_workspace_bytes, dtype=torch.uint8, device=device
        ),
        publish_all=torch.zeros((), dtype=torch.uint8, device=device),
        document_capacity=document_capacity,
        cells_per_brick=cells_per_brick,
    )


def compile_avc_moment_demand_out(
    workspace: AvcMomentQueryWorkspace,
    *,
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    document_packet_ids: torch.Tensor,
    active_document_count: torch.Tensor,
    active_scale_count: torch.Tensor,
    work_group_ids: torch.Tensor,
    work_local_units: torch.Tensor,
    publish_topology: torch.Tensor,
    topology_macroblocks_per_packet: int,
) -> AvcMacroblockPublicationOperand:
    """Compile queried Haar quadrants before entropy publication."""

    output = workspace.relation
    torch.ops.attn_demo_video_cuda.compile_avc_moment_demand_out(
        image_sizes,
        levels,
        document_packet_ids,
        active_document_count,
        active_scale_count,
        work_group_ids,
        work_local_units,
        workspace.document_capacity,
        workspace.cells_per_brick,
        output.document_ids,
        output.work_ids,
        output.cells,
        output.quadrants,
        output.bounds,
        output.normalization_spans,
        output.valid,
        output.contribution_begins,
        output.contribution_lengths,
        output.contribution_unique_rows,
        output.contribution_query_ids,
        output.contribution_count,
        workspace.contribution_scan_workspace,
        output.unique_macroblock_keys,
        output.unique_program_rows,
        output.unique_sample_requirements,
        output.processed_sample_requirements,
        output.unique_count,
        workspace.identity_hash_keys,
        workspace.identity_hash_rows,
        publish_topology,
        topology_macroblocks_per_packet,
        output.status,
    )
    return AvcMacroblockPublicationOperand(
        hash_keys=workspace.identity_hash_keys,
        hash_rows=workspace.identity_hash_rows,
        program_rows=output.unique_program_rows,
        publish_all=workspace.publish_all,
        publish_topology=publish_topology,
    )


def compile_avc_sample_demand_out(
    workspace: AvcMomentQueryWorkspace,
    *,
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    document_packet_ids: torch.Tensor,
    active_document_count: torch.Tensor,
    active_scale_count: torch.Tensor,
    work_group_ids: torch.Tensor,
    work_local_units: torch.Tensor,
    publish_topology: torch.Tensor,
    topology_macroblocks_per_packet: int,
) -> AvcMacroblockPublicationOperand:
    """Compile only the keyed sample closure roots for a future superwindow."""

    output = workspace.relation
    torch.ops.attn_demo_video_cuda.compile_avc_sample_demand_out(
        image_sizes,
        levels,
        document_packet_ids,
        active_document_count,
        active_scale_count,
        work_group_ids,
        work_local_units,
        workspace.document_capacity,
        workspace.cells_per_brick,
        output.unique_macroblock_keys,
        output.unique_program_rows,
        output.unique_sample_requirements,
        output.processed_sample_requirements,
        output.unique_count,
        workspace.identity_hash_keys,
        workspace.identity_hash_rows,
        publish_topology,
        topology_macroblocks_per_packet,
        output.status,
    )
    return AvcMacroblockPublicationOperand(
        hash_keys=workspace.identity_hash_keys,
        hash_rows=workspace.identity_hash_rows,
        program_rows=output.unique_program_rows,
        publish_all=workspace.publish_all,
        publish_topology=publish_topology,
    )


def resolve_avc_moment_queries_out(
    workspace: AvcMomentQueryWorkspace,
) -> AvcMomentQueryRelation:
    """Validate the direct publication relation after entropy lowering."""

    output = workspace.relation
    torch.ops.attn_demo_video_cuda.resolve_avc_moment_queries_out(
        output.unique_count,
        output.unique_program_rows,
        output.status,
    )
    return output


__all__ = [
    "AvcMomentQueryRelation",
    "AvcMomentQueryWorkspace",
    "AvcMacroblockPublicationOperand",
    "allocate_avc_moment_query_workspace",
    "compile_avc_moment_demand_out",
    "compile_avc_sample_demand_out",
    "resolve_avc_moment_queries_out",
]
