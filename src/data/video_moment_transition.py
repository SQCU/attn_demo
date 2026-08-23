"""AVC syntax relations to counted rectangle-valued moment contributions."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryWorkspace
from .video_reference_program import AvcReferenceProgramRelation
from .video_serial_ring import AvcScheduledVideoProgram


class AvcMomentTransitionWorkspace(NamedTuple):
    """Caller-owned rows for count, scan, map, and final scatter."""

    mapped_packet_ids: torch.Tensor
    mapped_bounds: torch.Tensor
    raw_query_ids: torch.Tensor
    raw_packet_ids: torch.Tensor
    raw_addresses: torch.Tensor
    raw_bounds: torch.Tensor
    output_lengths: torch.Tensor
    output_offsets: torch.Tensor
    scan_workspace: torch.Tensor
    raw_count: torch.Tensor
    translated_count: torch.Tensor


def allocate_avc_moment_transition_workspace(
    queries: AvcMomentQueryWorkspace,
    *,
    transition_capacity: int,
) -> AvcMomentTransitionWorkspace:
    """Allocate one bounded relation, never a recursive work queue."""

    query_capacity = queries.relation.document_ids.numel()
    if transition_capacity < query_capacity:
        raise ValueError("moment transition capacity is below query capacity")
    device = queries.relation.document_ids.device
    raw_query_ids = torch.empty(
        transition_capacity, dtype=torch.int64, device=device
    )
    output_lengths = torch.empty_like(raw_query_ids)
    scan_workspace_bytes = int(
        torch.ops.attn_demo_video_cuda
        .avc_moment_transition_scan_workspace_bytes(output_lengths)
    )
    return AvcMomentTransitionWorkspace(
        mapped_packet_ids=torch.empty(
            query_capacity, dtype=torch.int64, device=device
        ),
        mapped_bounds=torch.empty(
            query_capacity, 4, dtype=torch.int32, device=device
        ),
        raw_query_ids=raw_query_ids,
        raw_packet_ids=torch.empty_like(raw_query_ids),
        raw_addresses=torch.empty_like(raw_query_ids),
        raw_bounds=torch.empty(
            transition_capacity, 4, dtype=torch.int32, device=device
        ),
        output_lengths=output_lengths,
        output_offsets=torch.empty(
            transition_capacity + 1, dtype=torch.int64, device=device
        ),
        scan_workspace=torch.empty(
            scan_workspace_bytes, dtype=torch.uint8, device=device
        ),
        raw_count=torch.empty((), dtype=torch.int64, device=device),
        translated_count=torch.empty((), dtype=torch.int64, device=device),
    )


def compile_avc_moment_transitions_out(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    document_packet_ids: torch.Tensor,
    packet_image_sizes: torch.Tensor,
    references: AvcReferenceProgramRelation,
    output: AvcMomentTransitionWorkspace,
) -> AvcMomentTransitionWorkspace:
    """Count, scan, map prediction adjoints, and scatter exact corrections."""

    decoded = program.decoded
    relation = queries.relation
    torch.ops.attn_demo_video_cuda.compile_avc_moment_transitions_out(
        relation.document_ids,
        relation.bounds,
        relation.valid,
        relation.contribution_begins,
        relation.contribution_lengths,
        document_packet_ids,
        packet_image_sizes,
        decoded.topology.macroblocks,
        decoded.topology.macroblocks_per_packet,
        decoded.blocks.predictions,
        decoded.blocks.transforms,
        decoded.slices.values,
        decoded.picture_values,
        references.slice_reference_ids,
        output.mapped_packet_ids,
        output.mapped_bounds,
        output.raw_query_ids,
        output.raw_packet_ids,
        output.raw_addresses,
        output.raw_bounds,
        output.output_lengths,
        output.output_offsets,
        output.scan_workspace,
        output.raw_count,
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
        output.translated_count,
        relation.status,
    )
    return output


__all__ = [
    "AvcMomentTransitionWorkspace",
    "allocate_avc_moment_transition_workspace",
    "compile_avc_moment_transitions_out",
]
