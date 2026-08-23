"""Group sparse AVC moment contributions by decoded access unit."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryRelation


class AvcPacketMomentSchedule(NamedTuple):
    packet_counts: torch.Tensor
    packet_offsets: torch.Tensor
    packet_cursors: torch.Tensor
    contribution_rows: torch.Tensor
    scan_workspace: torch.Tensor
    status: torch.Tensor


def allocate_avc_packet_moment_schedule(
    queries: AvcMomentQueryRelation,
    *,
    packet_capacity: int,
) -> AvcPacketMomentSchedule:
    """Allocate one packet-segmented permutation of contributions."""

    device = queries.contribution_query_ids.device
    packet_counts = torch.empty(
        packet_capacity, dtype=torch.int64, device=device
    )
    workspace_bytes = int(
        torch.ops.attn_demo_video_cuda
        .avc_packet_moment_schedule_workspace_bytes(packet_counts)
    )
    return AvcPacketMomentSchedule(
        packet_counts=packet_counts,
        packet_offsets=torch.empty(
            packet_capacity + 1, dtype=torch.int64, device=device
        ),
        packet_cursors=torch.empty(
            packet_capacity + 1, dtype=torch.int64, device=device
        ),
        contribution_rows=torch.empty_like(
            queries.contribution_query_ids
        ),
        scan_workspace=torch.empty(
            workspace_bytes, dtype=torch.uint8, device=device
        ),
        status=torch.empty((), dtype=torch.int32, device=device),
    )


def compile_avc_packet_moment_schedule_out(
    queries: AvcMomentQueryRelation,
    output: AvcPacketMomentSchedule,
) -> AvcPacketMomentSchedule:
    """Compile query-major contributions into packet segments."""

    torch.ops.attn_demo_video_cuda.compile_avc_packet_moment_schedule_out(
        queries.contribution_count,
        queries.contribution_unique_rows,
        queries.unique_macroblock_keys,
        output.packet_counts,
        output.packet_offsets,
        output.packet_cursors,
        output.contribution_rows,
        output.scan_workspace,
        output.status,
    )
    return output


__all__ = [
    "AvcPacketMomentSchedule",
    "allocate_avc_packet_moment_schedule",
    "compile_avc_packet_moment_schedule_out",
]
