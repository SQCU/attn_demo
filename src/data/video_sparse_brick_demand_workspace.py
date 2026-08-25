"""One shared coefficient-brick to AVC-demand functional."""

from __future__ import annotations

import torch

from .video_reference_program import AvcReferenceProgramRelation
from .video_serial_cuda import AvcDecodedVideoProgram
from .video_sparse_brick_workspace import VideoSparseBrickWorkspace
from .video_sparse_demand import AvcSparseDemandRelation


def append_video_sparse_brick_demands_out(
    workspace: VideoSparseBrickWorkspace,
    demand: AvcSparseDemandRelation,
    decoded: AvcDecodedVideoProgram,
    references: AvcReferenceProgramRelation,
) -> AvcSparseDemandRelation:
    """Append the future-width brick union to one counted demand relation."""

    torch.ops.attn_demo_video_cuda.append_avc_sparse_brick_demands_out(
        workspace.image_sizes,
        workspace.levels,
        workspace.active_document_count,
        workspace.active_scale_count,
        workspace.program.work.group_offsets,
        workspace.program.work.group_ids.numel(),
        workspace.program.document_capacity,
        workspace.program.cells_per_brick,
        workspace.document_packet_ids,
        workspace.packet_image_sizes,
        decoded.topology.macroblocks,
        decoded.topology.macroblocks_per_packet,
        decoded.blocks.predictions,
        decoded.blocks.transforms,
        decoded.slices.values,
        decoded.picture_values,
        references.slice_reference_ids,
        demand.hash_keys,
        demand.hash_rows,
        demand.unique_keys,
        demand.unique_program_rows,
        demand.unique_sample_requirements,
        demand.unique_count,
    )
    return demand


__all__ = [
    "append_video_sparse_brick_demands_out",
]
