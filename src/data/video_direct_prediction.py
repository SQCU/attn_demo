"""Normalize AVC direct prediction into the ordinary prediction relation."""

from __future__ import annotations

import torch

from .video_reference_program import AvcReferenceProgramRelation
from .video_serial_ring import AvcScheduledVideoProgram


def resolve_avc_direct_predictions_out(
    program: AvcScheduledVideoProgram,
    references: AvcReferenceProgramRelation,
    status: torch.Tensor,
) -> torch.Tensor:
    """Replace direct syntax rows with explicit reference and motion operands."""

    decoded = program.decoded
    torch.ops.attn_demo_video_cuda.resolve_avc_direct_predictions_out(
        decoded.topology.macroblocks,
        decoded.topology.macroblocks_per_packet,
        decoded.blocks.predictions,
        decoded.slices.values,
        decoded.sequence_values,
        decoded.picture_values,
        references.slice_reference_ids,
        references.slice_reference_counts,
        references.frame_poc,
        references.frame_long_term,
        status,
    )
    return status


__all__ = ["resolve_avc_direct_predictions_out"]
