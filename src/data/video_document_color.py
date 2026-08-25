"""Compile stream-authored AVC color state into document-local transforms."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_serial_cuda import AvcDecodedVideoProgram


class AvcDocumentColorWorkspace(NamedTuple):
    packet_sequence_rows: torch.Tensor
    unspecified_stream_values: torch.Tensor


def allocate_avc_document_color_workspace(
    reference: torch.Tensor,
    *,
    packet_capacity: int,
    unspecified_matrix_coefficients: int,
    unspecified_full_range: bool,
) -> AvcDocumentColorWorkspace:
    """Allocate publication-reusable color lookup scratch and operands."""

    return AvcDocumentColorWorkspace(
        packet_sequence_rows=torch.empty(
            packet_capacity, dtype=torch.int64, device=reference.device
        ),
        unspecified_stream_values=torch.tensor(
            (unspecified_matrix_coefficients, int(unspecified_full_range)),
            dtype=torch.int64,
            device=reference.device,
        ),
    )


def compile_avc_document_color_transforms_out(
    program: AvcDecodedVideoProgram,
    document_packet_ids: torch.Tensor,
    active_document_count: torch.Tensor,
    workspace: AvcDocumentColorWorkspace,
    output: torch.Tensor,
) -> torch.Tensor:
    """Map each document's actual slice/PPS/SPS relation to RGB coefficients."""

    torch.ops.attn_demo_video_cuda.compile_avc_document_color_transforms_out(
        program.slices.values,
        program.slices.valid,
        program.sequence_values,
        program.picture_values,
        document_packet_ids,
        active_document_count,
        workspace.unspecified_stream_values,
        workspace.packet_sequence_rows,
        output,
    )
    return output


__all__ = [
    "AvcDocumentColorWorkspace",
    "allocate_avc_document_color_workspace",
    "compile_avc_document_color_transforms_out",
]
