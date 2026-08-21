"""Compile stream-authored AVC color state into document-local transforms."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_serial_cuda import AvcDecodedVideoProgram


class AvcDocumentColorWorkspace(NamedTuple):
    packet_sequence_rows: torch.Tensor
    transforms: torch.Tensor
    unspecified_stream_values: torch.Tensor
    status: torch.Tensor


def allocate_avc_document_color_workspace(
    reference: torch.Tensor,
    *,
    packet_capacity: int,
    document_capacity: int,
    unspecified_matrix_coefficients: int,
    unspecified_full_range: bool,
) -> AvcDocumentColorWorkspace:
    """Allocate color storage; unspecified stream values are config operands."""

    return AvcDocumentColorWorkspace(
        packet_sequence_rows=torch.empty(
            packet_capacity, dtype=torch.int64, device=reference.device
        ),
        transforms=torch.empty(
            document_capacity, 3, 4, dtype=torch.float32,
            device=reference.device,
        ),
        unspecified_stream_values=torch.tensor(
            (unspecified_matrix_coefficients, int(unspecified_full_range)),
            dtype=torch.int64,
            device=reference.device,
        ),
        status=torch.empty((), dtype=torch.int32, device=reference.device),
    )


def compile_avc_document_color_transforms_out(
    program: AvcDecodedVideoProgram,
    document_packet_ids: torch.Tensor,
    active_document_count: torch.Tensor,
    output: AvcDocumentColorWorkspace,
) -> torch.Tensor:
    """Map each document's actual slice/PPS/SPS relation to RGB coefficients."""

    torch.ops.attn_demo_video_cuda.compile_avc_document_color_transforms_out(
        program.slices.values,
        program.slices.valid,
        program.sequence_values,
        program.picture_values,
        document_packet_ids,
        active_document_count,
        output.unspecified_stream_values,
        output.packet_sequence_rows,
        output.transforms,
        output.status,
    )
    return output.transforms


__all__ = [
    "AvcDocumentColorWorkspace",
    "allocate_avc_document_color_workspace",
    "compile_avc_document_color_transforms_out",
]
