"""Sparse address index over a counted direct-video syntax program."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_serial_cuda import AvcProgramDeviceRelation


class AvcProgramIndex(NamedTuple):
    macroblock_keys: torch.Tensor
    macroblock_rows: torch.Tensor
    identity_keys: torch.Tensor
    identity_rows: torch.Tensor
    prediction_heads: torch.Tensor
    prediction_next: torch.Tensor
    transform_heads: torch.Tensor
    transform_next: torch.Tensor
    status: torch.Tensor


class AvcProgramIndexWorkspace(NamedTuple):
    index: AvcProgramIndex
    unsorted_macroblock_keys: torch.Tensor
    unsorted_macroblock_rows: torch.Tensor
    sort_workspace: torch.Tensor


def _power_of_two_at_least(value: int) -> int:
    return 1 << max(1, value - 1).bit_length()


def allocate_avc_program_index_workspace(
    program: AvcProgramDeviceRelation,
) -> AvcProgramIndexWorkspace:
    """Allocate only O(physical sparse program capacity) index storage."""

    device = program.macroblocks.device
    macroblocks = program.macroblocks.shape[0]
    predictions = program.predictions.shape[0]
    transforms = program.transforms.shape[0]
    identity_capacity = _power_of_two_at_least(2 * macroblocks)
    sort_bytes = int(
        torch.ops.attn_demo_video_cuda.avc_program_index_sort_workspace_bytes(
            macroblocks
        )
    )
    return AvcProgramIndexWorkspace(
        index=AvcProgramIndex(
            macroblock_keys=torch.empty(
                macroblocks, dtype=torch.int64, device=device
            ),
            macroblock_rows=torch.empty(
                macroblocks, dtype=torch.int64, device=device
            ),
            identity_keys=torch.empty(
                identity_capacity, dtype=torch.int64, device=device
            ),
            identity_rows=torch.empty(
                identity_capacity, dtype=torch.int64, device=device
            ),
            prediction_heads=torch.empty(
                macroblocks, dtype=torch.int64, device=device
            ),
            prediction_next=torch.empty(
                predictions, dtype=torch.int64, device=device
            ),
            transform_heads=torch.empty(
                macroblocks, dtype=torch.int64, device=device
            ),
            transform_next=torch.empty(
                transforms, dtype=torch.int64, device=device
            ),
            status=torch.empty((), dtype=torch.int32, device=device),
        ),
        unsorted_macroblock_keys=torch.empty(
            macroblocks, dtype=torch.int64, device=device
        ),
        unsorted_macroblock_rows=torch.empty(
            macroblocks, dtype=torch.int64, device=device
        ),
        sort_workspace=torch.empty(sort_bytes, dtype=torch.uint8, device=device),
    )


def index_avc_program_out(
    program: AvcProgramDeviceRelation,
    workspace: AvcProgramIndexWorkspace,
) -> AvcProgramIndex:
    """Publish interval lookup plus prediction/transform adjacency on device."""

    output = workspace.index
    torch.ops.attn_demo_video_cuda.index_avc_program_out(
        program.macroblocks,
        program.predictions,
        program.transforms,
        program.page_counts,
        program.macroblock_page_lengths,
        program.prediction_page_lengths,
        program.transform_page_lengths,
        workspace.unsorted_macroblock_keys,
        workspace.unsorted_macroblock_rows,
        output.macroblock_keys,
        output.macroblock_rows,
        output.identity_keys,
        output.identity_rows,
        output.prediction_heads,
        output.prediction_next,
        output.transform_heads,
        output.transform_next,
        output.status,
        workspace.sort_workspace,
    )
    return output


__all__ = [
    "AvcProgramIndex",
    "AvcProgramIndexWorkspace",
    "allocate_avc_program_index_workspace",
    "index_avc_program_out",
]
