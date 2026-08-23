"""High-water workspace execution for the continuous SIT public ABI."""

from __future__ import annotations

import torch

from src.terminal_host import terminal_host_scalar

from src.data.sparse_policy_operands import SparsityOperands
from src.dnn.modules.sparse_multilod_model import (
    ContinuousSpectralImageTokenizer,
)
from src.dnn.modules.sparse_multilod_types import (
    SparseMultiLODDecoding,
    SparseMultiLODEncoding,
    SparseMultiLODExecutionWorkspace,
    SparseMultiLODForward,
)
from src.dnn.modules.epsilon_ztc_field_types import EpsilonZTCFieldRVQCode


def execute_sit_with_capacity_growth(
    model: ContinuousSpectralImageTokenizer,
    prepared,
    sparsity_operands: SparsityOperands,
    *,
    initial_row_capacity: int,
    document_capacity: int,
    scale_capacity: int,
    metadata_token_capacity_per_document: int,
    workspace: SparseMultiLODExecutionWorkspace | None = None,
):
    """Execute one NFE, growing and replaying only at the arena boundary."""

    reference = prepared.execution_coefficients.values
    row_capacity = initial_row_capacity
    if (
        workspace is not None
        and workspace.decoder_projection.values.shape[1] != reference.shape[1]
    ):
        workspace = None
    while True:
        if workspace is None:
            workspace = model.allocate_execution_workspace(
                reference,
                row_capacity=row_capacity,
                document_capacity=document_capacity,
                scale_capacity=scale_capacity,
                metadata_token_capacity_per_document=(
                    metadata_token_capacity_per_document
                ),
                channel_lane_capacity=model.channel_lane_capacity_for_reference(
                    reference,
                    row_capacity,
                ),
            )
        forward: SparseMultiLODForward = model(
            prepared,
            workspace=workspace,
            sparsity_operands=sparsity_operands,
        )
        status = int(
            terminal_host_scalar(
                torch.bitwise_or(
                    forward.a_route.status,
                    forward.b_route.status,
                )
            )
        )
        if status == 0:
            return forward, workspace, row_capacity
        required = int(
            terminal_host_scalar(
                torch.maximum(
                    forward.a_route.required_row_capacity,
                    forward.b_route.required_row_capacity,
                )
            )
        )
        row_capacity = max(required, row_capacity * 2)
        workspace = None


def decode_sit_with_capacity_growth(
    model: ContinuousSpectralImageTokenizer,
    sparsity_operand: EpsilonZTCFieldRVQCode,
    encoding: SparseMultiLODEncoding,
    *,
    reference: torch.Tensor,
    initial_row_capacity: int,
    document_capacity: int,
    scale_capacity: int,
) -> tuple[SparseMultiLODDecoding, int]:
    """Decode one public encoding with the same high-water arena contract."""

    row_capacity = initial_row_capacity
    metadata_token_capacity_per_document = int(
        terminal_host_scalar(
            (
                encoding.metadata_document_offsets[1:]
                - encoding.metadata_document_offsets[:-1]
            ).max()
        )
    )
    while True:
        workspace = model.allocate_execution_workspace(
            reference,
            row_capacity=row_capacity,
            document_capacity=document_capacity,
            scale_capacity=scale_capacity,
            metadata_token_capacity_per_document=(
                metadata_token_capacity_per_document
            ),
            channel_lane_capacity=model.channel_lane_capacity_for_reference(
                reference,
                row_capacity,
            ),
        )
        model.prepare_decode_workspace(workspace)
        public = model.decode(
            sparsity_operand,
            encoding,
            workspace=workspace,
        )
        status = int(terminal_host_scalar(public.status))
        if status == 0:
            return public.decoding, row_capacity
        required = int(terminal_host_scalar(public.required_row_capacity))
        row_capacity = max(required, row_capacity * 2)


__all__ = [
    "decode_sit_with_capacity_growth",
    "execute_sit_with_capacity_growth",
]
