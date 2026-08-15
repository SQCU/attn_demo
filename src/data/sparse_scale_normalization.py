"""Shared interpretation of sparse scale-normalization metadata."""

from __future__ import annotations

import torch
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
)

from .sparse_metadata_triton import (
    SparseScaleDecodeWorkspace,
    decode_sparse_scale_program,
)


def sparse_scale_input_scales_from_metadata_rows(
    rows: PackedIntegerDescriptorRows | torch.Tensor,
    *,
    document_scale_counts: torch.Tensor,
    scale_count: int,
    fractional_bits: int,
    workspace: SparseScaleDecodeWorkspace,
) -> torch.Tensor:
    """Evaluate learned normalization programs on public scale geometry."""

    return decode_sparse_scale_program(
        rows.values if isinstance(rows, PackedIntegerDescriptorRows) else rows,
        document_scale_counts,
        scale_count=scale_count,
        fractional_bits=fractional_bits,
        workspace=workspace,
    )


__all__ = ["sparse_scale_input_scales_from_metadata_rows"]
