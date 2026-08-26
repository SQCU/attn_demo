"""Tensor products for the literal task-basis metadata prefix."""

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from src.data.basis_rows import PackedBasisLayout

from .task_basis_graph_field_rvq import GraphFieldRVQCode


class PackedTaskBasisMetadataTokens(NamedTuple):
    token_ids: torch.Tensor
    document_token_offsets: torch.Tensor
    geometry_rvq_fit_loss: torch.Tensor
    sparsity_rvq_fit_loss: torch.Tensor
    intrinsic_sparsity_field_loss: torch.Tensor
    realized_support_loss: torch.Tensor


class DecodedTaskBasisMetadata(NamedTuple):
    geometry: PackedIntegerDescriptorRows
    intrinsic_code: GraphFieldRVQCode
    realized_code: GraphFieldRVQCode
    layout: PackedBasisLayout


__all__ = [
    "DecodedTaskBasisMetadata",
    "PackedTaskBasisMetadataTokens",
]
