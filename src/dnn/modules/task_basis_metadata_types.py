"""Tensor relations for the literal task-basis metadata prefix."""

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from src.data.header import PackedBasisLayout

from .task_basis_graph_field_rvq import GraphFieldRVQCode


class PackedTaskBasisMetadataTokens(NamedTuple):
    token_ids: torch.Tensor
    document_token_offsets: torch.Tensor
    geometry_token_counts: torch.Tensor
    geometry_rvq_fit_contribution: torch.Tensor
    graph_field_rvq_fit_contribution: torch.Tensor
    sparsity_metric_columns: torch.Tensor
    sparsity_token_counts: torch.Tensor


class DecodedTaskBasisMetadata(NamedTuple):
    geometry: PackedIntegerDescriptorRows
    intrinsic_code: GraphFieldRVQCode
    realized_code: GraphFieldRVQCode
    complete_layout: PackedBasisLayout
    layout: PackedBasisLayout


__all__ = [
    "DecodedTaskBasisMetadata",
    "PackedTaskBasisMetadataTokens",
]
