"""Tensor relations for the literal task-basis metadata prefix."""

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from src.data.basis_rows import PackedBasisLayout

from .task_basis_graph_field_rvq import GraphFieldRVQCode


METADATA_SPARSITY_METRIC_NAMES = (
    "intrinsic_sparsity_field_mse",
    "realized_rejection_edge_bce",
    "realized_rejection_edge_accuracy",
    "realized_rejection_edge_recall",
    "realized_rejection_edge_precision",
    "realized_rejection_target_positive_fraction",
    "realized_rejection_decoded_positive_fraction",
)

class PackedTaskBasisMetadataTokens(NamedTuple):
    token_ids: torch.Tensor
    document_token_offsets: torch.Tensor
    geometry_rvq_fit_loss: torch.Tensor
    sparsity_rvq_fit_loss: torch.Tensor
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
    "METADATA_SPARSITY_METRIC_NAMES",
    "PackedTaskBasisMetadataTokens",
]
