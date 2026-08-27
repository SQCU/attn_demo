"""Tensor relations for the literal task-basis metadata prefix."""

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from src.data.basis_rows import PackedBasisLayout

from .task_basis_graph_field_rvq import GraphFieldRVQCode


METADATA_SPARSITY_METRIC_NAMES = (
    "intrinsic_sparsity_field_mse_cover_contribution",
    "realized_rejection_edge_bce_cover_contribution",
    "owned_rejection_edge_accuracy",
    "owned_rejection_edge_recall",
    "owned_rejection_edge_precision",
    "owned_rejection_target_positive_fraction",
    "owned_rejection_decoded_positive_fraction",
)

METADATA_GEOMETRY_METRIC_NAMES = (
    "metadata_img_integer_mismatch_fraction",
    "metadata_img_integer_mse",
)


class PackedTaskBasisMetadataTokens(NamedTuple):
    token_ids: torch.Tensor
    document_token_offsets: torch.Tensor
    geometry_token_counts: torch.Tensor
    geometry_rvq_fit_contribution: torch.Tensor
    graph_field_rvq_owned_fit_contribution: torch.Tensor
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
    "METADATA_GEOMETRY_METRIC_NAMES",
    "METADATA_SPARSITY_METRIC_NAMES",
    "PackedTaskBasisMetadataTokens",
]
