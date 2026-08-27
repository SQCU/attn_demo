"""Tensor relations for the literal task-basis metadata prefix."""

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from src.data.basis_rows import PackedBasisLayout

from .task_basis_header_rvq import HeaderRVQCode


METADATA_SPARSITY_METRIC_NAMES = (
    "intrinsic_sparsity_field_mse",
    "realized_rejection_edge_bce",
    "realized_rejection_edge_accuracy",
    "realized_rejection_edge_recall",
    "realized_rejection_edge_precision",
    "realized_rejection_target_positive_fraction",
    "realized_rejection_decoded_positive_fraction",
)

METADATA_SPARSITY_RVQ_METRIC_NAMES = (
    "basis_coordinate_rvq_field_fit",
    "basis_coordinate_rvq_latent_fit",
    "basis_coordinate_rvq_entropy_bits_per_document",
    "intrinsic_sparsity_rvq_field_fit",
    "intrinsic_sparsity_rvq_latent_fit",
    "intrinsic_sparsity_rvq_entropy_bits_per_document",
    "realized_graph_rvq_field_fit",
    "realized_graph_rvq_latent_fit",
    "realized_graph_rvq_entropy_bits_per_document",
)


class PackedTaskBasisMetadataTokens(NamedTuple):
    token_ids: torch.Tensor
    document_token_offsets: torch.Tensor
    geometry_rvq_fit_loss: torch.Tensor
    basis_coordinate_rvq_fit_loss: torch.Tensor
    sparsity_rvq_fit_loss: torch.Tensor
    sparsity_metric_columns: torch.Tensor
    sparsity_rvq_metric_columns: torch.Tensor
    basis_coordinate_token_counts: torch.Tensor
    sparsity_token_counts: torch.Tensor


class DecodedTaskBasisMetadata(NamedTuple):
    geometry: PackedIntegerDescriptorRows
    basis_coordinate_code: HeaderRVQCode
    intrinsic_code: HeaderRVQCode
    realized_code: HeaderRVQCode
    complete_layout: PackedBasisLayout
    layout: PackedBasisLayout


__all__ = [
    "DecodedTaskBasisMetadata",
    "METADATA_SPARSITY_METRIC_NAMES",
    "METADATA_SPARSITY_RVQ_METRIC_NAMES",
    "PackedTaskBasisMetadataTokens",
]
