"""Tensor relations for the literal task-basis metadata prefix."""

from typing import NamedTuple

import torch


class PackedTaskBasisMetadataTokens(NamedTuple):
    token_ids: torch.Tensor
    document_token_offsets: torch.Tensor
    geometry_token_counts: torch.Tensor
    geometry_rvq_fit_contribution: torch.Tensor
    graph_field_rvq_fit_contribution: torch.Tensor
    intrinsic_sparsity_fit_contribution: torch.Tensor
    realized_sparsity_fit_contribution: torch.Tensor


__all__ = [
    "PackedTaskBasisMetadataTokens",
]
