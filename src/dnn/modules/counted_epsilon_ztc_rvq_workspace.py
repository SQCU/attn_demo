"""Counted, stable-capacity reductions for epsilon-ZTC field RVQ."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl


_RVQ_MAX_PROGRAMS = 128
def _rvq_program_count(row_capacity: int, block_rows: int) -> int:
    return max(
        1,
        min(
            _RVQ_MAX_PROGRAMS,
            triton.cdiv(row_capacity, block_rows),
        ),
    )


class CountedEpsilonZTCFieldRVQWorkspace(NamedTuple):
    """Caller-owned arenas for one differentiable field-program encode.

    A and B must receive distinct workspaces until their shared backward has
    completed.  Physical capacity is storage only; ``logical_row_count`` is
    the sole row-presence authority used by every operation below.
    """

    row_capacity: int
    document_capacity: int
    latent_dim: int
    stage_count: int
    codebook_size: int
    document_offsets: torch.Tensor
    document_ids: torch.Tensor
    source_vectors: torch.Tensor
    source_projection_input: torch.Tensor
    position_indices: torch.Tensor
    position_offset2bag: torch.Tensor
    position_empty_bag_metadata: torch.Tensor
    position_features: torch.Tensor
    document_moment_sums: torch.Tensor
    program_contributions: torch.Tensor
    reconstructed_vectors: torch.Tensor
    public_vectors: torch.Tensor
    public_precision: torch.Tensor
    fit_statistics: torch.Tensor
    fit_loss: torch.Tensor
    token_ids: torch.Tensor
    token_document_offsets: torch.Tensor
    entropy_counts: torch.Tensor
    entropy_bits_per_document: torch.Tensor
    field_location_gradient: torch.Tensor
    field_precision_gradient: torch.Tensor
    position_feature_gradient: torch.Tensor
    source_projection_input_gradient: torch.Tensor
    document_source_gradient: torch.Tensor
    document_feature_gradient: torch.Tensor
    reconstruction_contribution_gradient: torch.Tensor
    reconstruction_source_gradient: torch.Tensor
    reconstruction_base_gradient: torch.Tensor
    public_vector_gradient: torch.Tensor
    fit_source_gradient: torch.Tensor
    fit_reconstructed_gradient: torch.Tensor


def allocate_counted_epsilon_ztc_field_rvq_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    document_capacity: int,
    latent_dim: int,
    stage_count: int,
    codebook_size: int,
    position_radix_count: int,
    feature_dtype: torch.dtype,
) -> CountedEpsilonZTCFieldRVQWorkspace:
    """Allocate one stable RVQ encode arena outside the model forward."""

    device = reference.device
    return CountedEpsilonZTCFieldRVQWorkspace(
        row_capacity=row_capacity,
        document_capacity=document_capacity,
        latent_dim=latent_dim,
        stage_count=stage_count,
        codebook_size=codebook_size,
        document_offsets=torch.empty(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        document_ids=torch.empty(
            row_capacity, dtype=torch.int64, device=device
        ),
        source_vectors=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        source_projection_input=torch.empty(
            row_capacity, 8, dtype=feature_dtype, device=device
        ),
        position_indices=torch.empty(
            row_capacity * 2 * position_radix_count,
            dtype=torch.int32,
            device=device,
        ),
        position_offset2bag=torch.empty(
            row_capacity * 2 * position_radix_count,
            dtype=torch.int32,
            device=device,
        ),
        position_empty_bag_metadata=torch.empty(
            0,
            dtype=torch.int32,
            device=device,
        ),
        position_features=torch.empty(
            row_capacity, latent_dim, dtype=feature_dtype, device=device
        ),
        document_moment_sums=torch.empty(
            document_capacity,
            latent_dim,
            dtype=torch.float32,
            device=device,
        ),
        program_contributions=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        reconstructed_vectors=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        public_vectors=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        public_precision=torch.empty(
            row_capacity, 4, dtype=torch.float32, device=device
        ),
        fit_statistics=torch.empty(
            _RVQ_MAX_PROGRAMS,
            2,
            dtype=torch.float32,
            device=device,
        ),
        fit_loss=torch.empty((), dtype=torch.float32, device=device),
        token_ids=torch.empty(
            document_capacity * stage_count, dtype=torch.int64, device=device
        ),
        token_document_offsets=torch.empty(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        entropy_counts=torch.empty(
            stage_count, codebook_size, dtype=torch.float32, device=device
        ),
        entropy_bits_per_document=torch.empty(
            (), dtype=torch.float32, device=device
        ),
        field_location_gradient=torch.empty(
            row_capacity, 4, dtype=torch.float32, device=device
        ),
        field_precision_gradient=torch.empty(
            row_capacity, 4, dtype=torch.float32, device=device
        ),
        position_feature_gradient=torch.empty(
            row_capacity, latent_dim, dtype=feature_dtype, device=device
        ),
        source_projection_input_gradient=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        document_source_gradient=torch.empty(
            row_capacity, latent_dim, dtype=feature_dtype, device=device
        ),
        document_feature_gradient=torch.empty(
            row_capacity, latent_dim, dtype=feature_dtype, device=device
        ),
        reconstruction_contribution_gradient=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        reconstruction_source_gradient=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        reconstruction_base_gradient=torch.empty(
            8, dtype=torch.float32, device=device
        ),
        public_vector_gradient=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        fit_source_gradient=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
        fit_reconstructed_gradient=torch.empty(
            row_capacity, 8, dtype=torch.float32, device=device
        ),
    )



__all__ = [
    "CountedEpsilonZTCFieldRVQWorkspace",
    "allocate_counted_epsilon_ztc_field_rvq_workspace",
]
