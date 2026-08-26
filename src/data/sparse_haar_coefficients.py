"""Haar coefficient and Parseval statistic algebra over caller-owned tensors."""

from __future__ import annotations

import torch

def haar_coefficients_from_child_moments(
    child_sums: torch.Tensor,
    normalization_spans: torch.Tensor,
    output_approximation: torch.Tensor,
    output_details: torch.Tensor,
) -> None:
    """Form approximation and three detail orientations from four moments."""

    inverse_span = torch.reciprocal(normalization_spans.to(child_sums.dtype))
    ul = child_sums[:, 0]
    ur = child_sums[:, 1]
    ll = child_sums[:, 2]
    lr = child_sums[:, 3]
    output_approximation.copy_((ul + ur + ll + lr) * inverse_span[:, None])
    output_details[:, 0].copy_((ul - ur + ll - lr) * inverse_span[:, None])
    output_details[:, 1].copy_((ul + ur - ll - lr) * inverse_span[:, None])
    output_details[:, 2].copy_((ul - ur - ll + lr) * inverse_span[:, None])


def sparse_parseval_rms(
    document_ids: torch.Tensor,
    values: torch.Tensor,
    logical_row_count: torch.Tensor,
    image_sizes: torch.Tensor,
    document_energy: torch.Tensor,
    document_rms: torch.Tensor,
    *,
    channels: int,
) -> None:
    """Compute image RMS from sparse orthonormal coefficients by Parseval."""

    row = torch.arange(document_ids.shape[0], device=document_ids.device)
    live = row < logical_row_count
    documents = torch.where(live, document_ids, 0)
    energy = torch.sum(values.to(torch.float32).square(), dim=1)
    document_energy.zero_()
    document_energy.index_add_(
        0, documents, energy * live.to(energy.dtype)
    )
    pixels = image_sizes[:, 0] * image_sizes[:, 1] * channels
    document_rms.copy_(
        torch.sqrt(document_energy / pixels.to(document_energy.dtype))
    )

__all__ = ["haar_coefficients_from_child_moments", "sparse_parseval_rms"]

