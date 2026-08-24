"""Tensor-only public packets crossing the spectral codec boundary."""

from typing import NamedTuple

import torch


class BasisEncoderTensorPacket(NamedTuple):
    """Literal H-rank rows plus one preceding opaque program prefix."""

    values: torch.Tensor
    addresses: torch.Tensor
    valid_counts: torch.Tensor
    content_document_offsets: torch.Tensor
    metadata_rvq_values: torch.Tensor
    metadata_rvq_document_row_offsets: torch.Tensor


class BasisDecoderTensorPacket(NamedTuple):
    """Recovered ordered coefficient addresses for ordinary H-rank output."""

    addresses: torch.Tensor
    valid_counts: torch.Tensor
    content_document_offsets: torch.Tensor


__all__ = [
    "BasisDecoderTensorPacket",
    "BasisEncoderTensorPacket",
]
