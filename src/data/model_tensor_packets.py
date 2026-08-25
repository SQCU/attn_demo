"""Tensor-only public packets crossing the spectral codec boundary."""

from typing import NamedTuple

import torch


class BasisEncoderTensorPacket(NamedTuple):
    """Literal metadata-img prefix followed by compact coefficient rows.

    The shared encoder zero-extends ``values`` to H immediately before its
    ordinary coefficient projection.  The packet therefore does not make
    source storage scale with model hidden rank.
    """

    values: torch.Tensor
    addresses: torch.Tensor
    valid_counts: torch.Tensor
    content_document_offsets: torch.Tensor
    metadata_img_values: torch.Tensor
    metadata_img_document_row_offsets: torch.Tensor


class BasisDecoderTensorPacket(NamedTuple):
    """Ordered coefficient coordinates recovered before H-rank output."""

    addresses: torch.Tensor
    valid_counts: torch.Tensor
    content_document_offsets: torch.Tensor


__all__ = [
    "BasisDecoderTensorPacket",
    "BasisEncoderTensorPacket",
]
