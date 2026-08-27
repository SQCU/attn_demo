"""Tensor-only public packets crossing the spectral codec boundary."""

from typing import NamedTuple

import torch

from .basis_rows import PackedBasisGraphField, PackedBasisRows


class BasisEncoderTensorPacket(NamedTuple):
    """Literal metadata-img prefix followed by compact coefficient rows.

    The shared encoder zero-extends ``values`` to H immediately before its
    ordinary coefficient projection.  The packet therefore does not make
    source storage scale with model hidden rank.
    """

    rows: PackedBasisRows
    metadata_img_values: torch.Tensor
    metadata_img_document_row_offsets: torch.Tensor
    basis_coordinates: PackedBasisGraphField
    intrinsic_sparsity: PackedBasisGraphField
    realized_sparsity: PackedBasisGraphField


__all__ = [
    "BasisEncoderTensorPacket",
]
