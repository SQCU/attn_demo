"""Tensor-only public packets crossing the spectral codec boundary."""

from typing import NamedTuple

import torch

from .basis_rows import PackedBasisGraphField, PackedBasisLayout, PackedBasisRows


def explicit_basis_layout(
    rows: PackedBasisRows,
    normalization_scales: torch.Tensor,
) -> PackedBasisLayout:
    """Retain the source-authored coefficient coordinate relation verbatim."""

    return PackedBasisLayout(
        addresses=rows.addresses,
        root_span_positions=rows.root_span_positions,
        refinement_stages=rows.refinement_stages,
        refinement_node_positions=rows.refinement_node_positions,
        valid_counts=rows.valid_counts,
        document_ids=rows.document_ids,
        document_offsets=rows.document_offsets,
        normalization_scales=normalization_scales,
    )


class BasisEncoderTensorPacket(NamedTuple):
    """Literal metadata-img prefix followed by compact coefficient rows.

    The shared encoder zero-extends ``values`` to H immediately before its
    ordinary coefficient projection.  The packet therefore does not make
    source storage scale with model hidden rank. ``complete_layout`` is the
    source-owned coordinate relation used by synthesis; it is never tokenized
    and is not another header span.
    """

    rows: PackedBasisRows
    complete_layout: PackedBasisLayout
    metadata_img_values: torch.Tensor
    metadata_img_document_row_offsets: torch.Tensor
    intrinsic_sparsity: PackedBasisGraphField
    realized_sparsity: PackedBasisGraphField


__all__ = [
    "BasisEncoderTensorPacket",
    "explicit_basis_layout",
]
