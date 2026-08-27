"""Tensor relations at the image-source to Haar-policy boundary."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_rows import PackedBasisRefinementGraph, PackedBasisRows


class HaarCoefficientRelation(NamedTuple):
    """Complete explicit Haar coordinates before policy rejection."""

    rows: PackedBasisRows
    graph: PackedBasisRefinementGraph
    geometry: object
    address_column_counts: torch.Tensor
    heights: torch.Tensor
    widths: torch.Tensor
    channel_counts: torch.Tensor
    channel_capacity: int
    levels: torch.Tensor
    coefficient_energy: torch.Tensor
    coefficient_rms: torch.Tensor
    sample_ids: torch.Tensor


class PackedHaarDocuments(NamedTuple):
    """One selected Haar relation and its complete source authority."""

    rows: PackedBasisRows
    complete_rows: PackedBasisRows
    intrinsic_graph: PackedBasisRefinementGraph
    realized_graph: PackedBasisRefinementGraph
    geometry: object
    address_column_counts: torch.Tensor
    heights: torch.Tensor
    widths: torch.Tensor
    channel_counts: torch.Tensor
    channel_capacity: int
    levels: torch.Tensor
    complete_coefficient_counts: torch.Tensor
    complete_coefficient_energy: torch.Tensor
    retained_coefficient_energy: torch.Tensor
    coefficient_rms: torch.Tensor
    sample_ids: torch.Tensor


__all__ = ["HaarCoefficientRelation", "PackedHaarDocuments"]
