"""Haar-owned evidence around the shared complete coefficient product."""

from __future__ import annotations

from typing import NamedTuple

import torch

class HaarTaskBasisSourceEvidence(NamedTuple):
    """Compact raster/source coordinates retained after Haar selection."""

    sample_ids: torch.Tensor
    heights: torch.Tensor
    widths: torch.Tensor
    channel_counts: torch.Tensor
    levels: torch.Tensor


__all__ = [
    "HaarTaskBasisSourceEvidence",
]
