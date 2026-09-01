"""Source-neutral ragged sampled-field storage."""

from __future__ import annotations

from typing import NamedTuple

import torch


class PackedSampledFieldGeometry(NamedTuple):
    """Value-free ragged sampled-field domain and codomain declaration."""

    document_offsets: torch.Tensor
    domain_extents: torch.Tensor
    runtime_scalar_counts: torch.Tensor


class PackedSampledFields(NamedTuple):
    """Ragged sampled fields with runtime codomain width C."""

    values: torch.Tensor
    geometry: PackedSampledFieldGeometry


__all__ = ["PackedSampledFieldGeometry", "PackedSampledFields"]
