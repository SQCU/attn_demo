"""Source-neutral ragged sampled-field storage."""

from __future__ import annotations

from typing import NamedTuple

import torch


class PackedSampledFields(NamedTuple):
    """Ragged sampled fields with runtime codomain width C."""

    values: torch.Tensor
    document_offsets: torch.Tensor
    domain_extents: torch.Tensor
    runtime_scalar_counts: torch.Tensor


__all__ = ["PackedSampledFields"]
