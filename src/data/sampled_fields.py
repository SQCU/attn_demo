"""Source-neutral ragged sampled-field storage."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .source_sampling import exclusive_prefix_offsets


class PackedSampledFieldGeometry(NamedTuple):
    """Value-free ragged sampled-field domain and codomain declaration."""

    document_offsets: torch.Tensor
    domain_extents: torch.Tensor
    runtime_scalar_counts: torch.Tensor


class PackedSampledFields(NamedTuple):
    """Ragged sampled fields with runtime codomain width C."""

    values: torch.Tensor
    geometry: PackedSampledFieldGeometry


class PackedSampledFieldSourceEvidence(NamedTuple):
    """One source-neutral sampled-field relation and its source identities."""

    samples: PackedSampledFields
    source_identities: torch.Tensor


def packed_sampled_field_geometry(
    domain_extents: torch.Tensor,
    runtime_scalar_count: int,
) -> PackedSampledFieldGeometry:
    """Compile one ragged sampled-field geometry from explicit extents."""

    document_count = domain_extents.shape[0]
    return PackedSampledFieldGeometry(
        document_offsets=exclusive_prefix_offsets(
            torch.prod(domain_extents, dim=1)
        ),
        domain_extents=domain_extents,
        runtime_scalar_counts=torch.full(
            (document_count,),
            runtime_scalar_count,
            dtype=torch.int64,
            device=domain_extents.device,
        ),
    )


__all__ = [
    "PackedSampledFieldGeometry",
    "PackedSampledFieldSourceEvidence",
    "PackedSampledFields",
    "packed_sampled_field_geometry",
]
