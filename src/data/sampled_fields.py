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


def sampled_field_document_ordinals(
    geometry: PackedSampledFieldGeometry,
) -> tuple[torch.Tensor, ...]:
    """Return each document's complete C-order domain ordinals."""

    return tuple(
        torch.arange(
            int(geometry.document_offsets[document + 1])
            - int(geometry.document_offsets[document]),
            dtype=torch.int64,
            device=geometry.domain_extents.device,
        )
        for document in range(geometry.domain_extents.shape[0])
    )


def pack_sampled_field_document_values(
    document_values: tuple[torch.Tensor, ...],
    geometry: PackedSampledFieldGeometry,
) -> PackedSampledFields:
    """Attach document-ordered values to their one shared field geometry."""

    return PackedSampledFields(torch.cat(document_values), geometry)


def packed_sampled_field_geometry(
    domain_extents: torch.Tensor,
    runtime_scalar_counts: torch.Tensor,
) -> PackedSampledFieldGeometry:
    """Compile one ragged field geometry from literal document operands."""

    return PackedSampledFieldGeometry(
        document_offsets=exclusive_prefix_offsets(
            torch.prod(domain_extents, dim=1)
        ),
        domain_extents=domain_extents,
        runtime_scalar_counts=runtime_scalar_counts,
    )


def sampled_field_domains_equal(
    left: PackedSampledFieldGeometry,
    right: PackedSampledFieldGeometry,
) -> bool:
    """Compare the one source-neutral sampled-field domain relation."""

    return (
        torch.equal(left.document_offsets, right.document_offsets)
        and torch.equal(left.domain_extents, right.domain_extents)
        and torch.equal(left.runtime_scalar_counts, right.runtime_scalar_counts)
    )


__all__ = [
    "PackedSampledFieldGeometry",
    "PackedSampledFields",
    "pack_sampled_field_document_values",
    "packed_sampled_field_geometry",
    "sampled_field_domains_equal",
    "sampled_field_document_ordinals",
]
