"""Packed public token schedules for causal coefficient documents."""

from dataclasses import dataclass

import torch

from .coefficients import (
    CoefficientBatch,
    CoefficientGeometry,
)


@dataclass(frozen=True)
class PackedTokenSchedule:
    """Token spans and their causally available coefficient-prefix states."""

    token_offsets: torch.Tensor
    coefficient_indices: torch.Tensor


@dataclass(frozen=True)
class PackedTokenPrefixes:
    """Selected token prefixes paired with complete packed reconstruction targets."""

    values: torch.Tensor
    token_offsets: torch.Tensor
    geometry: CoefficientGeometry
    targets: CoefficientBatch


def prefix_token_schedule(
    geometry: CoefficientGeometry,
    token_counts: torch.Tensor,
) -> PackedTokenSchedule:
    """Place a caller-selected number of opportunities across every prefix.

    The caller owns rate selection.  This function owns only the value-blind
    monotone map from each document's token ordinal to a coefficient-prefix
    ordinal.  Documents remain concatenated and unrelated lengths never create
    a padded axis.
    """

    counts = token_counts.to(
        device=geometry.document_offsets.device,
        dtype=torch.int64,
    )
    token_offsets = torch.cat(
        (
            counts.new_zeros(1),
            counts.cumsum(dim=0),
        )
    )
    document_ids = torch.repeat_interleave(
        torch.arange(
            geometry.document_count,
            dtype=torch.int64,
            device=counts.device,
        ),
        counts,
    )
    local_tokens = (
        torch.arange(
            document_ids.shape[0],
            dtype=torch.int64,
            device=counts.device,
        )
        - token_offsets[:-1][document_ids]
    )
    coefficient_counts = (
        geometry.document_offsets[1:]
        - geometry.document_offsets[:-1]
    )
    local_coefficients = (
        (local_tokens + 1) * coefficient_counts[document_ids] - 1
    ) // counts[document_ids]
    coefficient_indices = (
        geometry.document_offsets[:-1][document_ids]
        + local_coefficients
    )
    return PackedTokenSchedule(
        token_offsets=token_offsets,
        coefficient_indices=coefficient_indices,
    )


def pack_token_prefixes(
    values: torch.Tensor,
    token_offsets: torch.Tensor,
    coefficients: CoefficientBatch,
    source_documents: tuple[int, ...],
    prefix_counts: torch.Tensor,
) -> PackedTokenPrefixes:
    """Pack arbitrary per-document token prefixes for one decoder invocation."""

    device = token_offsets.device
    source_ids = torch.tensor(
        source_documents,
        dtype=torch.int64,
        device=device,
    )
    counts = prefix_counts.to(device=device, dtype=torch.int64)
    packed_token_offsets = torch.cat(
        (
            counts.new_zeros(1),
            counts.cumsum(dim=0),
        )
    )
    reconstruction_ids = torch.repeat_interleave(
        torch.arange(
            len(source_documents),
            dtype=torch.int64,
            device=device,
        ),
        counts,
    )
    local_token_indices = (
        torch.arange(
            reconstruction_ids.shape[0],
            dtype=torch.int64,
            device=device,
        )
        - packed_token_offsets[:-1][reconstruction_ids]
    )
    token_indices = (
        token_offsets[:-1][source_ids[reconstruction_ids]]
        + local_token_indices
    )

    coefficient_counts = (
        coefficients.document_offsets[1:]
        - coefficients.document_offsets[:-1]
    )[source_ids]
    packed_coefficient_offsets = torch.cat(
        (
            coefficient_counts.new_zeros(1),
            coefficient_counts.cumsum(dim=0),
        )
    )
    target_document_ids = torch.repeat_interleave(
        torch.arange(
            len(source_documents),
            dtype=torch.int64,
            device=device,
        ),
        coefficient_counts,
    )
    local_coefficient_indices = (
        torch.arange(
            target_document_ids.shape[0],
            dtype=torch.int64,
            device=device,
        )
        - packed_coefficient_offsets[:-1][target_document_ids]
    )
    coefficient_indices = (
        coefficients.document_offsets[:-1][
            source_ids[target_document_ids]
        ]
        + local_coefficient_indices
    )
    layouts = tuple(
        coefficients.layouts[index]
        for index in source_documents
    )
    geometry = CoefficientGeometry(
        document_offsets=packed_coefficient_offsets,
        layouts=layouts,
        layout_coordinates=coefficients.layout_coordinates[source_ids],
    )
    targets = CoefficientBatch(
        bricks=coefficients.bricks[coefficient_indices],
        geometry=geometry,
        source_parameters=tuple(
            coefficients.source_parameters[index]
            for index in source_documents
        ),
    )
    return PackedTokenPrefixes(
        values=values[token_indices],
        token_offsets=packed_token_offsets,
        geometry=geometry,
        targets=targets,
    )
