"""Packed public token schedules for causal coefficient documents."""

from dataclasses import dataclass

import torch

from .coefficients import CoefficientGeometry


@dataclass(frozen=True)
class PackedTokenSchedule:
    """Token spans and their causally available coefficient-prefix states."""

    token_offsets: torch.Tensor
    coefficient_indices: torch.Tensor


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
