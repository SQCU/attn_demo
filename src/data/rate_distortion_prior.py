"""Source-neutral complete-row priors from codec rate/distortion ladders.

An external codec or learned compressor supplies ``K`` reconstructions of the
same ``D`` source documents at monotonically increasing scalar rate
coordinates.  This module compares those reconstructions in the already-
declared complete coefficient representation.  It knows nothing about the
codec, source kind, basis, transport, or the units chosen for rate.

The rowwise cumulative-minimum envelope deliberately permits an operating
point from any ladder member to win independently for each complete
coefficient row.  The result is a proposal prior, not a claim that the winning
rows comprise one realizable codec packet.  Graph closure and budget
realization remain the responsibility of the shared coefficient PDF selector.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_rows import live_scalar_mask


class RateDistortionPriorAccumulator(NamedTuple):
    """Bounded row-cover fold over one rate-ordered codec telescope."""

    row_distortion_envelope: torch.Tensor
    raw_complete_coefficient_row_weights: torch.Tensor
    rate_increments_by_document: torch.Tensor


def allocate_rate_distortion_prior_accumulator(
    complete_row_count: int,
    rate_coordinates_by_document: torch.Tensor,
) -> RateDistortionPriorAccumulator:
    """Allocate scalar state; no coefficient or codec payload is retained."""

    _, document_count = rate_coordinates_by_document.shape
    return RateDistortionPriorAccumulator(
        row_distortion_envelope=torch.empty(
            complete_row_count,
            dtype=torch.float32,
            device=rate_coordinates_by_document.device,
        ),
        raw_complete_coefficient_row_weights=torch.zeros(
            complete_row_count,
            dtype=torch.float32,
            device=rate_coordinates_by_document.device,
        ),
        rate_increments_by_document=torch.diff(
            torch.cat(
                (
                    rate_coordinates_by_document.new_zeros(
                        (1, document_count)
                    ),
                    rate_coordinates_by_document,
                ),
                dim=0,
            ).to(torch.float32),
            dim=0,
        ),
    )


def initialize_rate_distortion_prior_reference_cover_(
    accumulator: RateDistortionPriorAccumulator,
    complete_row_positions: torch.Tensor,
    reference_values: torch.Tensor,
    valid_counts: torch.Tensor,
) -> None:
    """Bind one terminal-reference cover as the zero-reconstruction floor."""

    live = live_scalar_mask(
        reference_values,
        valid_counts,
    ).to(torch.float32)
    row_distortion = (
        reference_values.to(torch.float32).square() * live
    ).sum(1)
    accumulator.row_distortion_envelope.index_copy_(
        0,
        complete_row_positions,
        row_distortion,
    )


def accumulate_rate_distortion_prior_cover_(
    accumulator: RateDistortionPriorAccumulator,
    rate_position: int,
    complete_row_positions: torch.Tensor,
    document_positions: torch.Tensor,
    reference_values: torch.Tensor,
    reconstruction_values: torch.Tensor,
    valid_counts: torch.Tensor,
) -> None:
    """Fold one rate/row cover through the cumulative-minimum telescope."""

    live = live_scalar_mask(reference_values, valid_counts).to(torch.float32)
    row_distortion = (
        (reference_values - reconstruction_values)
        .to(torch.float32)
        .square()
        .mul(live)
        .sum(1)
    )
    prior_envelope = accumulator.row_distortion_envelope.index_select(
        0,
        complete_row_positions,
    )
    next_envelope = torch.minimum(prior_envelope, row_distortion)
    positive_reduction = prior_envelope - next_envelope
    accumulator.row_distortion_envelope.index_copy_(
        0,
        complete_row_positions,
        next_envelope,
    )
    accumulator.raw_complete_coefficient_row_weights.index_add_(
        0,
        complete_row_positions,
        positive_reduction
        / accumulator.rate_increments_by_document[rate_position].index_select(
            0,
            document_positions,
        ),
    )


__all__ = [
    "RateDistortionPriorAccumulator",
    "accumulate_rate_distortion_prior_cover_",
    "allocate_rate_distortion_prior_accumulator",
    "initialize_rate_distortion_prior_reference_cover_",
]
