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


class RateDistortionPriorRows(NamedTuple):
    """Compact document reductions and complete-row proposal weights."""

    terminal_reference_zero_reconstruction_distortion: torch.Tensor
    operating_point_document_distortion: torch.Tensor
    positive_document_distortion_reduction: torch.Tensor
    raw_complete_coefficient_row_weights: torch.Tensor


class RateDistortionPriorAccumulator(NamedTuple):
    """Bounded row-cover fold over one rate-ordered codec telescope."""

    row_distortion_envelope: torch.Tensor
    raw_complete_coefficient_row_weights: torch.Tensor
    terminal_reference_zero_reconstruction_distortion: torch.Tensor
    operating_point_document_distortion: torch.Tensor
    positive_document_distortion_reduction: torch.Tensor
    rate_coordinates_by_document: torch.Tensor
    row_document_ids: torch.Tensor


def allocate_rate_distortion_prior_accumulator(
    complete_row_count: int,
    row_document_ids: torch.Tensor,
    rate_coordinates_by_document: torch.Tensor,
) -> RateDistortionPriorAccumulator:
    """Allocate scalar state; no coefficient or codec payload is retained."""

    rate_count, document_count = rate_coordinates_by_document.shape
    return RateDistortionPriorAccumulator(
        row_distortion_envelope=torch.empty(
            complete_row_count,
            dtype=torch.float32,
            device=row_document_ids.device,
        ),
        raw_complete_coefficient_row_weights=torch.zeros(
            complete_row_count,
            dtype=torch.float32,
            device=row_document_ids.device,
        ),
        terminal_reference_zero_reconstruction_distortion=torch.zeros(
            document_count,
            dtype=torch.float32,
            device=row_document_ids.device,
        ),
        operating_point_document_distortion=torch.zeros(
            rate_count,
            document_count,
            dtype=torch.float32,
            device=row_document_ids.device,
        ),
        positive_document_distortion_reduction=torch.zeros(
            rate_count,
            document_count,
            dtype=torch.float32,
            device=row_document_ids.device,
        ),
        rate_coordinates_by_document=rate_coordinates_by_document,
        row_document_ids=row_document_ids,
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
    accumulator.terminal_reference_zero_reconstruction_distortion.index_add_(
        0,
        accumulator.row_document_ids.index_select(0, complete_row_positions),
        row_distortion,
    )


def accumulate_rate_distortion_prior_cover_(
    accumulator: RateDistortionPriorAccumulator,
    rate_position: int,
    complete_row_positions: torch.Tensor,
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
    rate_coordinates = accumulator.rate_coordinates_by_document.to(
        dtype=torch.float32,
        device=row_distortion.device,
    )
    rate_increments = torch.diff(
        torch.cat(
            (
                rate_coordinates.new_zeros((1, rate_coordinates.shape[1])),
                rate_coordinates,
            ),
            dim=0,
        ),
        dim=0,
    )
    documents = accumulator.row_document_ids.index_select(
        0,
        complete_row_positions,
    )
    accumulator.raw_complete_coefficient_row_weights.index_add_(
        0,
        complete_row_positions,
        positive_reduction
        / rate_increments[rate_position].index_select(0, documents),
    )
    accumulator.operating_point_document_distortion[rate_position].index_add_(
        0,
        documents,
        row_distortion,
    )
    accumulator.positive_document_distortion_reduction[rate_position].index_add_(
        0,
        documents,
        positive_reduction,
    )


def finalize_rate_distortion_prior_accumulator(
    accumulator: RateDistortionPriorAccumulator,
) -> RateDistortionPriorRows:
    """Return the compact completed telescope without copying its products."""

    return RateDistortionPriorRows(
        accumulator.terminal_reference_zero_reconstruction_distortion,
        accumulator.operating_point_document_distortion,
        accumulator.positive_document_distortion_reduction,
        accumulator.raw_complete_coefficient_row_weights,
    )


__all__ = [
    "RateDistortionPriorRows",
    "RateDistortionPriorAccumulator",
    "accumulate_rate_distortion_prior_cover_",
    "allocate_rate_distortion_prior_accumulator",
    "finalize_rate_distortion_prior_accumulator",
    "initialize_rate_distortion_prior_reference_cover_",
]
