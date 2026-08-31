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
    """Exact rowwise columns of one bounded rate/distortion ladder.

    The first axis of every operating-point tensor is the rate axis and the
    second is the complete coefficient-row axis. ``row_distortion_envelope``
    includes the all-zero reconstruction at position zero.  Its adjacent
    differences therefore telescope to the best observed distortion reduction.
    The returned weights are raw; document normalization and the zero-gain
    uniform law remain outside this operation.
    """

    zero_reconstruction_row_distortion: torch.Tensor
    operating_point_row_distortion: torch.Tensor
    row_distortion_envelope: torch.Tensor
    positive_row_distortion_reduction: torch.Tensor
    row_rate_increments: torch.Tensor
    raw_complete_coefficient_row_weights: torch.Tensor


def complete_coefficient_rate_distortion_prior(
    target_values: torch.Tensor,
    target_valid_counts: torch.Tensor,
    reconstruction_values_by_rate: torch.Tensor,
    rate_coordinates_by_document: torch.Tensor,
    row_document_ids: torch.Tensor,
) -> RateDistortionPriorRows:
    """Lower one codec ladder to exogenous complete-row proposal weights.

    ``reconstruction_values_by_rate`` is ``K x N x H``, ``target_values`` is
    ``N x H``, rate coordinates are ``K x D``, and ``row_document_ids`` selects
    the rate-coordinate column for each of the ``N`` complete rows.  Rate may
    be expressed in bits, bytes, bits per second, or another positive scalar
    resource coordinate selected by the producer.

    This operation performs only masked quadratic distortion, a rowwise lower
    envelope, adjacent differences, and reduction over rate.  It performs no
    source read, codec invocation, sampling, graph closure, budget realization,
    document normalization, or zero-gain fallback.
    """

    live = live_scalar_mask(
        target_values,
        target_valid_counts,
    ).to(torch.float32)
    zero_reconstruction_row_distortion = (
        target_values.to(torch.float32).square() * live
    ).sum(1)
    operating_point_row_distortion = (
        (target_values[None] - reconstruction_values_by_rate)
        .to(torch.float32)
        .square()
        .mul(live[None])
        .sum(2)
    )
    row_distortion_envelope = torch.cummin(
        torch.cat(
            (
                zero_reconstruction_row_distortion[None],
                operating_point_row_distortion,
            ),
            dim=0,
        ),
        dim=0,
    ).values
    positive_row_distortion_reduction = (
        row_distortion_envelope[:-1] - row_distortion_envelope[1:]
    ).clamp_min(0.0)
    rate_coordinates = rate_coordinates_by_document.to(
        dtype=torch.float32,
        device=target_values.device,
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
    row_rate_increments = rate_increments.index_select(
        1,
        row_document_ids,
    )
    return RateDistortionPriorRows(
        zero_reconstruction_row_distortion=(
            zero_reconstruction_row_distortion
        ),
        operating_point_row_distortion=operating_point_row_distortion,
        row_distortion_envelope=row_distortion_envelope,
        positive_row_distortion_reduction=(
            positive_row_distortion_reduction
        ),
        row_rate_increments=row_rate_increments,
        raw_complete_coefficient_row_weights=(
            positive_row_distortion_reduction / row_rate_increments
        ).sum(0),
    )


__all__ = [
    "RateDistortionPriorRows",
    "complete_coefficient_rate_distortion_prior",
]
