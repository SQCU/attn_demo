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
    """Retained rowwise reductions of one bounded rate/distortion ladder.

    The first axis of every operating-point tensor is the rate axis and the
    second is the complete coefficient-row axis. The returned weights are raw;
    document normalization and the zero-gain uniform law remain outside this
    operation. Intermediate envelope and rate-increment tensors do not cross
    this boundary.
    """

    operating_point_row_distortion: torch.Tensor
    positive_row_distortion_reduction: torch.Tensor
    raw_complete_coefficient_row_weights: torch.Tensor


def complete_coefficient_rate_distortion_prior(
    target_values: torch.Tensor,
    target_valid_counts: torch.Tensor,
    reconstruction_values: torch.Tensor,
    reconstruction_target_row_positions: torch.Tensor,
    reconstruction_rate_positions: torch.Tensor,
    rate_coordinates_by_document: torch.Tensor,
    row_document_ids: torch.Tensor,
) -> RateDistortionPriorRows:
    """Lower one codec ladder to exogenous complete-row proposal weights.

    ``reconstruction_values`` is one packed ``M x H`` relation.
    ``reconstruction_target_row_positions`` maps each reconstructed row to one
    of the ``N`` target rows, and ``reconstruction_rate_positions`` maps it to
    one of the ``K`` operating points. Rate coordinates are ``K x D`` and
    ``row_document_ids`` selects the document column for each target row. Rate
    may be expressed in bits, bytes, bits per second, or another positive
    scalar resource coordinate selected by the producer.

    Missing packed operating-point rows retain infinite distortion and cannot
    improve the envelope. Repeated operating-point/target pairs contribute
    their minimum distortion.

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
    reconstructed_live = live.index_select(
        0,
        reconstruction_target_row_positions,
    )
    packed_operating_point_row_distortion = (
        (
            target_values.index_select(
                0,
                reconstruction_target_row_positions,
            )
            - reconstruction_values
        )
        .to(torch.float32)
        .square()
        .mul(reconstructed_live)
        .sum(1)
    )
    target_row_count = target_values.shape[0]
    rate_count = rate_coordinates_by_document.shape[0]
    packed_operating_point_positions = (
        reconstruction_rate_positions * target_row_count
        + reconstruction_target_row_positions
    )
    operating_point_row_distortion = target_values.new_full(
        (rate_count * target_row_count,),
        float("inf"),
        dtype=torch.float32,
    ).scatter_reduce(
        0,
        packed_operating_point_positions,
        packed_operating_point_row_distortion,
        reduce="amin",
        include_self=True,
    ).view(
        rate_count,
        target_row_count,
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
        operating_point_row_distortion=operating_point_row_distortion,
        positive_row_distortion_reduction=(
            positive_row_distortion_reduction
        ),
        raw_complete_coefficient_row_weights=(
            positive_row_distortion_reduction / row_rate_increments
        ).sum(0),
    )


__all__ = [
    "RateDistortionPriorRows",
    "complete_coefficient_rate_distortion_prior",
]
