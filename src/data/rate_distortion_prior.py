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


class RateDistortionFold(NamedTuple):
    """Bounded row-cover fold over one rate-ordered codec telescope."""

    envelope: torch.Tensor
    weights: torch.Tensor
    rate_steps: torch.Tensor


def open_rate_distortion_fold(
    row_count: int,
    rates: torch.Tensor,
) -> RateDistortionFold:
    """Allocate scalar state; no coefficient or codec payload is retained."""

    _, document_count = rates.shape
    return RateDistortionFold(
        envelope=torch.empty(
            row_count,
            dtype=torch.float32,
            device=rates.device,
        ),
        weights=torch.zeros(
            row_count,
            dtype=torch.float32,
            device=rates.device,
        ),
        rate_steps=torch.diff(
            torch.cat(
                (
                    rates.new_zeros(
                        (1, document_count)
                    ),
                    rates,
                ),
                dim=0,
            ).to(torch.float32),
            dim=0,
        ),
    )


def set_reference_(
    fold: RateDistortionFold,
    rows: torch.Tensor,
    reference: torch.Tensor,
    widths: torch.Tensor,
) -> None:
    """Bind one reference cover as the zero-reconstruction floor."""

    live = live_scalar_mask(
        reference,
        widths,
    ).to(torch.float32)
    row_distortion = (
        reference.to(torch.float32).square() * live
    ).sum(1)
    fold.envelope.index_copy_(
        0,
        rows,
        row_distortion,
    )


def accumulate_rate_(
    fold: RateDistortionFold,
    rate: int,
    rows: torch.Tensor,
    documents: torch.Tensor,
    reference: torch.Tensor,
    reconstruction: torch.Tensor,
    widths: torch.Tensor,
) -> None:
    """Fold one rate/row cover through the cumulative-minimum telescope."""

    live = live_scalar_mask(reference, widths).to(torch.float32)
    row_distortion = (
        (reference - reconstruction)
        .to(torch.float32)
        .square()
        .mul(live)
        .sum(1)
    )
    prior_envelope = fold.envelope.index_select(
        0,
        rows,
    )
    next_envelope = torch.minimum(prior_envelope, row_distortion)
    positive_reduction = prior_envelope - next_envelope
    fold.envelope.index_copy_(
        0,
        rows,
        next_envelope,
    )
    fold.weights.index_add_(
        0,
        rows,
        positive_reduction
        / fold.rate_steps[rate].index_select(
            0,
            documents,
        ),
    )


def rate_distortion_pdf(
    fold: RateDistortionFold,
    documents: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    """Return total nonnegative weights for the shared PDF selector.

    A codec ladder with no positive distortion reduction in one document has
    no preference among that document's rows. Raw unit weights express that
    uniform distribution; the shared selector remains the sole normalizer.
    """

    mass = fold.weights.new_zeros(document_count).index_add(
        0,
        documents,
        fold.weights,
    )
    return torch.where(
        mass.index_select(0, documents) > 0,
        fold.weights,
        torch.ones_like(fold.weights),
    )


__all__ = [
    "RateDistortionFold",
    "accumulate_rate_",
    "open_rate_distortion_fold",
    "rate_distortion_pdf",
    "set_reference_",
]
