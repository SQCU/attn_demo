"""Per-image, per-band coefficient whitening for the reconstruction loss.

Orthonormal analysis leaves every band in its own natural units, and those
units fall by more than two orders of magnitude from the approximation band to
the finest detail band.  An objective applied directly to those units
attenuates detail in proportion to how fine it is — the familiar failure of
squared error over dense coefficient grids, where the finest bands carry so
little magnitude that they are effectively unsupervised.  The remedy is the
one diffusion preconditioning uses: divide out the conditioning variable's
scale so the loss always sees the same law, whatever band it is looking at.
Here the conditioning variable is the band index rather than a noise level.

The whitening statistic is measured per document, not per corpus.  Across
eight dragon views the correct normalizer varies by 1.5x to 1.9x from image to
image, so a single constant is wrong by most of a factor even after its ladder
is corrected — which is why the shipped ladder could not have been repaired by
choosing better constants.

The companding scale that consumes this whitening is likewise derived rather
than chosen.  The likelihood already declares its family: a discrete Laplace
over ``levels`` bins with scale ``temperature``.  Requiring the companded
coefficients to carry that family's mean absolute deviation fixes the scale,

    E|tanh(x / s)| = temperature / half_range,

which for a Laplace band of known root mean square leaves no free parameter.
The relation is applied in the small-argument regime where ``tanh`` is
approximately linear; the compressor's curvature makes the realized deviation
slightly smaller than requested, so the scale is a mild upper bound rather
than an exact solution.
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch

from .coefficients import CoefficientBatch


_LAPLACE_ABSOLUTE_DEVIATION_RATIO = 0.7071067811865476


class ScalePreconditioning(NamedTuple):
    """Per-document, per-band whitening and its derived companding scale.

    Both tensors are indexed ``(document, band)``.  ``input_scale`` maps a
    band to unit second moment.  ``companding_scale`` is what the finite
    scalar likelihood consumes, already expressed in the band's own units so
    the loss needs no ladder of its own.
    """

    input_scale: torch.Tensor
    companding_scale: torch.Tensor
    unconditional_rms: torch.Tensor


def scale_preconditioning(
    coefficients: CoefficientBatch,
    *,
    scale_values: Sequence[torch.Tensor],
    scale_validity: Sequence[torch.Tensor],
    scale_document_offsets: Sequence[torch.Tensor],
    levels: int,
    temperature: float,
) -> ScalePreconditioning:
    """Measure per-document band magnitude and derive its companding scale.

    Only valid coefficients contribute, so padded rows in a ragged batch
    neither dilute a band's magnitude nor inflate its count.
    """

    device = coefficients.bricks.device
    documents = int(scale_document_offsets[0].shape[0]) - 1
    band_root_means = []
    for values, valid, offsets in zip(
        scale_values,
        scale_validity,
        scale_document_offsets,
        strict=True,
    ):
        shaped = values.float()
        shaped_valid = valid.to(shaped.dtype)
        row_counts = offsets.diff().to(torch.int64)
        document_ids = torch.repeat_interleave(
            torch.arange(documents, dtype=torch.int64, device=device),
            row_counts,
            output_size=values.shape[0],
        )
        squares = (shaped.square() * shaped_valid).sum(dim=-1)
        counts = shaped_valid.sum(dim=-1)
        band_squares = squares.new_zeros(documents).index_add(
            0,
            document_ids,
            squares,
        )
        band_counts = counts.new_zeros(documents).index_add(
            0,
            document_ids,
            counts,
        )
        band_root_means.append(
            (band_squares / band_counts.clamp_min(1.0)).sqrt()
        )
    unconditional_rms = torch.stack(tuple(band_root_means), dim=1)
    guarded = unconditional_rms.clamp_min(
        torch.finfo(unconditional_rms.dtype).tiny
    )
    half_range = 0.5 * (levels - 1)
    return ScalePreconditioning(
        input_scale=guarded.reciprocal(),
        companding_scale=(
            guarded
            * _LAPLACE_ABSOLUTE_DEVIATION_RATIO
            * half_range
            / temperature
        ),
        unconditional_rms=unconditional_rms,
    )


def companding_scale_rows(
    preconditioning: ScalePreconditioning,
    scale_document_offsets: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    """Expand per-document band scales onto the packed rows of each band.

    Returned tensors carry a trailing singleton axis so they broadcast
    against the coefficient width without assuming a common band width.
    """

    return tuple(
        preconditioning.companding_scale[:, band]
        .repeat_interleave(
            offsets.diff().to(torch.int64),
            output_size=int(offsets[-1]),
        )[:, None]
        for band, offsets in enumerate(scale_document_offsets)
    )


__all__ = [
    "ScalePreconditioning",
    "companding_scale_rows",
    "scale_preconditioning",
]
