"""Per-image, per-scale preconditioning from the epsilon significance field.

Orthonormal analysis leaves every scale in its own natural units, and those
units fall by more than two orders of magnitude from the approximation band to
the finest detail band.  Any objective applied directly to those units
attenuates detail in proportion to how fine it is — the familiar failure of
squared error over dense coefficient grids, where the finest bands contribute
so little magnitude that they are effectively unsupervised.  The remedy is the
one diffusion preconditioning uses: divide out the conditioning variable's
scale so the network and the loss always see the same law, whatever band they
are looking at.

Here the conditioning variable is the scale index rather than a noise level,
and the variance pair is significance rather than corruption.  A band's second
moment splits exactly into the energy carried by successors the epsilon
threshold declares live and the energy left in the floor::

    sigma^2 = live_fraction * sigma_live^2 + (1 - live_fraction) * sigma_floor^2

Substituting that pair into the usual preconditioning algebra gives an input
scale that whitens each band, a significance weight stating how much of the
band is worth predicting, and a residual scale for the part that is not.

The algebra is total rather than conditional, so a band with no floor needs no
exception: an approximation band whose successors are all live reports a floor
energy of zero, and the same expressions return a plain reciprocal magnitude,
full significance, and no residual.  A band that later acquires sparsity — an
alpha-masked source, say — moves continuously away from that corner without
any change of formula.

Every statistic is accumulated per document, because the split between live
content and floor is a property of an individual image rather than of a
corpus.
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch

from .coefficients import CoefficientBatch
from .epsilon_successor import _document_rms


class ScalePreconditioning(NamedTuple):
    """Per-document, per-scale, per-threshold preconditioning terms.

    Every tensor is indexed ``(document, scale, epsilon)`` except
    ``relative_epsilons``.  ``input_scale`` whitens a band to unit second
    moment.  ``significance_weight`` is the share of band energy carried by
    live successors, reaching one exactly when the band has no floor.
    ``residual_scale`` is the geometric residual term, reaching zero in the
    same limit.
    """

    relative_epsilons: torch.Tensor
    input_scale: torch.Tensor
    significance_weight: torch.Tensor
    residual_scale: torch.Tensor
    live_fraction: torch.Tensor
    live_rms: torch.Tensor
    floor_rms: torch.Tensor
    unconditional_rms: torch.Tensor


def scale_preconditioning(
    coefficients: CoefficientBatch,
    *,
    scale_values: Sequence[torch.Tensor],
    scale_validity: Sequence[torch.Tensor],
    scale_document_offsets: Sequence[torch.Tensor],
    cells_per_patch: Sequence[int],
    relative_epsilons: tuple[float, ...],
    normalization_epsilon: float,
) -> ScalePreconditioning:
    """Derive preconditioning terms for every document, band, and threshold.

    Liveness follows ``prepare_epsilon_successor_targets`` exactly, so the
    split used here and the support the epsilon heads predict are the same
    partition rather than two similar ones.  Statistics are accumulated per
    Morton successor and contracted against the live mask, so widening the
    threshold sweep costs no additional passes over the coefficients.
    """

    device = coefficients.bricks.device
    relative = torch.tensor(
        relative_epsilons,
        dtype=torch.float32,
        device=device,
    )
    document_rms = _document_rms(coefficients, normalization_epsilon)
    documents = document_rms.shape[0]
    live_fractions = []
    live_root_means = []
    floor_root_means = []
    unconditional = []
    for values, valid, offsets, cells in zip(
        scale_values,
        scale_validity,
        scale_document_offsets,
        cells_per_patch,
        strict=True,
    ):
        groups = values.shape[-1] // cells
        shaped = values.float().reshape(
            values.shape[0],
            groups,
            4,
            cells // 4,
        )
        shaped_valid = valid.reshape(
            values.shape[0],
            groups,
            4,
            cells // 4,
        ).to(shaped.dtype)
        successor_squares = (
            shaped.square() * shaped_valid
        ).sum(dim=(1, 3))
        successor_counts = shaped_valid.sum(dim=(1, 3))
        successor_magnitude = (
            shaped.abs() * shaped_valid
        ).amax(dim=(1, 3))
        row_counts = offsets.diff().to(torch.int64)
        document_ids = torch.repeat_interleave(
            torch.arange(documents, dtype=torch.int64, device=device),
            row_counts,
            output_size=values.shape[0],
        )
        row_rms = document_rms.repeat_interleave(
            row_counts,
            output_size=values.shape[0],
        )
        live = successor_magnitude[:, None, :].gt(
            (row_rms[:, None] * relative[None, :])[:, :, None]
        ).to(shaped.dtype)
        band_squares = _accumulate(
            successor_squares.sum(dim=-1),
            document_ids,
            documents,
        )
        band_counts = _accumulate(
            successor_counts.sum(dim=-1),
            document_ids,
            documents,
        )
        live_squares = _accumulate(
            (successor_squares[:, None, :] * live).sum(dim=-1),
            document_ids,
            documents,
        )
        live_counts = _accumulate(
            (successor_counts[:, None, :] * live).sum(dim=-1),
            document_ids,
            documents,
        )
        floor_squares = (band_squares[:, None] - live_squares).clamp_min(0.0)
        floor_counts = (band_counts[:, None] - live_counts).clamp_min(0.0)
        live_fractions.append(
            live_counts / band_counts[:, None].clamp_min(1.0)
        )
        live_root_means.append(
            (live_squares / live_counts.clamp_min(1.0)).sqrt()
        )
        floor_root_means.append(
            (floor_squares / floor_counts.clamp_min(1.0)).sqrt()
        )
        unconditional.append(
            (band_squares / band_counts.clamp_min(1.0)).sqrt()
        )
    live_fraction = torch.stack(tuple(live_fractions), dim=1)
    live_rms = torch.stack(tuple(live_root_means), dim=1)
    floor_rms = torch.stack(tuple(floor_root_means), dim=1)
    unconditional_rms = torch.stack(tuple(unconditional), dim=1)
    live_energy = live_fraction * live_rms.square()
    floor_energy = (1.0 - live_fraction) * floor_rms.square()
    total_energy = live_energy + floor_energy
    guarded_total = total_energy.clamp_min(
        torch.finfo(total_energy.dtype).tiny
    )
    return ScalePreconditioning(
        relative_epsilons=relative,
        input_scale=guarded_total.rsqrt(),
        significance_weight=live_energy / guarded_total,
        residual_scale=(
            live_energy * floor_energy / guarded_total
        ).sqrt(),
        live_fraction=live_fraction,
        live_rms=live_rms,
        floor_rms=floor_rms,
        unconditional_rms=unconditional_rms[:, :, None].expand_as(
            live_fraction
        ),
    )


def _accumulate(
    values: torch.Tensor,
    document_ids: torch.Tensor,
    documents: int,
) -> torch.Tensor:
    """Sum packed rows into their owning documents along the leading axis."""

    shape = (documents,) + tuple(values.shape[1:])
    return values.new_zeros(shape).index_add(0, document_ids, values)


def whiten_scale_values(
    scale_values: Sequence[torch.Tensor],
    preconditioning: ScalePreconditioning,
    scale_document_offsets: Sequence[torch.Tensor],
    *,
    epsilon_index: int,
) -> tuple[torch.Tensor, ...]:
    """Apply the input scale so every band enters the loss in equal units.

    The threshold is selected by index rather than folded in, so a
    configuration records which significance level its normalization was read
    at instead of inheriting an unexplained magnitude ladder.
    """

    whitened = []
    for scale, (values, offsets) in enumerate(
        zip(scale_values, scale_document_offsets, strict=True)
    ):
        row_counts = offsets.diff().to(torch.int64)
        factors = preconditioning.input_scale[:, scale, epsilon_index]
        whitened.append(
            values
            * factors.repeat_interleave(
                row_counts,
                output_size=values.shape[0],
            ).to(values.dtype)[:, None]
        )
    return tuple(whitened)


__all__ = [
    "ScalePreconditioning",
    "scale_preconditioning",
    "whiten_scale_values",
]
