"""Live-conditional coefficient statistics across the epsilon sparsity sweep.

A single root-mean-square per scale answers two questions at once — what
fraction of the scale is unoccupied, and how large the occupied coefficients
are — and therefore answers neither.  Sparse subbands make the conflation
severe: a scale whose coefficients are mostly below threshold reports a root
mean square far under the magnitude of the coefficients that actually carry
its content.

The epsilon successor targets already resolve occupancy, at four
document-relative thresholds, through the same ordered quadtree successor law
the support heads predict.  This module reuses that law to measure the
statistics of the coefficients each threshold declares live, producing a FIELD
over (scale, epsilon) rather than a point.  Selecting a companding scale, a
loss partition, or a conditioning statistic is then a choice of where to read
the field, made by the caller and visible in the configuration, instead of a
constant standing in for a distribution.
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch

from .coefficients import CoefficientBatch
from .epsilon_successor import _document_rms


class EpsilonSignificanceField(NamedTuple):
    """Per-scale coefficient statistics resolved along the epsilon sweep.

    Every field indexed ``(scale, epsilon)`` describes only the coefficients
    belonging to successors the corresponding threshold declares live.
    ``unconditional_rms`` retains the undivided per-scale statistic so a
    caller can see exactly how much of it the zero mass was carrying.
    """

    relative_epsilons: torch.Tensor
    live_fraction: torch.Tensor
    live_rms: torch.Tensor
    live_maximum: torch.Tensor
    unconditional_rms: torch.Tensor
    threshold: torch.Tensor


def epsilon_significance_field(
    coefficients: CoefficientBatch,
    *,
    scale_values: Sequence[torch.Tensor],
    scale_validity: Sequence[torch.Tensor],
    scale_document_offsets: Sequence[torch.Tensor],
    cells_per_patch: Sequence[int],
    relative_epsilons: tuple[float, ...],
    normalization_epsilon: float,
) -> EpsilonSignificanceField:
    """Measure live-conditional magnitude for every scale and threshold.

    Liveness follows ``prepare_epsilon_successor_targets`` exactly: a Morton
    successor is live when its largest valid coefficient exceeds the
    document-relative threshold.  Statistics are accumulated per successor,
    so no dense support plane and no per-threshold copy of the coefficients
    is materialized.

    The scale-indexed arguments are the ones a training context already
    carries, so a loss can condition on this field without reopening data.
    """

    device = coefficients.bricks.device
    relative = torch.tensor(
        relative_epsilons,
        dtype=torch.float32,
        device=device,
    )
    document_rms = _document_rms(coefficients, normalization_epsilon)
    live_fractions = []
    live_root_means = []
    live_maxima = []
    unconditional = []
    thresholds = []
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
        row_rms = document_rms.repeat_interleave(
            offsets.diff().to(torch.int64),
            output_size=values.shape[0],
        )
        scale_threshold = (
            row_rms[:, None] * relative[None, :]
        )
        live = successor_magnitude[:, None, :].gt(
            scale_threshold[:, :, None]
        ).to(shaped.dtype)
        live_counts = (
            successor_counts[:, None, :] * live
        ).sum(dim=(0, 2))
        live_squares = (
            successor_squares[:, None, :] * live
        ).sum(dim=(0, 2))
        total_counts = successor_counts.sum().clamp_min(1.0)
        live_fractions.append(live_counts / total_counts)
        live_root_means.append(
            (live_squares / live_counts.clamp_min(1.0)).sqrt()
        )
        live_maxima.append(
            (successor_magnitude[:, None, :] * live).amax(dim=(0, 2))
        )
        unconditional.append(
            (successor_squares.sum() / total_counts).sqrt()
        )
        thresholds.append(scale_threshold.mean(dim=0))
    return EpsilonSignificanceField(
        relative_epsilons=relative,
        live_fraction=torch.stack(tuple(live_fractions)),
        live_rms=torch.stack(tuple(live_root_means)),
        live_maximum=torch.stack(tuple(live_maxima)),
        unconditional_rms=torch.stack(tuple(unconditional)),
        threshold=torch.stack(tuple(thresholds)),
    )


def rms_at_occupancy(
    field: EpsilonSignificanceField,
    occupancy: float,
) -> torch.Tensor:
    """Read live magnitude at a chosen sparsity rather than a chosen epsilon.

    Occupancy — the live fraction — is the quantity a caller actually has an
    opinion about; epsilon is the coordinate that happens to index it, and it
    means different things at different scales.  Live fraction falls
    monotonically with epsilon, so the requested occupancy is located by
    interpolating in log-epsilon and the corresponding live magnitude is
    returned for every scale.  Requests outside a scale's measured range
    saturate at its nearest endpoint.
    """

    log_epsilon = field.relative_epsilons.log()
    target = torch.as_tensor(
        occupancy,
        dtype=field.live_fraction.dtype,
        device=field.live_fraction.device,
    )
    selected = []
    for fractions, magnitudes in zip(
        field.live_fraction,
        field.live_rms,
        strict=True,
    ):
        descending = torch.flip(fractions, (0,))
        positions = torch.flip(log_epsilon, (0,))
        index = int(torch.searchsorted(descending, target).clamp(
            1,
            descending.shape[0] - 1,
        ))
        lower_fraction = descending[index - 1]
        upper_fraction = descending[index]
        span = (upper_fraction - lower_fraction)
        weight = torch.where(
            span.abs().gt(0.0),
            (target - lower_fraction) / span.clamp_min(torch.finfo(
                span.dtype
            ).tiny),
            torch.zeros_like(span),
        ).clamp(0.0, 1.0)
        located = positions[index - 1] + weight * (
            positions[index] - positions[index - 1]
        )
        selected.append(
            _interpolate_magnitude(log_epsilon, magnitudes, located)
        )
    return torch.stack(tuple(selected))


def _interpolate_magnitude(
    log_epsilon: torch.Tensor,
    magnitudes: torch.Tensor,
    located: torch.Tensor,
) -> torch.Tensor:
    """Read one scale's live magnitude at an interpolated log-epsilon."""

    index = int(torch.searchsorted(log_epsilon, located).clamp(
        1,
        log_epsilon.shape[0] - 1,
    ))
    lower = log_epsilon[index - 1]
    upper = log_epsilon[index]
    weight = ((located - lower) / (upper - lower)).clamp(0.0, 1.0)
    return magnitudes[index - 1] + weight * (
        magnitudes[index] - magnitudes[index - 1]
    )


def companding_scales_at_occupancy(
    field: EpsilonSignificanceField,
    *,
    occupancy: float,
    saturation: float,
) -> tuple[float, ...]:
    """Derive one companding scale per scale from the measured field.

    ``saturation`` states where a live coefficient of the measured magnitude
    should land inside the companding nonlinearity, in units of that
    magnitude.  The returned scales are what ``scale_fsq_likelihood_losses``
    consumes, so a configuration can record the occupancy it was read at
    instead of an unexplained ladder.
    """

    magnitudes = rms_at_occupancy(field, occupancy)
    return tuple(
        float(value) for value in (magnitudes / saturation).tolist()
    )


__all__ = [
    "EpsilonSignificanceField",
    "companding_scales_at_occupancy",
    "epsilon_significance_field",
    "rms_at_occupancy",
]
