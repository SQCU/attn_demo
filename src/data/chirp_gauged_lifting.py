"""Chirp-gauged lifting analysis for one-dimensional coefficient trees.

This is the audio instance of `docs/refinement-poset-codec-schema.md`: a
binary time tree whose lifting predict step is twisted by a transmitted
per-cell angular-step gauge.  The identity gauge reproduces the orthonormal
Haar convention of `src.data.haar` exactly.  Lifting guarantees exact
invertibility for every gauge, including mis-estimated ones: prediction
error lands in detail coefficients, never in reconstruction failure.

The tone/chirp predictor uses the two-tap sinusoid recurrence

    x[n + 1] = 2 cos(omega) x[n] - x[n - 1]

which annihilates any pure tone of the gauged frequency at arbitrary phase
and amplitude.  Gauge transport along the refinement poset doubles the
angular step per coarsening (the parent cell observes the decimated
signal), which is the parent-to-child transition-map law of the schema.
"""

import math
from typing import NamedTuple

import torch

# FORCED: orthonormal Haar normalization, matching src.data.haar.
_ORTHONORMAL_SCALE = 1.0 / math.sqrt(2.0)


class ChirpGaugedPyramid(NamedTuple):
    """Analysis result: coarse approximation plus per-scale gauged details.

    ``details[s]`` holds the detail row for scale ``s`` with scale 0 the
    finest.  ``gauge_omegas[s]`` holds the per-even-cell angular steps used
    by the predict step at that scale; an entry of ``None`` denotes the
    identity gauge (plain Haar predict).
    """

    approximation: torch.Tensor
    details: tuple[torch.Tensor, ...]
    gauge_omegas: tuple[torch.Tensor | None, ...]


def _predict(
    even: torch.Tensor,
    odd: torch.Tensor,
    omega: torch.Tensor | None,
) -> torch.Tensor:
    """Evaluate the gauged predictor for every odd sample.

    The identity gauge predicts each odd sample by its even neighbour.  The
    tone gauge predicts through the sinusoid recurrence using the previous
    original odd sample; the leading cell uses a zero prior (FORCED
    boundary convention: the first detail carries the phase information).
    """

    if omega is None:
        return even
    prior_odd = torch.zeros_like(odd)
    prior_odd[1:] = odd[:-1]
    return 2.0 * torch.cos(omega) * even - prior_odd


def analyze_chirp_gauged(
    samples: torch.Tensor,
    scale_count: int,
    gauge_omegas: tuple[torch.Tensor | None, ...] | None = None,
) -> ChirpGaugedPyramid:
    """Analyze a one-dimensional signal through the gauged lifting tree.

    ``samples`` has even length divisible by ``2 ** scale_count``.  With
    every gauge entry ``None`` the output equals the orthonormal Haar
    analysis: approximation ``(e + o) / sqrt(2)``, detail
    ``(e - o) / sqrt(2)`` per split, matching ``src.data.haar`` signs.
    """

    if gauge_omegas is None:
        gauge_omegas = (None,) * scale_count
    current = samples
    details: list[torch.Tensor] = []
    used: list[torch.Tensor | None] = []
    for scale in range(scale_count):
        even = current[0::2]
        odd = current[1::2]
        omega = gauge_omegas[scale]
        predicted = _predict(even, odd, omega)
        raw_detail = odd - predicted
        # Update keeps the identity-gauge approximation equal to Haar's.
        approximation = even + 0.5 * raw_detail
        details.append(-raw_detail * _ORTHONORMAL_SCALE)
        used.append(omega)
        current = approximation / _ORTHONORMAL_SCALE
    return ChirpGaugedPyramid(
        approximation=current,
        details=tuple(details),
        gauge_omegas=tuple(used),
    )


def synthesize_chirp_gauged(pyramid: ChirpGaugedPyramid) -> torch.Tensor:
    """Invert the gauged lifting analysis exactly.

    Identity-gauge scales invert in closed form.  Tone-gauge scales invert
    by the sequential odd-sample recurrence, whose homogeneous part has
    unit-magnitude root and therefore does not amplify rounding error.
    """

    current = pyramid.approximation
    for scale in reversed(range(len(pyramid.details))):
        detail = pyramid.details[scale]
        omega = pyramid.gauge_omegas[scale]
        raw_detail = -detail / _ORTHONORMAL_SCALE
        approximation = current * _ORTHONORMAL_SCALE
        even = approximation - 0.5 * raw_detail
        if omega is None:
            odd = raw_detail + even
        else:
            gain = 2.0 * torch.cos(omega)
            odd = torch.empty_like(even)
            prior = torch.zeros((), dtype=even.dtype, device=even.device)
            for index in range(even.shape[0]):
                value = (
                    raw_detail[index]
                    + gain[index] * even[index]
                    - prior
                )
                odd[index] = value
                prior = value
        merged = torch.empty(
            even.shape[0] * 2,
            dtype=even.dtype,
            device=even.device,
        )
        merged[0::2] = even
        merged[1::2] = odd
        current = merged
    return current


def transport_gauge_track(
    finest_omega: torch.Tensor,
    scale_count: int,
) -> tuple[torch.Tensor, ...]:
    """Derive per-scale gauge operands from a finest-scale frequency track.

    The angular step at scale ``s`` doubles per coarsening and is sampled
    at the even cells of that scale, which is the transition-map transport
    law of the refinement poset.  Angles are reduced modulo ``2 * pi``.
    """

    two_pi = 2.0 * math.pi
    tracks: list[torch.Tensor] = []
    current = finest_omega
    for _ in range(scale_count):
        odd_positions = current[1::2] if current.shape[0] > 1 else current
        tracks.append(torch.remainder(odd_positions, two_pi))
        decimated = current[0::2] * 2.0
        current = decimated
    return tuple(tracks)


def critical_field(
    pyramid: ChirpGaugedPyramid,
    document_rms: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Publish the exact critical log-epsilon field over the binary tree.

    ``tau[s][k]`` is the log ratio of the maximum detail magnitude over the
    descendant-closed subtree rooted at cell ``k`` of scale ``s`` to the
    document RMS.  The field is monotone along refinement by construction,
    so every epsilon superlevel support is ancestor-closed.
    """

    taus: list[torch.Tensor] = []
    running: torch.Tensor | None = None
    for detail in pyramid.details:
        magnitude = detail.abs()
        if running is not None:
            paired = torch.maximum(running[0::2], running[1::2])
            magnitude = torch.maximum(magnitude, paired)
        running = magnitude
        taus.append(torch.log(magnitude / document_rms))
    return tuple(taus)


def truncate_by_epsilon(
    pyramid: ChirpGaugedPyramid,
    taus: tuple[torch.Tensor, ...],
    log_epsilon: float,
) -> tuple[ChirpGaugedPyramid, int]:
    """Zero every detail below the epsilon superlevel support.

    Returns the truncated pyramid and the retained detail count.  Because
    the field is monotone, the retained support is ancestor-closed without
    any explicit closure pass.
    """

    retained = 0
    truncated: list[torch.Tensor] = []
    for detail, tau in zip(pyramid.details, taus):
        keep = tau > log_epsilon
        retained += int(keep.sum().item())
        truncated.append(torch.where(keep, detail, torch.zeros_like(detail)))
    return (
        ChirpGaugedPyramid(
            approximation=pyramid.approximation,
            details=tuple(truncated),
            gauge_omegas=pyramid.gauge_omegas,
        ),
        retained,
    )
