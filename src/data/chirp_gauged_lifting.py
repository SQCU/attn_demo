"""Exact block-local chirp-gauged lifting on a binary time tree.

The transform is critically sampled: every root span produces exactly one
coefficient per input sample.  A finite family of angular-step gauges is
selected independently at each lifting cell by residual energy, with the
identity Haar predictor retained as ordinal zero.  Gauge ordinals are basis
coordinates, never coefficient payload or model-side dispatch.
"""

import math
from typing import NamedTuple

import torch


_ORTHONORMAL_SCALE = 1.0 / math.sqrt(2.0)


class ChirpGaugedPyramid(NamedTuple):
    approximation: torch.Tensor
    details: tuple[torch.Tensor, ...]
    gauge_ordinals: tuple[torch.Tensor, ...]


def gauge_angular_steps(
    gauge_bin_count: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return the declared half-circle angular-step grid."""

    return torch.linspace(
        0.0,
        math.pi,
        gauge_bin_count,
        dtype=dtype,
        device=device,
    )


def analyze_chirp_gauged(
    samples: torch.Tensor,
    refinement_depth: int,
    gauge_bin_count: int,
) -> ChirpGaugedPyramid:
    """Analyze one ``[samples, channels]`` root span fine-to-coarse."""

    angular_steps = gauge_angular_steps(
        gauge_bin_count,
        device=samples.device,
        dtype=samples.dtype,
    )
    gains = 2.0 * torch.cos(angular_steps)
    current = samples
    details = []
    gauge_ordinals = []
    for _ in range(refinement_depth):
        even = current[0::2]
        odd = current[1::2]
        prior_odd = torch.zeros_like(odd)
        prior_odd[1:] = odd[:-1]
        tone_predictions = (
            even[:, None, :] * gains[None, :, None]
            - prior_odd[:, None, :]
        )
        predictions = torch.cat((even[:, None, :], tone_predictions), dim=1)
        residuals = odd[:, None, :] - predictions
        selected = residuals.square().sum(2).argmin(1)
        selected_residual = residuals.gather(
            1,
            selected[:, None, None].expand(-1, 1, samples.shape[1]),
        )[:, 0]
        approximation = even + 0.5 * selected_residual
        details.append(-selected_residual * _ORTHONORMAL_SCALE)
        gauge_ordinals.append(selected)
        current = approximation / _ORTHONORMAL_SCALE
    return ChirpGaugedPyramid(
        approximation=current,
        details=tuple(details),
        gauge_ordinals=tuple(gauge_ordinals),
    )


def synthesize_chirp_gauged(
    pyramid: ChirpGaugedPyramid,
    gauge_bin_count: int,
) -> torch.Tensor:
    """Invert one gauged pyramid exactly under its recovered coordinates."""

    angular_steps = gauge_angular_steps(
        gauge_bin_count,
        device=pyramid.approximation.device,
        dtype=pyramid.approximation.dtype,
    )
    gains = 2.0 * torch.cos(angular_steps)
    current = pyramid.approximation
    for detail, ordinals in reversed(
        tuple(zip(pyramid.details, pyramid.gauge_ordinals, strict=True))
    ):
        residual = -detail / _ORTHONORMAL_SCALE
        approximation = current * _ORTHONORMAL_SCALE
        even = approximation - 0.5 * residual
        odd_rows = []
        prior_odd = torch.zeros_like(even[0])
        for index in range(even.shape[0]):
            ordinal = ordinals[index]
            tone_ordinal = (ordinal - 1).clamp_min(0)
            tone_prediction = (
                gains.index_select(0, tone_ordinal.reshape(1))[0] * even[index]
                - prior_odd
            )
            prediction = torch.where(
                ordinal.eq(0),
                even[index],
                tone_prediction,
            )
            value = residual[index] + prediction
            odd_rows.append(value)
            prior_odd = value
        odd = torch.stack(odd_rows)
        merged = torch.empty(
            even.shape[0] * 2,
            even.shape[1],
            dtype=even.dtype,
            device=even.device,
        )
        merged[0::2] = even
        merged[1::2] = odd
        current = merged
    return current


__all__ = [
    "ChirpGaugedPyramid",
    "analyze_chirp_gauged",
    "gauge_angular_steps",
    "synthesize_chirp_gauged",
]
