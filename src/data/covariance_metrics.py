"""Spatial covariance controls for terminal coefficient-field exports."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from src.terminal_host import terminal_host_array


class SpatialCovariance(NamedTuple):
    """One field's centered lag covariance and distances from two nulls."""

    covariance: np.ndarray
    normalized_covariance: np.ndarray
    distance_monochrome: float
    distance_unit_gaussian: float
    spatial_variance: float


class ReconstructionCovariance(NamedTuple):
    """Covariance analyses of a reconstruction and its absolute error."""

    reconstruction: SpatialCovariance
    absolute_error: SpatialCovariance

    def statistics(self) -> dict[str, float]:
        return {
            "reconstruction_covariance_distance_monochrome": (
                self.reconstruction.distance_monochrome
            ),
            "reconstruction_covariance_distance_unit_gaussian": (
                self.reconstruction.distance_unit_gaussian
            ),
            "reconstruction_spatial_variance": (
                self.reconstruction.spatial_variance
            ),
            "absolute_error_covariance_distance_monochrome": (
                self.absolute_error.distance_monochrome
            ),
            "absolute_error_covariance_distance_unit_gaussian": (
                self.absolute_error.distance_unit_gaussian
            ),
            "absolute_error_spatial_variance": (
                self.absolute_error.spatial_variance
            ),
        }


def spatial_covariance(
    field: np.ndarray,
    *,
    lag_radius: int,
    eps: float,
) -> SpatialCovariance:
    """Estimate unbiased per-channel spatial covariance over nearby lags.

    The zero-covariance matrix represents the complete family of spatially
    constant channel values. The unit-Gaussian reference is a unit impulse at
    zero lag after normalizing the observed covariance by its zero-lag
    variance. Consequently amplitude collapse and whitening are separate
    failure directions.
    """

    values = torch.as_tensor(np.asarray(field), dtype=torch.float32)
    height, width = values.shape[-2:]
    radius = min(int(lag_radius), height - 1, width - 1)
    centered = values - values.mean(dim=(-2, -1), keepdim=True)
    transform_shape = (
        1 << (2 * height - 2).bit_length(),
        1 << (2 * width - 2).bit_length(),
    )
    spectrum = torch.fft.rfft2(
        centered,
        s=transform_shape,
        dim=(-2, -1),
    )
    correlation = torch.fft.irfft2(
        spectrum * spectrum.conj(),
        s=transform_shape,
        dim=(-2, -1),
    )
    lags = torch.arange(-radius, radius + 1)
    row_indices = torch.where(lags >= 0, lags, transform_shape[0] + lags)
    column_indices = torch.where(
        lags >= 0,
        lags,
        transform_shape[1] + lags,
    )
    covariance = correlation[
        :,
        row_indices[:, None],
        column_indices[None, :],
    ]
    overlap = (
        (height - lags.abs())[:, None]
        * (width - lags.abs())[None, :]
    )
    covariance = (covariance / overlap[None]).mean(dim=0)
    center = radius
    variance = float(covariance[center, center].clamp_min(0.0))
    normalized = covariance / max(variance, eps)
    unit_gaussian = torch.zeros_like(normalized)
    unit_gaussian[center, center] = 1.0
    return SpatialCovariance(
        covariance=terminal_host_array(covariance).astype(
            np.float32,
            copy=False,
        ),
        normalized_covariance=terminal_host_array(normalized).astype(
            np.float32,
            copy=False,
        ),
        distance_monochrome=float(torch.square(covariance).mean().sqrt()),
        distance_unit_gaussian=float(
            torch.square(normalized - unit_gaussian).sum().sqrt()
        ),
        spatial_variance=variance,
    )


def reconstruction_covariance(
    reconstruction: np.ndarray,
    target: np.ndarray,
    *,
    lag_radius: int,
    eps: float,
) -> ReconstructionCovariance:
    """Analyze a reconstruction and ``abs(target - reconstruction)``."""

    reconstruction_values = np.asarray(reconstruction, dtype=np.float32)
    target_values = np.asarray(target, dtype=np.float32)
    return ReconstructionCovariance(
        reconstruction=spatial_covariance(
            reconstruction_values,
            lag_radius=lag_radius,
            eps=eps,
        ),
        absolute_error=spatial_covariance(
            np.abs(target_values - reconstruction_values),
            lag_radius=lag_radius,
            eps=eps,
        ),
    )


__all__ = [
    "ReconstructionCovariance",
    "SpatialCovariance",
    "reconstruction_covariance",
    "spatial_covariance",
]
