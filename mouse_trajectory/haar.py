"""Orthonormal Haar analysis used by the mouse trajectory codec."""

from __future__ import annotations

import math

import numpy as np


def haar_band_slices(length: int, levels: int) -> tuple[slice, ...]:
    low = length >> levels
    bands = [slice(0, low)]
    begin = low
    for _ in range(levels):
        end = begin * 2
        bands.append(slice(begin, end))
        begin = end
    return tuple(bands)


def orthonormal_haar(values: np.ndarray, levels: int) -> np.ndarray:
    coefficients = np.asarray(values, dtype=np.float32).copy()
    active = coefficients.shape[-1]
    scale = np.float32(1.0 / math.sqrt(2.0))
    for _ in range(levels):
        source = coefficients[..., :active].copy()
        half = active // 2
        coefficients[..., :half] = (source[..., 0::2] + source[..., 1::2]) * scale
        coefficients[..., half:active] = (source[..., 0::2] - source[..., 1::2]) * scale
        active = half
    return coefficients


def inverse_orthonormal_haar(coefficients: np.ndarray, levels: int) -> np.ndarray:
    values = np.asarray(coefficients, dtype=np.float32).copy()
    active = values.shape[-1] >> levels
    scale = np.float32(1.0 / math.sqrt(2.0))
    for _ in range(levels):
        low = values[..., :active].copy()
        high = values[..., active : active * 2].copy()
        values[..., : active * 2 : 2] = (low + high) * scale
        values[..., 1 : active * 2 : 2] = (low - high) * scale
        active *= 2
    return values


__all__ = ["haar_band_slices", "inverse_orthonormal_haar", "orthonormal_haar"]
