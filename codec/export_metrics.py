"""Distributional and geometric metrics for terminal CPU exports.

This module accepts NumPy arrays only.  It sits after ``src.data.export`` and
cannot be imported as a tensor-valued codec featurizer.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

from src.data.covariance_metrics import (
    reconstruction_covariance,
    spatial_covariance,
)


GEOMETRY_RECOVERY_NAMES = {
    "sdf_svg_transport_distance": "sdf_svg_recovery_fraction",
    "sdf_svg_contour_transport": "sdf_svg_contour_recovery_fraction",
    "sdf_svg_volume_transport": "sdf_svg_volume_recovery_fraction",
}
for _geometry_family in (
    "boundary",
    "texture",
    "texture_envelope",
    "texture_region",
    "texture_partition",
    "texture_structure",
):
    GEOMETRY_RECOVERY_NAMES.update(
        {
            f"{_geometry_family}_sdf_svg_transport_distance": (
                f"{_geometry_family}_sdf_svg_recovery_fraction"
            ),
            f"{_geometry_family}_sdf_svg_contour_transport": (
                f"{_geometry_family}_sdf_svg_contour_recovery_fraction"
            ),
            f"{_geometry_family}_sdf_svg_volume_transport": (
                f"{_geometry_family}_sdf_svg_volume_recovery_fraction"
            ),
        }
    )


def _histograms(values: np.ndarray, bins: int) -> np.ndarray:
    clipped = np.clip(values, 0.0, 1.0)
    indices = np.minimum((clipped * bins).astype(np.int64), bins - 1)
    batch, channels = indices.shape[:2]
    output = np.zeros((batch, channels, bins), dtype=np.float64)
    for document in range(batch):
        for channel in range(channels):
            output[document, channel] = np.bincount(
                indices[document, channel].reshape(-1),
                minlength=bins,
            )
    return output / np.maximum(1.0, output.sum(axis=-1, keepdims=True))


def histogram_w1(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    bins = left.shape[-1]
    return np.abs(np.cumsum(left - right, axis=-1)).sum(axis=-1).mean(
        axis=-1
    ) / bins


def linear_cka(left: np.ndarray, right: np.ndarray, eps: float) -> float:
    left = left - left.mean(axis=0, keepdims=True)
    right = right - right.mean(axis=0, keepdims=True)
    cross = left.T @ right
    left_gram = left.T @ left
    right_gram = right.T @ right
    denominator = np.sqrt(
        np.square(left_gram).sum() * np.square(right_gram).sum()
    )
    return float(np.square(cross).sum() / max(denominator, eps))


def _correlation(
    left: np.ndarray,
    right: np.ndarray,
    eps: float,
) -> np.ndarray:
    left = left.reshape(*left.shape[:2], -1)
    right = right.reshape(*right.shape[:2], -1)
    left = left - left.mean(axis=-1, keepdims=True)
    right = right - right.mean(axis=-1, keepdims=True)
    numerator = (left * right).sum(axis=-1)
    denominator = np.sqrt(
        np.square(left).sum(axis=-1) * np.square(right).sum(axis=-1)
    )
    return (numerator / np.maximum(denominator, eps)).mean(axis=-1)


def _opponent(values: np.ndarray) -> np.ndarray:
    red, green, blue = values[:, 0], values[:, 1], values[:, 2]
    return np.stack(
        (
            0.25 * red + 0.5 * green + 0.25 * blue,
            red - green,
            blue - green,
        ),
        axis=1,
    )


def _covariance(values: np.ndarray) -> np.ndarray:
    flattened = values.reshape(*values.shape[:2], -1)
    centered = flattened - flattened.mean(axis=-1, keepdims=True)
    count = max(1, flattened.shape[-1] - 1)
    return centered @ np.swapaxes(centered, -1, -2) / count


def _image_measurements(
    reconstruction: np.ndarray,
    target: np.ndarray,
    *,
    eps: float,
) -> dict[str, np.ndarray]:
    difference = reconstruction - target
    target_center = target.mean(axis=(-2, -1), keepdims=True)
    centered_denominator = np.square(target - target_center).mean(
        axis=(1, 2, 3)
    )
    centered_r2 = 1.0 - np.square(difference).mean(
        axis=(1, 2, 3)
    ) / np.maximum(centered_denominator, eps)

    marginal_r = np.sort(reconstruction.reshape(*reconstruction.shape[:2], -1))
    marginal_t = np.sort(target.reshape(*target.shape[:2], -1))
    histogram_w1 = np.abs(marginal_r - marginal_t).mean(axis=(1, 2))

    gradient_r = np.concatenate(
        (
            np.diff(reconstruction, axis=-2).reshape(reconstruction.shape[0], -1),
            np.diff(reconstruction, axis=-1).reshape(reconstruction.shape[0], -1),
        ),
        axis=1,
    )
    gradient_t = np.concatenate(
        (
            np.diff(target, axis=-2).reshape(target.shape[0], -1),
            np.diff(target, axis=-1).reshape(target.shape[0], -1),
        ),
        axis=1,
    )
    gradient_dot = (gradient_r * gradient_t).sum(axis=1)
    gradient_energy_r = np.square(gradient_r).sum(axis=1)
    gradient_energy_t = np.square(gradient_t).sum(axis=1)
    gradient_cosine = gradient_dot / np.maximum(
        np.sqrt(gradient_energy_r * gradient_energy_t),
        eps,
    )
    gradient_energy_error = 0.5 * np.abs(
        np.log(np.maximum(gradient_energy_r, eps))
        - np.log(np.maximum(gradient_energy_t, eps))
    )

    chroma_r = _opponent(reconstruction)[:, 1:]
    chroma_t = _opponent(target)[:, 1:]
    covariance_r = _covariance(chroma_r)
    covariance_t = _covariance(chroma_t)
    covariance_dot = (covariance_r * covariance_t).sum(axis=(1, 2))
    covariance_norm = np.sqrt(
        np.square(covariance_r).sum(axis=(1, 2))
        * np.square(covariance_t).sum(axis=(1, 2))
    )
    covariance_error = np.sqrt(
        np.square(covariance_r - covariance_t).sum(axis=(1, 2))
    ) / np.maximum(
        np.sqrt(np.square(covariance_t).sum(axis=(1, 2))),
        eps,
    )

    return {
        "mse": np.square(difference).mean(axis=(1, 2, 3)),
        "centered_r2": centered_r2,
        "spatial_correlation": _correlation(reconstruction, target, eps),
        "color_histogram_w1": histogram_w1,
        "gradient_cosine": gradient_cosine,
        "gradient_energy_log_error": gradient_energy_error,
        "chroma_spatial_correlation": _correlation(chroma_r, chroma_t, eps),
        "chroma_covariance_cosine": (
            covariance_dot / np.maximum(covariance_norm, eps)
        ),
        "chroma_covariance_relative_error": covariance_error,
    }


def _resize(values: np.ndarray, height: int, width: int) -> np.ndarray:
    output = np.empty(
        (values.shape[0], values.shape[1], height, width),
        dtype=np.float32,
    )
    for document in range(values.shape[0]):
        for channel in range(values.shape[1]):
            output[document, channel] = np.asarray(
                Image.fromarray(
                    values[document, channel].astype(np.float32),
                    mode="F",
                ).resize((width, height), Image.Resampling.BOX),
                dtype=np.float32,
            )
    return output


def thumbnail(values: np.ndarray) -> np.ndarray:
    coarse = _resize(
        values,
        min(8, values.shape[-2]),
        min(8, values.shape[-1]),
    )
    output = np.empty_like(values, dtype=np.float32)
    for document in range(values.shape[0]):
        for channel in range(values.shape[1]):
            output[document, channel] = np.asarray(
                Image.fromarray(
                    coarse[document, channel],
                    mode="F",
                ).resize(
                    (values.shape[-1], values.shape[-2]),
                    Image.Resampling.BILINEAR,
                ),
                dtype=np.float32,
            )
    return output


def ragged_image_measurements(
    reconstructions: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    *,
    eps: float,
) -> dict[str, np.ndarray]:
    rows = [
        _image_measurements(
            np.asarray(reconstruction, dtype=np.float32)[None],
            np.asarray(target, dtype=np.float32)[None],
            eps=eps,
        )
        for reconstruction, target in zip(reconstructions, targets)
    ]
    return {
        name: np.concatenate(
            tuple(np.asarray(row[name], dtype=np.float64) for row in rows)
        )
        for name in rows[0]
    }


def ragged_covariance_measurements(
    reconstructions: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    *,
    lag_radius: int,
    eps: float,
) -> dict[str, np.ndarray]:
    rows = [
        reconstruction_covariance(
            reconstruction,
            target,
            lag_radius=lag_radius,
            eps=eps,
        ).statistics()
        for reconstruction, target in zip(reconstructions, targets)
    ]
    return {
        name: np.asarray([row[name] for row in rows], dtype=np.float64)
        for name in rows[0]
    }


def ragged_target_covariance_measurements(
    targets: Sequence[np.ndarray],
    *,
    lag_radius: int,
    eps: float,
) -> dict[str, np.ndarray]:
    rows = [
        spatial_covariance(
            target,
            lag_radius=lag_radius,
            eps=eps,
        )
        for target in targets
    ]
    return {
        "target_covariance_distance_monochrome": np.asarray(
            [row.distance_monochrome for row in rows], dtype=np.float64
        ),
        "target_covariance_distance_unit_gaussian": np.asarray(
            [row.distance_unit_gaussian for row in rows], dtype=np.float64
        ),
        "target_spatial_variance": np.asarray(
            [row.spatial_variance for row in rows], dtype=np.float64
        ),
    }


def ragged_histograms(
    values: Sequence[np.ndarray],
    bins: int,
) -> np.ndarray:
    return np.concatenate(
        tuple(
            _histograms(np.asarray(value, dtype=np.float32)[None], bins)
            for value in values
        ),
        axis=0,
    )


def _resize_single(
    values: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    return _resize(
        np.asarray(values, dtype=np.float32)[None],
        height,
        width,
    )[0]


def resize_terminal_image(
    values: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """Box-filter one terminal CPU image to configured metric geometry."""

    return _resize_single(values, height, width)


__all__ = [
    "GEOMETRY_RECOVERY_NAMES",
    "histogram_w1",
    "linear_cka",
    "ragged_covariance_measurements",
    "ragged_histograms",
    "ragged_image_measurements",
    "ragged_target_covariance_measurements",
    "resize_terminal_image",
    "thumbnail",
]
