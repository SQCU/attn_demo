"""Distributional and geometric metrics for terminal CPU exports.

This module accepts NumPy arrays only.  It sits after ``src.data.export`` and
cannot be imported as a tensor-valued codec featurizer.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
from PIL import Image

from codec.collapse_metrics import conditional_color_support_statistics
from codec.statistical_relation import mean_columns
from src.data.covariance_metrics import (
    reconstruction_covariance,
    spatial_covariance,
)
from src.data.sdf_svg_metrics import (
    evaluate_geometry_batch,
    mean_geometry_statistics,
)


HIGHER_IS_BETTER = {
    "centered_r2",
    "spatial_correlation",
    "gradient_cosine",
    "chroma_spatial_correlation",
    "chroma_covariance_cosine",
    "color_histogram_conditioning",
    "color_histogram_conditioning_cka",
    "color_histogram_recovery_fraction",
    "sdf_svg_recovery_fraction",
    "sdf_svg_contour_recovery_fraction",
    "sdf_svg_volume_recovery_fraction",
    "boundary_sdf_svg_recovery_fraction",
    "texture_sdf_svg_recovery_fraction",
    "texture_envelope_sdf_svg_recovery_fraction",
    "texture_region_sdf_svg_recovery_fraction",
    "texture_partition_sdf_svg_recovery_fraction",
    "texture_structure_sdf_svg_recovery_fraction",
    "reconstruction_covariance_distance_monochrome",
    "reconstruction_covariance_distance_unit_gaussian",
    "absolute_error_covariance_distance_unit_gaussian",
}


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


def _image_statistics(
    reconstruction: np.ndarray,
    target: np.ndarray,
    *,
    eps: float,
) -> dict[str, float]:
    """Compatibility mean view over document-preserving measurements."""

    return mean_columns(
        _image_measurements(reconstruction, target, eps=eps)
    )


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


def strict_export_statistics(
    targets: np.ndarray,
    reconstructions: np.ndarray,
    *,
    histogram_bins: int = 64,
    geometry_views: int = 64,
    geometry_side: int = 64,
    geometry_workers: int | None = None,
    geometry_directions: int = 16,
    geometry_texture_radii: tuple[int, ...] = (1, 2, 4, 8),
    eps: float = 1e-8,
    color_support_acceptance_margin: float = 0.01,
) -> dict:
    """Evaluate exported ``targets[B,3,H,W]`` and ``recon[R,B,3,H,W]``."""

    targets = np.asarray(targets, dtype=np.float32)
    reconstructions = np.asarray(reconstructions, dtype=np.float32)
    rates, views = reconstructions.shape[:2]

    target_histograms = _histograms(targets, histogram_bins)
    statistics = []
    conditioning_controls = []
    for rate in range(rates):
        row = _image_statistics(reconstructions[rate], targets, eps=eps)
        row.update(
            conditional_color_support_statistics(
                reconstructions[rate],
                targets,
                bins=histogram_bins,
                eps=eps,
                acceptance_margin=color_support_acceptance_margin,
            )
        )
        reconstruction_histograms = _histograms(
            reconstructions[rate],
            histogram_bins,
        )
        paired = float(
            histogram_w1(reconstruction_histograms, target_histograms).mean()
        )
        shift = max(1, views // 2)
        mismatched = float(
            histogram_w1(
                reconstruction_histograms,
                np.roll(target_histograms, shift=shift, axis=0),
            ).mean()
        )
        reconstruction_spread = reconstruction_histograms.reshape(views, -1).var(
            axis=0
        ).mean()
        target_spread = target_histograms.reshape(views, -1).var(axis=0).mean()
        row.update(
            {
                "color_histogram_conditioning": (
                    mismatched - paired
                ) / max(mismatched, eps),
                "color_histogram_conditioning_cka": linear_cka(
                    reconstruction_histograms.reshape(views, -1),
                    target_histograms.reshape(views, -1),
                    eps,
                ),
                "color_histogram_spread_log_error": float(
                    abs(
                        np.log(
                            max(reconstruction_spread, eps)
                            / max(target_spread, eps)
                        )
                    )
                ),
            }
        )
        statistics.append(row)
        conditioning_controls.append(
            {
                "color_histogram_binned_w1": paired,
                "color_histogram_mismatched_w1": mismatched,
            }
        )

    channel_mean = np.broadcast_to(
        targets.mean(axis=(-2, -1), keepdims=True),
        targets.shape,
    )
    thumbnail_values = thumbnail(targets)
    nulls = {
        "per_image_channel_mean": _image_statistics(
            channel_mean,
            targets,
            eps=eps,
        ),
        "oracle_8x8_thumbnail": _image_statistics(
            thumbnail_values,
            targets,
            eps=eps,
        ),
    }

    take = min(int(geometry_views), views)
    geometry_targets = targets[:take]
    geometry_reconstructions = reconstructions[:, :take]
    longest = max(targets.shape[-2:])
    if longest > geometry_side:
        scale = geometry_side / longest
        geometry_height = max(1, round(targets.shape[-2] * scale))
        geometry_width = max(1, round(targets.shape[-1] * scale))
        geometry_targets = _resize(
            geometry_targets,
            geometry_height,
            geometry_width,
        )
        geometry_reconstructions = np.stack(
            [
                _resize(values, geometry_height, geometry_width)
                for values in geometry_reconstructions
            ]
        )

    workers = (
        min(8, os.cpu_count() or 1)
        if geometry_workers is None
        else int(geometry_workers)
    )
    geometry_values = evaluate_geometry_batch(
        geometry_reconstructions,
        geometry_targets,
        texture_radii=geometry_texture_radii,
        directions=geometry_directions,
        workers=workers,
    )
    geometry_rows = mean_geometry_statistics(geometry_values)
    geometry_null_names = (
        "wrong_image",
        "per_image_channel_mean",
        "black",
        "oracle_8x8_thumbnail",
    )
    geometry_null_values = evaluate_geometry_batch(
        np.stack(
            (
                np.roll(
                    geometry_targets,
                    shift=max(1, take // 2),
                    axis=0,
                ),
                np.broadcast_to(
                    geometry_targets.mean(
                        axis=(-2, -1),
                        keepdims=True,
                    ),
                    geometry_targets.shape,
                ),
                np.zeros_like(geometry_targets),
                thumbnail(geometry_targets),
            )
        ),
        geometry_targets,
        texture_radii=geometry_texture_radii,
        directions=geometry_directions,
        workers=workers,
    )
    geometry_null_rows = {
        name: row
        for name, row in zip(
            geometry_null_names,
            mean_geometry_statistics(geometry_null_values),
        )
    }

    channel_mean_histogram = nulls["per_image_channel_mean"][
        "color_histogram_w1"
    ]
    wrong_geometry = geometry_null_rows["wrong_image"]
    for rate, row in enumerate(statistics):
        row.update(
            {
                name: value
                for name, value in geometry_rows[rate].items()
                if name != "sdf_svg_slice_count"
            }
        )
        row["color_histogram_recovery_fraction"] = (
            1.0 - row["color_histogram_w1"]
            / max(channel_mean_histogram, eps)
        )
        for metric, name in GEOMETRY_RECOVERY_NAMES.items():
            if metric in row and metric in wrong_geometry:
                row[name] = 1.0 - row[metric] / max(
                    wrong_geometry[metric],
                    eps,
                )

    def rounded(values: dict[str, float]) -> dict[str, float]:
        return {
            name: round(float(value), 6)
            for name, value in sorted(values.items())
            if name != "sdf_svg_slice_count"
        }

    return {
        "statistics_by_rate": [rounded(row) for row in statistics],
        "histogram_conditioning_controls_by_rate": [
            rounded(row) for row in conditioning_controls
        ],
        "image_statistic_nulls": {
            name: rounded(row)
            for name, row in nulls.items()
        },
        "geometry_nulls": {
            name: rounded(row)
            for name, row in geometry_null_rows.items()
        },
        "configuration": {
            "version": 9,
            "input_type": "terminal_cpu_numpy_export",
            "colour_views": views,
            "histogram_bins": histogram_bins,
            "geometry_texture_radii": list(geometry_texture_radii),
            "geometry_texture_partition_radii": (
                "configured plus dyadic through one quarter shorter side"
            ),
            "geometry_texture_structure": (
                "large-window RGB gradient covariance coordinates"
            ),
            "color_support_space": (
                "luminance plus joint red-minus-green/blue-minus-green"
            ),
            "color_support_divergence": (
                "target-to-reconstruction occupied-bin KL"
            ),
            "color_support_acceptance_margin": (
                color_support_acceptance_margin
            ),
            "geometry_views": take,
            "geometry_shape": list(geometry_targets.shape[-2:]),
            "geometry_transport_directions": geometry_directions,
        },
    }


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
