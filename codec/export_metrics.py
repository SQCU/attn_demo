"""Distributional and geometric metrics for terminal CPU exports.

This module accepts NumPy arrays only.  It sits after ``src.data.export`` and
cannot be imported as a tensor-valued codec featurizer.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
from PIL import Image

from codec.collapse_metrics import (
    color_support_population_statistics,
    conditional_color_support_measurements,
    conditional_color_support_statistics,
)
from codec.statistical_relation import (
    expand_document_subset,
    mean_columns,
    serializable_control_relation,
    serializable_relation,
    stack_rate_columns,
)
from src.data.covariance_metrics import (
    reconstruction_covariance,
    spatial_covariance,
)
from src.data.sdf_svg_metrics import (
    evaluate_geometry_batch,
    evaluate_geometry_ragged,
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


_GEOMETRY_RECOVERY_NAMES = {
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
    _GEOMETRY_RECOVERY_NAMES.update(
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


def _histogram_w1(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    bins = left.shape[-1]
    return np.abs(np.cumsum(left - right, axis=-1)).sum(axis=-1).mean(
        axis=-1
    ) / bins


def _linear_cka(left: np.ndarray, right: np.ndarray, eps: float) -> float:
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


def _thumbnail(values: np.ndarray) -> np.ndarray:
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
            _histogram_w1(reconstruction_histograms, target_histograms).mean()
        )
        shift = max(1, views // 2)
        mismatched = float(
            _histogram_w1(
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
                "color_histogram_conditioning_cka": _linear_cka(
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
    thumbnail = _thumbnail(targets)
    nulls = {
        "per_image_channel_mean": _image_statistics(
            channel_mean,
            targets,
            eps=eps,
        ),
        "oracle_8x8_thumbnail": _image_statistics(
            thumbnail,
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
                _thumbnail(geometry_targets),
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
        for metric, name in _GEOMETRY_RECOVERY_NAMES.items():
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


def _ragged_image_measurements(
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


def _ragged_covariance_measurements(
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


def _ragged_target_covariance_measurements(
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


def _ragged_histograms(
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


def strict_export_statistics_ragged(
    targets: Sequence[np.ndarray],
    reconstructions: Sequence[Sequence[np.ndarray]],
    *,
    sample_keys: Sequence[int],
    rate_values: Sequence[int],
    histogram_bins: int,
    geometry_views: int,
    geometry_side: int,
    geometry_workers: int,
    geometry_directions: int,
    geometry_level_fractions: tuple[float, ...],
    geometry_texture_radii: tuple[int, ...],
    geometry_field_names: tuple[str, ...] | None,
    geometry_null_names: tuple[str, ...] | None,
    geometry_eps: float,
    covariance_views: int,
    covariance_lag_radius: int,
    eps: float,
    rounding_digits: int,
    color_support_acceptance_margin: float = 0.01,
) -> dict:
    """Evaluate native-shape terminal CPU exports without stacking images."""

    target_images = tuple(
        np.asarray(target, dtype=np.float32) for target in targets
    )
    reconstruction_rates = tuple(
        tuple(
            np.asarray(reconstruction, dtype=np.float32)
            for reconstruction in rate
        )
        for rate in reconstructions
    )
    rates = len(reconstruction_rates)
    views = len(target_images)

    target_histograms = _ragged_histograms(
        target_images,
        histogram_bins,
    )
    measurement_rows = []
    statistics = []
    conditioning_controls = []
    for rate in range(rates):
        measurements = _ragged_image_measurements(
            reconstruction_rates[rate],
            target_images,
            eps=eps,
        )
        support_measurements = conditional_color_support_measurements(
            reconstruction_rates[rate],
            target_images,
            bins=histogram_bins,
            eps=eps,
            acceptance_margin=color_support_acceptance_margin,
        )
        measurements.update(support_measurements)
        support_population = color_support_population_statistics(
            support_measurements,
            eps=eps,
            acceptance_margin=color_support_acceptance_margin,
        )
        covariance_take = min(int(covariance_views), views)
        covariance_measurements = _ragged_covariance_measurements(
            reconstruction_rates[rate][:covariance_take],
            target_images[:covariance_take],
            lag_radius=covariance_lag_radius,
            eps=eps,
        )
        measurements.update(
            {
                name: np.pad(
                    values,
                    (0, views - covariance_take),
                    constant_values=np.nan,
                )
                for name, values in covariance_measurements.items()
            )
        }
        reconstruction_histograms = _ragged_histograms(
            reconstruction_rates[rate],
            histogram_bins,
        )
        paired_values = _histogram_w1(
            reconstruction_histograms,
            target_histograms,
        )
        paired = float(paired_values.mean())
        shift = max(1, views // 2)
        mismatched_values = _histogram_w1(
            reconstruction_histograms,
            np.roll(target_histograms, shift=shift, axis=0),
        )
        mismatched = float(mismatched_values.mean())
        measurements.update(
            {
                "color_histogram_binned_w1": paired_values,
                "color_histogram_mismatched_w1": mismatched_values,
                "document_color_histogram_conditioning": (
                    mismatched_values - paired_values
                ) / np.maximum(mismatched_values, eps),
            }
        )
        reconstruction_spread = reconstruction_histograms.reshape(
            views,
            -1,
        ).var(axis=0).mean()
        target_spread = target_histograms.reshape(views, -1).var(axis=0).mean()
        row = mean_columns(measurements)
        row.update(support_population)
        row.update({
            "color_histogram_conditioning": (
                mismatched - paired
            ) / max(mismatched, eps),
            "color_histogram_conditioning_cka": _linear_cka(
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
        })
        measurement_rows.append(measurements)
        statistics.append(row)
        conditioning_controls.append(
            {
                "color_histogram_binned_w1": paired,
                "color_histogram_mismatched_w1": mismatched,
            }
        )

    measurement_columns = stack_rate_columns(measurement_rows)

    channel_means = tuple(
        np.broadcast_to(
            target.mean(axis=(-2, -1), keepdims=True),
            target.shape,
        )
        for target in target_images
    )
    thumbnails = tuple(
        _thumbnail(target[None])[0] for target in target_images
    )
    null_measurements = {
        "per_image_channel_mean": _ragged_image_measurements(
            channel_means,
            target_images,
            eps=eps,
        ),
        "oracle_8x8_thumbnail": _ragged_image_measurements(
            thumbnails,
            target_images,
            eps=eps,
        ),
    }
    nulls = {
        name: mean_columns(columns)
        for name, columns in null_measurements.items()
    }
    covariance_reference_measurements = (
        _ragged_target_covariance_measurements(
        target_images[:covariance_take],
        lag_radius=covariance_lag_radius,
        eps=eps,
        )
    )
    covariance_reference_measurements = {
        name: np.pad(
            values,
            (0, views - covariance_take),
            constant_values=np.nan,
        )
        for name, values in covariance_reference_measurements.items()
    }
    covariance_reference = mean_columns(covariance_reference_measurements)

    take = min(int(geometry_views), views)
    geometry_targets = []
    geometry_reconstructions = [[] for _ in range(rates)]
    for view in range(take):
        target = target_images[view]
        height, width = target.shape[-2:]
        longest = max(height, width)
        if longest > geometry_side:
            scale = geometry_side / longest
            height = max(1, round(height * scale))
            width = max(1, round(width * scale))
            target = _resize_single(target, height, width)
        geometry_targets.append(target)
        for rate in range(rates):
            reconstruction = reconstruction_rates[rate][view]
            if reconstruction.shape[-2:] != (height, width):
                reconstruction = _resize_single(
                    reconstruction,
                    height,
                    width,
                )
            geometry_reconstructions[rate].append(reconstruction)

    geometry_targets = tuple(geometry_targets)
    geometry_reconstructions_tuple = tuple(
        tuple(rate) for rate in geometry_reconstructions
    )
    geometry_values = evaluate_geometry_ragged(
        geometry_reconstructions_tuple,
        geometry_targets,
        level_fractions=geometry_level_fractions,
        texture_radii=geometry_texture_radii,
        field_names=geometry_field_names,
        directions=geometry_directions,
        workers=geometry_workers,
        eps=geometry_eps,
    )
    geometry_columns = expand_document_subset(
        geometry_values,
        document_count=views,
    )
    measurement_columns.update(geometry_columns)

    shift = max(1, take // 2)
    wrong_images = []
    for view, target in enumerate(geometry_targets):
        wrong = geometry_targets[(view + shift) % take]
        if wrong.shape[-2:] != target.shape[-2:]:
            wrong = _resize_single(
                wrong,
                target.shape[-2],
                target.shape[-1],
            )
        wrong_images.append(wrong)
    geometry_channel_means = tuple(
        np.broadcast_to(
            target.mean(axis=(-2, -1), keepdims=True),
            target.shape,
        )
        for target in geometry_targets
    )
    geometry_thumbnails = tuple(
        _thumbnail(target[None])[0] for target in geometry_targets
    )
    geometry_null_candidates = {
        "wrong_image": tuple(wrong_images),
        "per_image_channel_mean": geometry_channel_means,
        "black": tuple(
            np.zeros_like(target) for target in geometry_targets
        ),
        "oracle_8x8_thumbnail": geometry_thumbnails,
    }
    selected_geometry_null_names = (
        tuple(geometry_null_candidates)
        if geometry_null_names is None
        else (
            "wrong_image",
            *tuple(
                name
                for name in geometry_null_names
                if name != "wrong_image"
            ),
        )
    )
    geometry_null_values = evaluate_geometry_ragged(
        tuple(
            geometry_null_candidates[name]
            for name in selected_geometry_null_names
        ),
        geometry_targets,
        level_fractions=geometry_level_fractions,
        texture_radii=geometry_texture_radii,
        field_names=geometry_field_names,
        directions=geometry_directions,
        workers=geometry_workers,
        eps=geometry_eps,
    )
    geometry_null_columns = expand_document_subset(
        geometry_null_values,
        document_count=views,
    )
    geometry_null_measurements = {
        control: {
            metric: values[index]
            for metric, values in geometry_null_columns.items()
        }
        for index, control in enumerate(selected_geometry_null_names)
    }
    geometry_null_rows = {
        name: mean_columns(columns)
        for name, columns in geometry_null_measurements.items()
    }

    channel_mean_histogram = null_measurements["per_image_channel_mean"][
        "color_histogram_w1"
    ]
    measurement_columns["color_histogram_recovery_fraction"] = (
        1.0
        - measurement_columns["color_histogram_w1"]
        / np.maximum(channel_mean_histogram[None], eps)
    )
    wrong_geometry = geometry_null_measurements["wrong_image"]
    for metric, name in _GEOMETRY_RECOVERY_NAMES.items():
        if metric in measurement_columns and metric in wrong_geometry:
            measurement_columns[name] = (
                1.0
                - measurement_columns[metric]
                / np.maximum(wrong_geometry[metric][None], eps)
            )

    for rate, row in enumerate(statistics):
        row.update(
            {
                name: value
                for name, value in mean_columns(
                    {
                        metric: values[rate]
                        for metric, values in measurement_columns.items()
                    }
                ).items()
                if name != "sdf_svg_slice_count"
            }
        )

    def rounded(values: dict[str, float]) -> dict[str, float]:
        return {
            name: round(float(value), rounding_digits)
            for name, value in sorted(values.items())
            if name != "sdf_svg_slice_count"
        }

    return {
        "measurement_relation": serializable_relation(
            sample_keys=sample_keys,
            rates=rate_values,
            columns=measurement_columns,
            rounding_digits=rounding_digits,
        ),
        "control_relations": serializable_control_relation(
            sample_keys=sample_keys,
            controls={
                **{
                    f"image/{name}": columns
                    for name, columns in null_measurements.items()
                },
                **{
                    f"geometry/{name}": columns
                    for name, columns in geometry_null_measurements.items()
                },
                "target/covariance": covariance_reference_measurements,
            },
            rounding_digits=rounding_digits,
        ),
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
        "covariance_reference": rounded(covariance_reference),
        "configuration": {
            "version": 9,
            "input_type": "terminal_cpu_numpy_export_ragged",
            "colour_views": views,
            "native_shapes": [
                list(target.shape[-2:]) for target in target_images
            ],
            "histogram_bins": histogram_bins,
            "color_support_space": (
                "luminance plus joint red-minus-green/blue-minus-green"
            ),
            "color_support_divergence": (
                "target-to-reconstruction occupied-bin KL"
            ),
            "color_support_acceptance_margin": (
                color_support_acceptance_margin
            ),
            "image_metric_epsilon": eps,
            "geometry_texture_radii": list(geometry_texture_radii),
            "geometry_texture_partition_radii": (
                "configured plus dyadic through one quarter shorter side"
            ),
            "geometry_texture_structure": (
                "large-window RGB gradient covariance coordinates"
            ),
            "geometry_field_names": (
                None
                if geometry_field_names is None
                else list(geometry_field_names)
            ),
            "geometry_null_names": list(selected_geometry_null_names),
            "geometry_views": take,
            "geometry_side": geometry_side,
            "geometry_shapes": [
                list(target.shape[-2:]) for target in geometry_targets
            ],
            "geometry_transport_directions": geometry_directions,
            "geometry_level_fractions": list(
                geometry_level_fractions
            ),
            "geometry_epsilon": geometry_eps,
            "covariance_views": covariance_take,
            "covariance_lag_radius": covariance_lag_radius,
            "covariance_nulls": {
                "monochrome": "zero centered spatial covariance",
                "unit_gaussian": (
                    "unit impulse variance-normalized lag covariance"
                ),
            },
            "rounding_digits": rounding_digits,
            "ragged_wrong_image_alignment": (
                "terminal_box_resize_to_paired_target_shape"
            ),
        },
    }
