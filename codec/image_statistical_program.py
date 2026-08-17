"""Compose document-preserving image and covariance measurement columns."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from codec.collapse_metrics import (
    color_support_population_statistics,
    conditional_color_support_measurements,
)
from codec.export_metrics import (
    histogram_w1,
    linear_cka,
    ragged_covariance_measurements,
    ragged_histograms,
    ragged_image_measurements,
    ragged_target_covariance_measurements,
    thumbnail,
)
from codec.statistical_relation import stack_rate_columns


def measure_image_rates(
    target_images: Sequence[np.ndarray],
    reconstruction_rates: Sequence[Sequence[np.ndarray]],
    *,
    histogram_bins: int,
    covariance_views: int,
    covariance_lag_radius: int,
    eps: float,
    color_support_acceptance_margin: float,
) -> tuple[
    dict[str, np.ndarray],
    tuple[dict[str, float], ...],
    tuple[dict[str, float], ...],
]:
    """Measure every rate without reducing or discarding documents."""

    views = len(target_images)
    covariance_take = min(covariance_views, views)
    target_histograms = ragged_histograms(target_images, histogram_bins)
    measurement_rows = []
    population_rows = []
    conditioning_controls = []

    for reconstructions in reconstruction_rates:
        measurements = ragged_image_measurements(
            reconstructions,
            target_images,
            eps=eps,
        )
        support = conditional_color_support_measurements(
            reconstructions,
            target_images,
            bins=histogram_bins,
            eps=eps,
            acceptance_margin=color_support_acceptance_margin,
        )
        measurements.update(support)
        covariance = ragged_covariance_measurements(
            reconstructions[:covariance_take],
            target_images[:covariance_take],
            lag_radius=covariance_lag_radius,
            eps=eps,
        )
        measurements.update({
            name: np.pad(
                values,
                (0, views - covariance_take),
                constant_values=np.nan,
            )
            for name, values in covariance.items()
        })

        reconstruction_histograms = ragged_histograms(
            reconstructions,
            histogram_bins,
        )
        paired = histogram_w1(reconstruction_histograms, target_histograms)
        mismatched = histogram_w1(
            reconstruction_histograms,
            np.roll(target_histograms, shift=max(1, views // 2), axis=0),
        )
        measurements.update({
            "color_histogram_binned_w1": paired,
            "color_histogram_mismatched_w1": mismatched,
            "document_color_histogram_conditioning": (
                mismatched - paired
            ) / np.maximum(mismatched, eps),
        })

        reconstruction_spread = reconstruction_histograms.reshape(
            views,
            -1,
        ).var(axis=0).mean()
        target_spread = target_histograms.reshape(views, -1).var(axis=0).mean()
        population = color_support_population_statistics(
            support,
            eps=eps,
            acceptance_margin=color_support_acceptance_margin,
        )
        paired_mean = float(paired.mean())
        mismatched_mean = float(mismatched.mean())
        population.update({
            "color_histogram_conditioning": (
                mismatched_mean - paired_mean
            ) / max(mismatched_mean, eps),
            "color_histogram_conditioning_cka": linear_cka(
                reconstruction_histograms.reshape(views, -1),
                target_histograms.reshape(views, -1),
                eps,
            ),
            "color_histogram_spread_log_error": float(abs(np.log(
                max(reconstruction_spread, eps) / max(target_spread, eps)
            ))),
        })
        measurement_rows.append(measurements)
        population_rows.append(population)
        conditioning_controls.append({
            "color_histogram_binned_w1": paired_mean,
            "color_histogram_mismatched_w1": mismatched_mean,
        })

    return (
        stack_rate_columns(measurement_rows),
        tuple(population_rows),
        tuple(conditioning_controls),
    )


def measure_image_controls(
    target_images: Sequence[np.ndarray],
    *,
    covariance_views: int,
    covariance_lag_radius: int,
    eps: float,
) -> tuple[
    dict[str, dict[str, np.ndarray]],
    dict[str, np.ndarray],
]:
    """Measure image nulls and the target covariance reference by document."""

    views = len(target_images)
    channel_means = tuple(
        np.broadcast_to(
            target.mean(axis=(-2, -1), keepdims=True),
            target.shape,
        )
        for target in target_images
    )
    thumbnails = tuple(thumbnail(target[None])[0] for target in target_images)
    nulls = {
        "per_image_channel_mean": ragged_image_measurements(
            channel_means,
            target_images,
            eps=eps,
        ),
        "oracle_8x8_thumbnail": ragged_image_measurements(
            thumbnails,
            target_images,
            eps=eps,
        ),
    }

    covariance_take = min(covariance_views, views)
    covariance = ragged_target_covariance_measurements(
        target_images[:covariance_take],
        lag_radius=covariance_lag_radius,
        eps=eps,
    )
    return nulls, {
        name: np.pad(
            values,
            (0, views - covariance_take),
            constant_values=np.nan,
        )
        for name, values in covariance.items()
    }


__all__ = ["measure_image_controls", "measure_image_rates"]

