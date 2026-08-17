"""Compose terminal codec measurements into one retained relation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

from codec.export_metrics import GEOMETRY_RECOVERY_NAMES
from codec.geometry_statistical_program import (
    GeometryStatisticalResult,
    measure_geometry_relation,
)
from codec.image_statistical_program import (
    measure_image_controls,
    measure_image_rates,
)
from codec.statistical_relation import (
    mean_columns,
    serializable_control_relation,
    serializable_geometry_relation,
    serializable_relation,
)


class TerminalStatisticalEvaluation(NamedTuple):
    """Serializable views plus the retained geometry payload relation."""

    report: dict[str, object]
    geometry: GeometryStatisticalResult


def _rounded(
    values: Mapping[str, float],
    digits: int,
) -> dict[str, float]:
    return {
        name: round(float(value), digits)
        for name, value in sorted(values.items())
        if name != "sdf_svg_slice_count"
    }


def evaluate_statistical_relation(
    targets: Sequence[np.ndarray],
    reconstructions: Sequence[Sequence[np.ndarray]],
    *,
    sample_keys: Sequence[int],
    rate_values: Sequence[int],
    configuration: Mapping[str, object],
) -> TerminalStatisticalEvaluation:
    """Measure and retain one evaluation relation before terminal folds."""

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
    views = len(target_images)
    rounding_digits = int(configuration["rounding_digits"])
    eps = float(configuration["image_metric_epsilon"])
    covariance_views = int(configuration["covariance_views"])
    covariance_lag_radius = int(configuration["covariance_lag_radius"])

    columns, population_rows, conditioning_controls = measure_image_rates(
        target_images,
        reconstruction_rates,
        histogram_bins=int(configuration["histogram_bins"]),
        covariance_views=covariance_views,
        covariance_lag_radius=covariance_lag_radius,
        eps=eps,
        color_support_acceptance_margin=float(
            configuration["color_support_acceptance_margin"]
        ),
    )
    image_controls, covariance_reference = measure_image_controls(
        target_images,
        covariance_views=covariance_views,
        covariance_lag_radius=covariance_lag_radius,
        eps=eps,
    )
    geometry = measure_geometry_relation(
        target_images,
        reconstruction_rates,
        sample_keys=sample_keys,
        configuration=configuration,
    )

    channel_mean_histogram = image_controls["per_image_channel_mean"][
        "color_histogram_w1"
    ]
    columns["color_histogram_recovery_fraction"] = (
        1.0
        - columns["color_histogram_w1"]
        / np.maximum(channel_mean_histogram[None], eps)
    )
    geometry_columns = dict(geometry.document_columns)
    wrong_geometry = geometry.control_columns["wrong_image"]
    for metric, name in GEOMETRY_RECOVERY_NAMES.items():
        if metric in geometry_columns and metric in wrong_geometry:
            geometry_columns[name] = (
                1.0
                - geometry_columns[metric]
                / np.maximum(wrong_geometry[metric][None], eps)
            )

    statistics = []
    for rate, population in enumerate(population_rows):
        row = mean_columns({
            metric: values[rate]
            for metric, values in columns.items()
        })
        row.update(mean_columns({
            metric: values[rate]
            for metric, values in geometry_columns.items()
            if metric != "sdf_svg_slice_count"
        }))
        row.update(population)
        statistics.append(row)

    image_relation = serializable_relation(
        sample_keys=sample_keys,
        rates=rate_values,
        columns=columns,
        rounding_digits=rounding_digits,
    )
    image_relation["geometry"] = serializable_geometry_relation(
        geometry.relation,
        sample_keys=geometry.sample_keys,
        rate_values=rate_values,
        control_names=geometry.control_names,
        rounding_digits=rounding_digits,
    )
    image_relation["geometry_document_view"] = serializable_relation(
        sample_keys=geometry.sample_keys,
        rates=rate_values,
        columns=geometry_columns,
        rounding_digits=rounding_digits,
    )
    control_relations = {
        "image": serializable_control_relation(
            sample_keys=sample_keys,
            controls=image_controls,
            rounding_digits=rounding_digits,
        ),
        "geometry": serializable_control_relation(
            sample_keys=geometry.sample_keys,
            controls=geometry.control_columns,
            rounding_digits=rounding_digits,
        ),
    }
    report = {
        "measurement_relation": image_relation,
        "control_relations": control_relations,
        "population_statistics_by_rate": [
            _rounded(row, rounding_digits) for row in population_rows
        ],
        "statistics_by_rate": [
            _rounded(row, rounding_digits) for row in statistics
        ],
        "histogram_conditioning_controls_by_rate": [
            _rounded(row, rounding_digits) for row in conditioning_controls
        ],
        "image_statistic_nulls": {
            name: _rounded(mean_columns(values), rounding_digits)
            for name, values in image_controls.items()
        },
        "geometry_nulls": {
            name: _rounded(mean_columns(values), rounding_digits)
            for name, values in geometry.control_columns.items()
        },
        "covariance_reference": _rounded(
            mean_columns(covariance_reference),
            rounding_digits,
        ),
        "configuration": {
            "version": 11,
            "input_type": "terminal_cpu_numpy_statistical_relation",
            "colour_views": views,
            "native_shapes": [
                list(target.shape[-2:]) for target in target_images
            ],
            "histogram_bins": int(configuration["histogram_bins"]),
            "color_support_space": (
                "luminance plus joint red-minus-green/blue-minus-green"
            ),
            "color_support_divergence": (
                "target-to-reconstruction occupied-bin KL"
            ),
            "geometry_null_names": list(geometry.control_names),
            "geometry_views": len(geometry.shapes),
            "geometry_side": int(configuration["geometry_side"]),
            "geometry_shapes": [list(shape) for shape in geometry.shapes],
            "geometry_transport_directions": int(
                configuration["geometry_directions"]
            ),
            "geometry_level_fractions": list(
                configuration["geometry_level_fractions"]
            ),
            "geometry_epsilon": float(configuration["geometry_epsilon"]),
            "covariance_views": min(covariance_views, views),
            "covariance_lag_radius": covariance_lag_radius,
            "rounding_digits": rounding_digits,
        },
    }
    return TerminalStatisticalEvaluation(report=report, geometry=geometry)


__all__ = ["TerminalStatisticalEvaluation", "evaluate_statistical_relation"]
