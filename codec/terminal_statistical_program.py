"""Compose terminal codec measurements into one retained statistical relation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from codec.export_metrics import GEOMETRY_RECOVERY_NAMES
from codec.geometry_statistical_program import measure_geometry_relation
from codec.image_statistical_program import (
    measure_image_controls,
    measure_image_rates,
)
from codec.statistical_relation import (
    mean_columns,
    serializable_control_relation,
    serializable_relation,
)


def evaluate_statistical_relation(
    targets: Sequence[np.ndarray],
    reconstructions: Sequence[Sequence[np.ndarray]],
    *,
    sample_keys: Sequence[int],
    rate_values: Sequence[int],
    configuration: Mapping[str, object],
) -> dict[str, object]:
    """Measure, retain, derive, then summarize one evaluation relation."""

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
    configured_fields = configuration["geometry_field_names"]
    field_names = (
        None
        if configured_fields is None
        else tuple(str(name) for name in configured_fields)
    )
    configured_nulls = configuration["geometry_null_names"]
    null_names = (
        None
        if configured_nulls is None
        else tuple(str(name) for name in configured_nulls)
    )
    texture_radii = tuple(
        int(value) for value in configuration["geometry_texture_radii"]
    )
    level_fractions = tuple(
        float(value) for value in configuration["geometry_level_fractions"]
    )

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
    geometry, geometry_controls, geometry_shapes, selected_nulls = (
        measure_geometry_relation(
            target_images,
            reconstruction_rates,
            geometry_views=int(configuration["geometry_views"]),
            geometry_side=int(configuration["geometry_side"]),
            geometry_workers=int(configuration["geometry_workers"]),
            geometry_directions=int(configuration["geometry_directions"]),
            geometry_level_fractions=level_fractions,
            geometry_texture_radii=texture_radii,
            geometry_field_names=field_names,
            geometry_null_names=null_names,
            geometry_eps=float(configuration["geometry_epsilon"]),
        )
    )
    columns.update(geometry)

    channel_mean_histogram = image_controls["per_image_channel_mean"][
        "color_histogram_w1"
    ]
    columns["color_histogram_recovery_fraction"] = (
        1.0
        - columns["color_histogram_w1"]
        / np.maximum(channel_mean_histogram[None], eps)
    )
    wrong_geometry = geometry_controls["wrong_image"]
    for metric, name in GEOMETRY_RECOVERY_NAMES.items():
        if metric in columns and metric in wrong_geometry:
            columns[name] = (
                1.0
                - columns[metric]
                / np.maximum(wrong_geometry[metric][None], eps)
            )

    statistics = []
    for rate, population in enumerate(population_rows):
        row = mean_columns({
            metric: values[rate]
            for metric, values in columns.items()
            if metric != "sdf_svg_slice_count"
        })
        row.update(population)
        statistics.append(row)

    controls = {
        **{
            f"image/{name}": values
            for name, values in image_controls.items()
        },
        **{
            f"geometry/{name}": values
            for name, values in geometry_controls.items()
        },
        "target/covariance": covariance_reference,
    }

    def rounded(values: Mapping[str, float]) -> dict[str, float]:
        return {
            name: round(float(value), rounding_digits)
            for name, value in sorted(values.items())
            if name != "sdf_svg_slice_count"
        }

    return {
        "measurement_relation": serializable_relation(
            sample_keys=sample_keys,
            rates=rate_values,
            columns=columns,
            rounding_digits=rounding_digits,
        ),
        "control_relations": serializable_control_relation(
            sample_keys=sample_keys,
            controls=controls,
            rounding_digits=rounding_digits,
        ),
        "population_statistics_by_rate": [
            rounded(row) for row in population_rows
        ],
        "statistics_by_rate": [rounded(row) for row in statistics],
        "histogram_conditioning_controls_by_rate": [
            rounded(row) for row in conditioning_controls
        ],
        "image_statistic_nulls": {
            name: rounded(mean_columns(values))
            for name, values in image_controls.items()
        },
        "geometry_nulls": {
            name: rounded(mean_columns(values))
            for name, values in geometry_controls.items()
        },
        "covariance_reference": rounded(mean_columns(covariance_reference)),
        "configuration": {
            "version": 10,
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
            "geometry_texture_radii": list(texture_radii),
            "geometry_field_names": (
                None if field_names is None else list(field_names)
            ),
            "geometry_null_names": list(selected_nulls),
            "geometry_views": len(geometry_shapes),
            "geometry_side": int(configuration["geometry_side"]),
            "geometry_shapes": [list(shape) for shape in geometry_shapes],
            "geometry_transport_directions": int(
                configuration["geometry_directions"]
            ),
            "geometry_level_fractions": list(level_fractions),
            "geometry_epsilon": float(configuration["geometry_epsilon"]),
            "covariance_views": min(covariance_views, views),
            "covariance_lag_radius": covariance_lag_radius,
            "rounding_digits": rounding_digits,
        },
    }


__all__ = ["evaluate_statistical_relation"]

