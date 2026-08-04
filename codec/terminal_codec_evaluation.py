"""Shared terminal metric and evidence orchestration for coefficient codecs."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from codec.covariance_metrics import reconstruction_covariance
from codec.eval_figures import write_evidence_png
from codec.export_metrics import (
    resize_terminal_image,
    strict_export_statistics_ragged,
)
from codec.sdf_svg_metrics import (
    analyze_prepared_image_geometry,
    prepare_target_geometry,
    write_contour_svg,
)


def _exact_marginal_w1(
    reconstruction: np.ndarray,
    target: np.ndarray,
) -> float:
    reconstruction_values = np.sort(
        reconstruction.reshape(reconstruction.shape[0], -1),
        axis=-1,
    )
    target_values = np.sort(
        target.reshape(target.shape[0], -1),
        axis=-1,
    )
    return float(np.abs(reconstruction_values - target_values).mean())


def evaluate_terminal_reconstructions(
    *,
    targets: Sequence[np.ndarray],
    reconstructions_by_rate: Mapping[int, Sequence[np.ndarray]],
    sample_keys: Sequence[int],
    evaluation_configuration: Mapping[str, object],
    output: Path,
    checkpoint_name: str,
    checkpoint_step: int,
    rate_unit: str,
) -> dict[str, object]:
    """Evaluate and render one ordered reconstruction rate family."""

    rates = tuple(reconstructions_by_rate)
    reconstruction_rows = tuple(
        tuple(reconstructions_by_rate[rate]) for rate in rates
    )
    rounding_digits = int(evaluation_configuration["rounding_digits"])
    configured_field_names = evaluation_configuration[
        "geometry_field_names"
    ]
    geometry_field_names = (
        None
        if configured_field_names is None
        else tuple(str(name) for name in configured_field_names)
    )
    configured_null_names = evaluation_configuration[
        "geometry_null_names"
    ]
    geometry_null_names = (
        None
        if configured_null_names is None
        else tuple(str(name) for name in configured_null_names)
    )
    strict = strict_export_statistics_ragged(
        targets,
        reconstruction_rows,
        histogram_bins=int(evaluation_configuration["histogram_bins"]),
        geometry_views=int(evaluation_configuration["geometry_views"]),
        geometry_side=int(evaluation_configuration["geometry_side"]),
        geometry_workers=int(evaluation_configuration["geometry_workers"]),
        geometry_directions=int(
            evaluation_configuration["geometry_directions"]
        ),
        geometry_level_fractions=tuple(
            float(value)
            for value in evaluation_configuration[
                "geometry_level_fractions"
            ]
        ),
        geometry_texture_radii=tuple(
            int(value)
            for value in evaluation_configuration[
                "geometry_texture_radii"
            ]
        ),
        geometry_field_names=geometry_field_names,
        geometry_null_names=geometry_null_names,
        geometry_eps=float(evaluation_configuration["geometry_epsilon"]),
        covariance_views=int(
            evaluation_configuration["covariance_views"]
        ),
        covariance_lag_radius=int(
            evaluation_configuration["covariance_lag_radius"]
        ),
        eps=float(evaluation_configuration["image_metric_epsilon"]),
        rounding_digits=rounding_digits,
        color_support_acceptance_margin=float(
            evaluation_configuration[
                "color_support_acceptance_margin"
            ]
        ),
    )

    evidence_views = min(
        int(evaluation_configuration["evidence_views"]),
        len(targets),
    )
    evidence_rates = (
        rates
        if evaluation_configuration["evidence_rate_policy"] == "all"
        else rates[-1:]
    )
    level_fractions = tuple(
        float(value)
        for value in evaluation_configuration["geometry_level_fractions"]
    )
    texture_radii = tuple(
        int(value)
        for value in evaluation_configuration[
            "geometry_texture_radii"
        ]
    )
    directions = int(evaluation_configuration["geometry_directions"])
    geometry_epsilon = float(
        evaluation_configuration["geometry_epsilon"]
    )
    evidence_side = int(evaluation_configuration["evidence_side"])
    geometry_side = int(evaluation_configuration["geometry_side"])
    prepared_evidence_geometry = []
    geometry_shapes = []
    for target in targets[:evidence_views]:
        geometry_target = target
        height, width = target.shape[-2:]
        longest = max(height, width)
        if longest > geometry_side:
            scale = geometry_side / longest
            height = max(1, round(height * scale))
            width = max(1, round(width * scale))
            geometry_target = resize_terminal_image(
                target,
                height,
                width,
            )
        prepared_evidence_geometry.append(
            prepare_target_geometry(
                geometry_target,
                level_fractions=level_fractions,
                texture_radii=texture_radii,
                field_names=geometry_field_names,
                eps=geometry_epsilon,
            )
        )
        geometry_shapes.append((height, width))

    evidence = []
    for rate in evidence_rates:
        reconstructions = reconstructions_by_rate[rate]
        for view in range(evidence_views):
            target = targets[view]
            reconstruction = reconstructions[view]
            geometry_height, geometry_width = geometry_shapes[view]
            geometry_reconstruction = reconstruction
            if reconstruction.shape[-2:] != (
                geometry_height,
                geometry_width,
            ):
                geometry_reconstruction = resize_terminal_image(
                    reconstruction,
                    geometry_height,
                    geometry_width,
                )
            geometry = analyze_prepared_image_geometry(
                geometry_reconstruction,
                prepared_evidence_geometry[view],
                directions=directions,
            )
            histogram_w1 = _exact_marginal_w1(
                reconstruction,
                target,
            )
            covariance = reconstruction_covariance(
                reconstruction,
                target,
                lag_radius=int(
                    evaluation_configuration["covariance_lag_radius"]
                ),
                eps=float(
                    evaluation_configuration["image_metric_epsilon"]
                ),
            )
            stem = f"view_{view}_{rate_unit}_{rate}"
            evidence_name = f"{stem}_evidence.png"
            write_svg = bool(evaluation_configuration["write_contour_svg"])
            svg_name = f"{stem}_sdf_contours.svg" if write_svg else None
            write_evidence_png(
                output / evidence_name,
                target=target,
                reconstruction=reconstruction,
                geometry=geometry,
                covariance=covariance,
                color_histogram_w1=histogram_w1,
                conditional_color_support_gate_margin=(
                    strict["statistics_by_rate"][rates.index(rate)][
                        "conditional_color_support_gate_margin"
                    ]
                ),
                budget=rate,
                checkpoint_step=checkpoint_step,
                context=(
                    f"step={checkpoint_step}  {rate_unit}={rate}"
                ),
                side=evidence_side,
            )
            if svg_name is not None:
                write_contour_svg(
                    output / svg_name,
                    geometry,
                    title=(
                        f"checkpoint {checkpoint_name}, sample "
                        f"{sample_keys[view]}, {rate} {rate_unit}"
                    ),
                )
            evidence.append(
                {
                    "view": view,
                    "sample_key": int(sample_keys[view]),
                    "rate": int(rate),
                    "budget": int(rate),
                    "rate_unit": rate_unit,
                    "shape": list(target.shape[-2:]),
                    "evidence_png": evidence_name,
                    "contours_svg": svg_name,
                    "color_histogram_w1": round(
                        histogram_w1,
                        rounding_digits,
                    ),
                    "sdf_svg_transport_distance": round(
                        geometry.statistics[
                            "sdf_svg_transport_distance"
                        ],
                        rounding_digits,
                    ),
                    "boundary_sdf_svg_transport_distance": round(
                        geometry.statistics[
                            "boundary_sdf_svg_transport_distance"
                        ],
                        rounding_digits,
                    ),
                    "texture_sdf_svg_transport_distance": round(
                        geometry.statistics[
                            "texture_sdf_svg_transport_distance"
                        ],
                        rounding_digits,
                    ),
                    "texture_envelope_sdf_svg_transport_distance": round(
                        geometry.statistics[
                            "texture_envelope_sdf_svg_transport_distance"
                        ],
                        rounding_digits,
                    ),
                    "texture_region_sdf_svg_transport_distance": round(
                        geometry.statistics[
                            "texture_region_sdf_svg_transport_distance"
                        ],
                        rounding_digits,
                    ),
                    "texture_partition_sdf_svg_transport_distance": round(
                        geometry.statistics[
                            "texture_partition_sdf_svg_transport_distance"
                        ],
                        rounding_digits,
                    ),
                    "texture_structure_sdf_svg_transport_distance": round(
                        geometry.statistics[
                            "texture_structure_sdf_svg_transport_distance"
                        ],
                        rounding_digits,
                    ),
                    **{
                        name: round(value, rounding_digits)
                        for name, value in covariance.statistics().items()
                    },
                }
            )

    native_shapes = [list(target.shape[-2:]) for target in targets]
    return {
        "rates": rates,
        "statistics_by_rate": {
            str(rate): strict["statistics_by_rate"][index]
            for index, rate in enumerate(rates)
        },
        "histogram_conditioning_controls_by_rate": {
            str(rate): strict[
                "histogram_conditioning_controls_by_rate"
            ][index]
            for index, rate in enumerate(rates)
        },
        "image_statistic_nulls": strict["image_statistic_nulls"],
        "covariance_reference": strict["covariance_reference"],
        "strict_image_evaluation": {
            **strict["configuration"],
            "geometry_nulls": strict["geometry_nulls"],
            "evidence": evidence,
        },
        "native_shapes": native_shapes,
        "evaluation_shape": (
            native_shapes[0]
            if all(shape == native_shapes[0] for shape in native_shapes)
            else None
        ),
    }


__all__ = ["evaluate_terminal_reconstructions"]
