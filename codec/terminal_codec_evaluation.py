"""Shared terminal metric and evidence orchestration for coefficient codecs."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from codec.eval_figures import write_contour_svg, write_evidence_png
from codec.terminal_statistical_program import evaluate_statistical_relation
from src.data.covariance_metrics import reconstruction_covariance
from src.data.geometry_relation import select_geometry_row


def _segments(
    values: np.ndarray,
    offsets: np.ndarray,
    row: int,
) -> np.ndarray:
    return values[offsets[row] : offsets[row + 1]]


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
    evaluation = evaluate_statistical_relation(
        targets,
        reconstruction_rows,
        sample_keys=sample_keys,
        rate_values=rates,
        configuration=evaluation_configuration,
    )
    strict = evaluation.report
    geometry = evaluation.geometry.relation
    measurement_columns = strict["measurement_relation"]["columns"]
    rounding_digits = int(evaluation_configuration["rounding_digits"])
    evidence_views = min(
        int(evaluation_configuration["evidence_views"]),
        len(evaluation.geometry.sample_keys),
    )
    evidence_rate_policy = str(
        evaluation_configuration["evidence_rate_policy"]
    )
    evidence_rates = rates if evidence_rate_policy == "all" else rates[-1:]
    evidence_side = int(evaluation_configuration["evidence_side"])
    descriptor_index = int(
        evaluation_configuration["geometry_evidence_descriptor_index"]
    )
    level_index = int(
        evaluation_configuration["geometry_evidence_level_index"]
    )

    evidence = []
    for rate in evidence_rates:
        rate_index = rates.index(rate)
        reconstructions = reconstructions_by_rate[rate]
        for view in range(evidence_views):
            target = targets[view]
            reconstruction = reconstructions[view]
            row = select_geometry_row(
                geometry,
                rate_index=rate_index,
                control_index=0,
                document_index=view,
                descriptor_index=descriptor_index,
                level_index=level_index,
            )
            histogram_w1 = float(
                measurement_columns["color_histogram_w1"][rate_index][view]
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
            transport = float(
                geometry.metric_columns["sdf_svg_transport_distance"][row]
            )
            stem = f"view_{view}_{rate_unit}_{rate}"
            evidence_name = f"{stem}_evidence.png"
            write_svg = bool(evaluation_configuration["write_contour_svg"])
            svg_name = f"{stem}_sdf_contours.svg" if write_svg else None
            write_evidence_png(
                output / evidence_name,
                target=target,
                reconstruction=reconstruction,
                covariance=covariance,
                color_histogram_w1=histogram_w1,
                geometry_transport_distance=transport,
                conditional_color_support_gate_margin=(
                    measurement_columns[
                        "document_color_support_gate_margin"
                    ][rate_index][view]
                ),
                budget=rate,
                checkpoint_step=checkpoint_step,
                context=f"step={checkpoint_step}  {rate_unit}={rate}",
                side=evidence_side,
            )
            if svg_name is not None:
                height, width = geometry.sdf_shapes[row]
                write_contour_svg(
                    output / svg_name,
                    width=int(width),
                    height=int(height),
                    target_segments=_segments(
                        geometry.target_segments,
                        geometry.target_segment_offsets,
                        row,
                    ),
                    reconstruction_segments=_segments(
                        geometry.reconstruction_segments,
                        geometry.reconstruction_segment_offsets,
                        row,
                    ),
                    title=(
                        f"checkpoint {checkpoint_name}, sample "
                        f"{sample_keys[view]}, {rate} {rate_unit}"
                    ),
                )
            evidence.append({
                "view": view,
                "sample_key": int(sample_keys[view]),
                "rate": int(rate),
                "budget": int(rate),
                "rate_unit": rate_unit,
                "shape": list(target.shape[-2:]),
                "evidence_png": evidence_name,
                "contours_svg": svg_name,
                "geometry_relation_row": row,
                "geometry_descriptor_index": descriptor_index,
                "geometry_descriptor": geometry.descriptor_names[
                    descriptor_index
                ],
                "geometry_level_index": level_index,
                "color_histogram_w1": round(
                    histogram_w1,
                    rounding_digits,
                ),
                "sdf_svg_transport_distance": round(
                    transport,
                    rounding_digits,
                ),
                **{
                    name: round(value, rounding_digits)
                    for name, value in covariance.statistics().items()
                },
            })

    native_shapes = [list(target.shape[-2:]) for target in targets]
    return {
        "rates": rates,
        "measurement_relation": strict["measurement_relation"],
        "control_relations": strict["control_relations"],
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
            "measurement_relation": strict["measurement_relation"],
            "control_relations": strict["control_relations"],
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
