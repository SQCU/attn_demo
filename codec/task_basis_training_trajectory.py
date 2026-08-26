"""Training-time figures from retained task-basis means and variances."""

from __future__ import annotations

import json
import math
from pathlib import Path
from collections.abc import Sequence

from PIL import Image, ImageDraw

from codec.task_basis_formats import (
    TASK_BASIS_EVALUATION_FORMAT,
    TASK_BASIS_TRAINING_TRAJECTORY_FORMAT,
)


def _plot_mean_variance(
    path: Path,
    times: list[float],
    means: list[float],
    variances: list[float],
    title: str,
) -> None:
    width, height = 960, 360
    image = Image.new("RGB", (width, height), (14, 14, 18))
    draw = ImageDraw.Draw(image)
    deviations = [math.sqrt(max(value, 0.0)) for value in variances]
    lower = [mean - deviation for mean, deviation in zip(means, deviations)]
    upper = [mean + deviation for mean, deviation in zip(means, deviations)]
    minimum = min(lower)
    maximum = max(upper)
    span = max(maximum - minimum, 1.0e-12)
    time_span = max(max(times) - min(times), 1.0e-12)

    def point(time: float, value: float) -> tuple[float, float]:
        return (
            42 + (time - min(times)) * (width - 62) / time_span,
            height - 32 - (value - minimum) * (height - 72) / span,
        )

    polygon = [
        *(point(time, value) for time, value in zip(times, upper)),
        *(point(time, value) for time, value in reversed(tuple(zip(times, lower)))),
    ]
    if len(polygon) >= 4:
        draw.polygon(polygon, fill=(42, 72, 96))
    mean_points = [point(time, value) for time, value in zip(times, means)]
    if len(mean_points) > 1:
        draw.line(mean_points, fill=(110, 205, 255), width=3)
    for coordinate in mean_points:
        draw.ellipse(
            (
                coordinate[0] - 3,
                coordinate[1] - 3,
                coordinate[0] + 3,
                coordinate[1] + 3,
            ),
            fill=(230, 245, 255),
        )
    draw.text((12, 8), title, fill=(240, 240, 240))
    draw.text(
        (12, height - 20),
        f"training seconds {min(times):.3f}..{max(times):.3f}; shaded ± population SD",
        fill=(180, 180, 180),
    )
    image.save(path)


def _append_metric_series(
    output: Path,
    series: list[dict[str, object]],
    *,
    relation: str,
    table: str,
    policy: str,
    epsilon: float,
    tail_mass: float,
    metric: str,
    times: list[float],
    distributions: list[dict[str, object]],
) -> None:
    means = [float(item["mean"]) for item in distributions]
    variances = [float(item["variance"]) for item in distributions]
    figure = output / (
        f"{policy}_epsilon_{epsilon:g}_tail_{tail_mass:g}_"
        f"{relation}_{table}_{metric}_by_training_time.png"
    )
    _plot_mean_variance(
        figure,
        times,
        means,
        variances,
        (
            f"{metric} | {relation}/{table} | {policy} | "
            f"epsilon={epsilon:g} tail={tail_mass:g}"
        ),
    )
    series.append(
        {
            "relation": relation,
            "table": table,
            "policy": policy,
            "critical_epsilon": epsilon,
            "child_logit_tail_mass": tail_mass,
            "metric": metric,
            "training_seconds": times,
            "mean": means,
            "variance": variances,
            "figure": str(figure),
        }
    )


def write_task_basis_training_trajectory(
    report_paths: Sequence[str | Path],
    output_directory: str | Path,
) -> Path | None:
    """Write d(task performance)/d(training time) from shared eval receipts."""

    reports = tuple(
        json.loads(Path(path).read_text()) for path in report_paths
    )
    if (
        not reports
        or reports[0]["format"] != TASK_BASIS_EVALUATION_FORMAT
    ):
        return None
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    series = []
    times = [
        float(report["training_state"]["training_seconds"])
        for report in reports
    ]
    for output_index, first in enumerate(reports[0]["outputs"]):
        policy = first["policy"]
        epsilon = first["critical_epsilon"]
        tail_mass = first["child_logit_tail_mass"]
        for relation_key, relation_name in (
            ("task_relation", "task_autoencoder"),
            (
                "coefficient_autoembedding_relation",
                "coefficient_autoembedding",
            ),
        ):
            for table_index, first_table in enumerate(
                first[relation_key]["tables"]
            ):
                for metric in first_table["distributions"]:
                    _append_metric_series(
                        output,
                        series,
                        relation=relation_name,
                        table=first_table["name"],
                        policy=policy,
                        epsilon=epsilon,
                        tail_mass=tail_mass,
                        metric=metric,
                        times=times,
                        distributions=[
                            report["outputs"][output_index][relation_key][
                                "tables"
                            ][table_index]["distributions"][metric]
                            for report in reports
                        ],
                    )
        for secondary_key, relation_name in (
            ("secondary_synthesis_relation", "secondary_synthesis"),
            (
                "coefficient_autoembedding_secondary_synthesis_relation",
                "coefficient_autoembedding_secondary_synthesis",
            ),
        ):
            secondary = first[secondary_key]
            for metric in (
                () if secondary is None else secondary["distributions"]
            ):
                _append_metric_series(
                    output,
                    series,
                    relation=relation_name,
                    table="basis_interpretation",
                    policy=policy,
                    epsilon=epsilon,
                    tail_mass=tail_mass,
                    metric=metric,
                    times=times,
                    distributions=[
                        report["outputs"][output_index][secondary_key][
                            "distributions"
                        ][metric]
                        for report in reports
                    ],
                )
    path = output / "training_trajectory.json"
    path.write_text(
        json.dumps(
            {
                "format": TASK_BASIS_TRAINING_TRAJECTORY_FORMAT,
                "reports": [str(path) for path in report_paths],
                "series": series,
            },
            indent=2,
        )
        + "\n"
    )
    return path


__all__ = ["write_task_basis_training_trajectory"]
