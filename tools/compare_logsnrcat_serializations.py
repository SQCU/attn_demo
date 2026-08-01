"""Compare matched Morton-causal and plane-noncausal LogSNRCat runs.

Both inputs use the same coefficient-native frequency/amplitude patch codec,
public binary codes, residual levels, optimizer transaction, held-out fields,
and framed-byte accounting.  The named control restores the reference plane
patch order and noncausal center attention; the treatment orders patches by
Morton rank and makes the center transformer causal.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _records(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _training(run: Path) -> dict[str, list[float]]:
    records = [
        record
        for record in _records(run / "training.jsonl")
        if record.get("phase") == "train"
    ]
    return {
        "seconds": [float(record["seconds"]) for record in records],
        "loss": [float(record["loss"]) for record in records],
        "images_per_second": [
            float(record["training_examples_per_second"])
            for record in records
        ],
        "gradient_norm": [
            float(record["gradient_norm"]) for record in records
        ],
    }


def _reports(directory: Path) -> list[dict[str, Any]]:
    reports = []
    for path in directory.glob("*/eval.json"):
        report = json.loads(path.read_text())
        report["_path"] = str(path)
        reports.append(report)
    return sorted(
        reports,
        key=lambda report: (
            float(report["training_seconds"]),
            int(report["steps"]),
        ),
    )


def _rate(report: dict[str, Any], target: float) -> str:
    rates = report["image_statistics_by_payload_bytes"]
    return min(rates, key=lambda value: abs(float(value) - target))


def _trajectory(
    reports: list[dict[str, Any]], target: float
) -> dict[str, Any]:
    selected = [(_rate(report, target), report) for report in reports]
    return {
        "rate": selected[-1][0],
        "rates": [rate for rate, _ in selected],
        "seconds": [
            float(report["training_seconds"])
            for _, report in selected
        ],
        "steps": [int(report["steps"]) for _, report in selected],
        "coefficient_total": [
            float(
                report["coefficient_reconstruction_by_payload_bytes"][rate][
                    "total"
                ]
            )
            for rate, report in selected
        ],
        "histogram_w1": [
            float(
                report["image_statistics_by_payload_bytes"][rate][
                    "color_histogram_w1"
                ]
            )
            for rate, report in selected
        ],
        "sdf_transport": [
            float(
                report["image_statistics_by_payload_bytes"][rate][
                    "sdf_svg_transport_distance"
                ]
            )
            for rate, report in selected
        ],
        "spatial_correlation": [
            float(
                report["image_statistics_by_payload_bytes"][rate][
                    "spatial_correlation"
                ]
            )
            for rate, report in selected
        ],
        "reconstruction_variance": [
            float(
                report["image_statistics_by_payload_bytes"][rate][
                    "reconstruction_spatial_variance"
                ]
            )
            for rate, report in selected
        ],
        "reports": [report["_path"] for _, report in selected],
    }


def _regret(
    morton: dict[str, Any], plane: dict[str, Any], metric: str
) -> dict[str, list[float]]:
    start = max(min(morton["seconds"]), min(plane["seconds"]))
    stop = min(max(morton["seconds"]), max(plane["seconds"]))
    seconds = sorted(
        {
            float(value)
            for value in morton["seconds"] + plane["seconds"]
            if start <= value <= stop
        }
    )
    return {
        "seconds": seconds,
        "morton_minus_plane": (
            np.interp(seconds, morton["seconds"], morton[metric])
            - np.interp(seconds, plane["seconds"], plane[metric])
        ).tolist(),
    }


def _rate_curve(report: dict[str, Any]) -> dict[str, list[float]]:
    points = sorted(
        (
            float(rate),
            float(values["total"]),
        )
        for rate, values in report[
            "coefficient_reconstruction_by_payload_bytes"
        ].items()
    )
    return {
        "payload_bytes": [point[0] for point in points],
        "coefficient_total": [point[1] for point in points],
    }


def _line(axis: Any, x: list[float], y: list[float], label: str) -> None:
    axis.plot(x, y, marker="o", linewidth=1.6, label=label)


def _trajectory_figure(
    morton_training: dict[str, list[float]],
    plane_training: dict[str, list[float]],
    morton: dict[str, Any],
    plane: dict[str, Any],
    morton_curve: dict[str, list[float]],
    plane_curve: dict[str, list[float]],
    output: Path,
) -> Path:
    figure, axes = plt.subplots(2, 4, figsize=(18, 9))
    for training, label in (
        (morton_training, "Morton causal"),
        (plane_training, "Plane noncausal"),
    ):
        _line(axes[0, 0], training["seconds"], training["loss"], label)
        _line(
            axes[0, 1],
            training["seconds"],
            training["images_per_second"],
            label,
        )
    for trajectory, label in (
        (morton, "Morton causal"),
        (plane, "Plane noncausal"),
    ):
        _line(
            axes[0, 2],
            trajectory["seconds"],
            trajectory["coefficient_total"],
            label,
        )
        _line(
            axes[0, 3],
            trajectory["seconds"],
            trajectory["histogram_w1"],
            label,
        )
        _line(
            axes[1, 0],
            trajectory["seconds"],
            trajectory["sdf_transport"],
            label,
        )
        _line(
            axes[1, 1],
            trajectory["seconds"],
            trajectory["spatial_correlation"],
            label,
        )
    coefficient_regret = _regret(morton, plane, "coefficient_total")
    _line(
        axes[1, 2],
        coefficient_regret["seconds"],
        coefficient_regret["morton_minus_plane"],
        "Morton − plane",
    )
    _line(
        axes[1, 3],
        morton_curve["payload_bytes"],
        morton_curve["coefficient_total"],
        "Morton causal",
    )
    _line(
        axes[1, 3],
        plane_curve["payload_bytes"],
        plane_curve["coefficient_total"],
        "Plane noncausal",
    )
    titles = (
        "optimizer objective / wall clock",
        "training images / second",
        "held-out coefficient metric / wall clock",
        "color-histogram W1 / wall clock",
        "SDF transport / wall clock",
        "spatial correlation / wall clock",
        "serialization regret",
        "final rate–distortion",
    )
    for axis, title in zip(axes.flat, titles):
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        axis.set_xlabel(
            "payload bytes / image"
            if title == "final rate–distortion"
            else "training seconds"
        )
    axes[0, 0].set_ylabel("training objective")
    axes[0, 1].set_ylabel("images / second")
    axes[0, 2].set_ylabel("coefficient metric bundle")
    axes[0, 3].set_ylabel("Wasserstein-1")
    axes[1, 0].set_ylabel("transport distance")
    axes[1, 1].set_ylabel("correlation")
    axes[1, 2].set_ylabel("positive means Morton is worse")
    axes[1, 3].set_ylabel("coefficient metric bundle")
    axes[1, 3].set_xscale("log")
    figure.suptitle(
        "LogSNRCat serialization comparison at nearest framed-byte rates"
    )
    figure.tight_layout()
    path = output / "serialization_trajectory_comparison.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _evidence_figure(
    morton_directory: Path,
    plane_directory: Path,
    morton_rate: str,
    plane_rate: str,
    output: Path,
) -> Path:
    figure, axes = plt.subplots(2, 4, figsize=(20, 10))
    for row, (directory, label, rate) in enumerate(
        (
            (morton_directory, "Morton causal", morton_rate),
            (plane_directory, "Plane noncausal", plane_rate),
        )
    ):
        for view, axis in enumerate(axes[row]):
            path = (
                directory
                / "final"
                / f"view_{view}_mean_payload_bytes_{rate}_evidence.png"
            )
            axis.imshow(plt.imread(path))
            axis.set_title(f"{label}, view {view}")
            axis.axis("off")
    figure.suptitle(
        "Literal reference/reconstruction/error evidence at nearest matched bytes"
    )
    figure.tight_layout()
    path = output / "serialization_render_comparison.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--morton-run", type=Path, required=True)
    parser.add_argument("--morton-evaluations", type=Path, required=True)
    parser.add_argument("--plane-run", type=Path, required=True)
    parser.add_argument("--plane-evaluations", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--rate-match-bytes", type=float, default=5731.0)
    arguments = parser.parse_args()

    morton_reports = _reports(arguments.morton_evaluations)
    plane_reports = _reports(arguments.plane_evaluations)
    morton = _trajectory(morton_reports, arguments.rate_match_bytes)
    plane = _trajectory(plane_reports, arguments.rate_match_bytes)
    morton_training = _training(arguments.morton_run)
    plane_training = _training(arguments.plane_run)
    morton_curve = _rate_curve(morton_reports[-1])
    plane_curve = _rate_curve(plane_reports[-1])
    output = arguments.output_directory
    output.mkdir(parents=True, exist_ok=True)
    trajectory_figure = _trajectory_figure(
        morton_training,
        plane_training,
        morton,
        plane,
        morton_curve,
        plane_curve,
        output,
    )
    render_figure = _evidence_figure(
        arguments.morton_evaluations,
        arguments.plane_evaluations,
        morton["rate"],
        plane["rate"],
        output,
    )
    comparison = {
        "format": "logsnrcat_serialization_comparison_v2",
        "treatment": "Morton patch order with causal center attention",
        "control": "plane patch order with noncausal center attention",
        "target_rate_bytes": arguments.rate_match_bytes,
        "final_rates": {
            "morton_payload_bytes": float(morton["rate"]),
            "plane_payload_bytes": float(plane["rate"]),
        },
        "morton": morton,
        "plane": plane,
        "morton_training": morton_training,
        "plane_training": plane_training,
        "regret_morton_minus_plane": {
            metric: _regret(morton, plane, metric)
            for metric in (
                "coefficient_total",
                "histogram_w1",
                "sdf_transport",
                "spatial_correlation",
                "reconstruction_variance",
            )
        },
        "final_rate_distortion": {
            "morton": morton_curve,
            "plane": plane_curve,
        },
        "trajectory_figure": str(trajectory_figure),
        "render_figure": str(render_figure),
    }
    path = output / "comparison.json"
    path.write_text(json.dumps(comparison, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
