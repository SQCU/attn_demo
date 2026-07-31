"""Compare matched MPSAE and Morton LogSNRCat training trajectories.

The comparison is deliberately expressed in wall-clock seconds, held-out
coefficient reconstruction geometry, deployment image metrics, and framed
payload bytes.  Training loss is retained as an optimizer diagnostic, but is
not treated as an image-quality measure.
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _json_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _evaluation_reports(root: Path) -> list[dict[str, Any]]:
    reports = []
    for path in root.glob("*/eval.json"):
        report = json.loads(path.read_text())
        report["_path"] = str(path)
        reports.append(report)
    return sorted(
        reports,
        key=lambda report: (
            float(report.get("training_seconds", 0.0)),
            int(report.get("steps", 0)),
        ),
    )


def _mpsae_rates(report: dict[str, Any]) -> dict[str, float]:
    return {
        budget: float(statistics["framed_payload_bytes_per_document"])
        for budget, statistics in report["tokens_by_budget"].items()
    }


def _logsnrcat_rates(report: dict[str, Any]) -> dict[str, float]:
    return {
        rate: float(rate)
        for rate in report["image_statistics_by_payload_bytes"]
    }


def _nearest_rate(
    rates: dict[str, float], target_bytes: float
) -> str:
    return min(rates, key=lambda key: abs(rates[key] - target_bytes))


def _series(
    reports: list[dict[str, Any]],
    codec: str,
    target_bytes: float,
) -> dict[str, Any]:
    first = reports[0]
    rates = (
        _mpsae_rates(first)
        if codec == "mpsae"
        else _logsnrcat_rates(first)
    )
    rate = _nearest_rate(rates, target_bytes)
    coefficient_key = (
        "coefficient_reconstruction_by_budget"
        if codec == "mpsae"
        else "coefficient_reconstruction_by_payload_bytes"
    )
    image_key = (
        "image_statistics_by_budget"
        if codec == "mpsae"
        else "image_statistics_by_payload_bytes"
    )
    usable = [
        report
        for report in reports
        if coefficient_key in report
        and rate in report[coefficient_key]
    ]
    return {
        "rate_key": rate,
        "payload_bytes": rates[rate],
        "seconds": [float(report["training_seconds"]) for report in usable],
        "steps": [int(report["steps"]) for report in usable],
        "coefficient_total": [
            float(report[coefficient_key][rate]["total"])
            for report in usable
        ],
        "color_histogram_w1": [
            float(report[image_key][rate]["color_histogram_w1"])
            for report in usable
        ],
        "sdf_transport": [
            float(report[image_key][rate]["sdf_svg_transport_distance"])
            for report in usable
        ],
        "spatial_correlation": [
            float(report[image_key][rate]["spatial_correlation"])
            for report in usable
        ],
        "reports": [report["_path"] for report in usable],
    }


def _training_series(path: Path) -> dict[str, list[float]]:
    records = [
        record
        for record in _json_lines(path)
        if record.get("phase") == "train"
    ]
    return {
        "seconds": [float(record["seconds"]) for record in records],
        "loss": [float(record["loss"]) for record in records],
        "examples_per_second": [
            float(record["training_examples_per_second"])
            for record in records
        ],
        "gradient_norm": [
            float(record["gradient_norm"]) for record in records
        ],
    }


def _interpolated_regret(
    mpsae: dict[str, Any], logsnrcat: dict[str, Any]
) -> dict[str, list[float]]:
    if len(mpsae["seconds"]) < 2 or len(logsnrcat["seconds"]) < 2:
        return {"seconds": [], "coefficient_loss_regret": []}
    start = max(min(mpsae["seconds"]), min(logsnrcat["seconds"]))
    stop = min(max(mpsae["seconds"]), max(logsnrcat["seconds"]))
    times = sorted(
        {
            float(value)
            for value in mpsae["seconds"] + logsnrcat["seconds"]
            if start <= value <= stop
        }
    )
    mpsae_loss = np.interp(
        times, mpsae["seconds"], mpsae["coefficient_total"]
    )
    logsnrcat_loss = np.interp(
        times, logsnrcat["seconds"], logsnrcat["coefficient_total"]
    )
    return {
        "seconds": times,
        "coefficient_loss_regret": (mpsae_loss - logsnrcat_loss).tolist(),
    }


def _final_rate_curve(
    report: dict[str, Any], codec: str
) -> dict[str, list[float]]:
    rates = (
        _mpsae_rates(report)
        if codec == "mpsae"
        else _logsnrcat_rates(report)
    )
    coefficient_key = (
        "coefficient_reconstruction_by_budget"
        if codec == "mpsae"
        else "coefficient_reconstruction_by_payload_bytes"
    )
    points = sorted(
        (
            byte_count,
            float(report[coefficient_key][rate]["total"]),
        )
        for rate, byte_count in rates.items()
        if rate in report.get(coefficient_key, {})
    )
    return {
        "payload_bytes": [point[0] for point in points],
        "coefficient_total": [point[1] for point in points],
    }


def _plot_line(
    axis: Any,
    x: list[float],
    y: list[float],
    label: str,
) -> None:
    if x and y:
        axis.plot(x, y, marker="o", linewidth=1.6, label=label)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--mpsae-run", type=Path, required=True)
    parser.add_argument("--mpsae-evaluations", type=Path, required=True)
    parser.add_argument("--logsnrcat-run", type=Path, required=True)
    parser.add_argument("--logsnrcat-evaluations", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--rate-match-bytes", type=float, default=5500.0)
    arguments = parser.parse_args()

    mpsae_reports = _evaluation_reports(arguments.mpsae_evaluations)
    logsnrcat_reports = _evaluation_reports(arguments.logsnrcat_evaluations)
    mpsae = _series(
        mpsae_reports, "mpsae", arguments.rate_match_bytes
    )
    logsnrcat = _series(
        logsnrcat_reports, "logsnrcat", arguments.rate_match_bytes
    )
    mpsae_training = _training_series(
        arguments.mpsae_run / "training.jsonl"
    )
    logsnrcat_training = _training_series(
        arguments.logsnrcat_run / "training.jsonl"
    )
    regret = _interpolated_regret(mpsae, logsnrcat)
    mpsae_rate_curve = _final_rate_curve(mpsae_reports[-1], "mpsae")
    logsnrcat_rate_curve = _final_rate_curve(
        logsnrcat_reports[-1], "logsnrcat"
    )

    figure, axes = plt.subplots(2, 4, figsize=(18, 9))
    for training, label in (
        (mpsae_training, "MPSAE"),
        (logsnrcat_training, "Morton LogSNRCat"),
    ):
        _plot_line(
            axes[0, 0], training["seconds"], training["loss"], label
        )
        _plot_line(
            axes[0, 1],
            training["seconds"],
            training["examples_per_second"],
            label,
        )
    for trajectory, label in (
        (mpsae, f"MPSAE {mpsae['payload_bytes']:.0f} B"),
        (
            logsnrcat,
            f"Morton LogSNRCat {logsnrcat['payload_bytes']:.0f} B",
        ),
    ):
        _plot_line(
            axes[0, 2],
            trajectory["seconds"],
            trajectory["coefficient_total"],
            label,
        )
        _plot_line(
            axes[0, 3],
            trajectory["seconds"],
            trajectory["color_histogram_w1"],
            label,
        )
        _plot_line(
            axes[1, 0],
            trajectory["seconds"],
            trajectory["sdf_transport"],
            label,
        )
        _plot_line(
            axes[1, 1],
            trajectory["seconds"],
            trajectory["spatial_correlation"],
            label,
        )
    _plot_line(
        axes[1, 2],
        regret["seconds"],
        regret["coefficient_loss_regret"],
        "MPSAE − LogSNRCat",
    )
    _plot_line(
        axes[1, 3],
        mpsae_rate_curve["payload_bytes"],
        mpsae_rate_curve["coefficient_total"],
        "MPSAE",
    )
    _plot_line(
        axes[1, 3],
        logsnrcat_rate_curve["payload_bytes"],
        logsnrcat_rate_curve["coefficient_total"],
        "Morton LogSNRCat",
    )
    titles = (
        "optimizer loss / wall clock",
        "training images / second",
        "held-out coefficient loss / wall clock",
        "color-histogram W1 / wall clock",
        "SDF transport / wall clock",
        "spatial correlation / wall clock",
        "rate-matched coefficient regret",
        "final rate–distortion",
    )
    for axis, title in zip(axes.flat, titles):
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        axis.set_xlabel(
            "payload bytes / image" if title == "final rate–distortion" else "training seconds"
        )
    axes[0, 0].set_ylabel("training objective")
    axes[0, 1].set_ylabel("images / second")
    axes[0, 2].set_ylabel("coefficient metric bundle")
    axes[0, 3].set_ylabel("Wasserstein-1")
    axes[1, 0].set_ylabel("transport distance")
    axes[1, 1].set_ylabel("correlation")
    axes[1, 2].set_ylabel("positive means MPSAE worse")
    axes[1, 3].set_ylabel("coefficient metric bundle")
    axes[1, 3].set_xscale("log")
    figure.suptitle(
        "Matched Morton-prefix codec comparison (deployment metrics and actual framed bytes)"
    )
    figure.tight_layout()

    output = arguments.output_directory
    output.mkdir(parents=True, exist_ok=True)
    figure_path = output / "codec_trajectory_comparison.png"
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)
    report = {
        "format": "matched_morton_codec_trajectory_v1",
        "rate_match_target_bytes": arguments.rate_match_bytes,
        "mpsae": mpsae,
        "logsnrcat": logsnrcat,
        "mpsae_training": mpsae_training,
        "logsnrcat_training": logsnrcat_training,
        "rate_matched_regret": regret,
        "final_rate_distortion": {
            "mpsae": mpsae_rate_curve,
            "logsnrcat": logsnrcat_rate_curve,
        },
        "figure": str(figure_path),
    }
    report_path = output / "comparison.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(report_path)


if __name__ == "__main__":
    main()
