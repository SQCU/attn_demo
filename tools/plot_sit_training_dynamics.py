"""Render wall-clock loss and gradient dynamics from SIT telemetry."""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def summarize(path: Path, bin_seconds: float) -> list[dict[str, float]]:
    records = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    training = [record for record in records if record.get("phase") == "train"]
    groups: dict[int, list[dict]] = {}
    for record in training:
        index = int(float(record["seconds"]) // bin_seconds)
        groups.setdefault(index, []).append(record)

    rows = []
    for index, records in sorted(groups.items()):
        rows.append(
            {
                "minute": _median(
                    [float(record["seconds"]) / 60.0 for record in records]
                ),
                "samples": float(len(records)),
                "loss": _median([float(record["loss"]) for record in records]),
                "gradient_norm": _median(
                    [float(record["gradient_norm"]) for record in records]
                ),
                "learning_rate": _median(
                    [float(record["learning_rate"]) for record in records]
                ),
                "images_seen": float(
                    max(
                        int(record["training_state"]["images_seen"])
                        for record in records
                    )
                ),
                "images_per_second": _median(
                    [
                        float(record["training_examples_per_second"])
                        for record in records
                    ]
                ),
                "target_batch": _median(
                    [
                        float(
                            record["critical_batch"][
                                "target_effective_batch"
                            ]
                        )
                        for record in records
                    ]
                ),
                **{
                    f"band_{band}": _median(
                        [
                            float(record["loss_components"]["band_relative"][band])
                            for record in records
                        ]
                    )
                    for band in range(4)
                },
            }
        )

    minutes = np.asarray([row["minute"] for row in rows], dtype=np.float64)
    for field in ("loss", "gradient_norm", "band_0", "band_1", "band_2", "band_3"):
        values = np.asarray([row[field] for row in rows], dtype=np.float64)
        slopes = np.gradient(values, minutes)
        for row, slope in zip(rows, slopes):
            row[f"d_{field}_per_minute"] = float(slope)
    return rows


def plot(
    series: dict[str, list[dict[str, float]]],
    output: Path,
    *,
    scale_after_minutes: float,
) -> None:
    figure, axes = plt.subplots(2, 4, figsize=(20, 9), constrained_layout=True)
    panels = (
        (axes[0, 0], "loss", "median training objective", "loss"),
        (axes[0, 1], "images_seen", "cumulative images", "images"),
        (axes[0, 2], "images_per_second", "training throughput", "images/s"),
        (axes[0, 3], "target_batch", "critical-batch policy", "target batch"),
        (axes[1, 0], "band_0", "approximation band", "error / null"),
        (axes[1, 1], "band_1", "detail band 1", "error / null"),
        (axes[1, 2], "band_2", "detail band 2", "error / null"),
        (axes[1, 3], "band_3", "finest detail band", "error / null"),
    )
    for label, rows in series.items():
        minutes = [row["minute"] for row in rows]
        for axis, field, _, _ in panels:
            axis.plot(
                minutes,
                [row[field] for row in rows],
                marker="o",
                label=label,
            )
    for axis, field, title, ylabel in panels:
        if field.startswith("band_"):
            axis.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
        if field == "loss" or field.startswith("band_"):
            visible = [
                row[field]
                for rows in series.values()
                for row in rows
                if row["minute"] >= scale_after_minutes
            ]
            low = min(visible)
            high = max(visible)
            if field.startswith("band_"):
                low = min(low, 1.0)
                high = max(high, 1.0)
            margin = max(0.01, 0.08 * (high - low))
            axis.set_ylim(low - margin, high + margin)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.legend(fontsize="small")

    for axis in axes.flat:
        axis.set_xlabel("training minutes")
        axis.grid(alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=170)
    figure.savefig(output.with_suffix(".svg"))
    plt.close(figure)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--telemetry", type=Path)
    parser.add_argument(
        "--series",
        action="append",
        default=[],
        metavar="LABEL=TELEMETRY",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin-seconds", type=float, default=60.0)
    parser.add_argument("--scale-after-minutes", type=float, default=1.0)
    arguments = parser.parse_args()
    paths = {
        label: Path(path)
        for label, path in (
            value.split("=", 1) for value in arguments.series
        )
    }
    if arguments.telemetry is not None:
        paths.setdefault(
            arguments.telemetry.parent.name,
            arguments.telemetry,
        )
    series = {
        label: summarize(path, arguments.bin_seconds)
        for label, path in paths.items()
    }
    output = arguments.out
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(series, indent=1) + "\n")
    plot(
        series,
        output,
        scale_after_minutes=arguments.scale_after_minutes,
    )
    print(output.with_suffix(".json"))


if __name__ == "__main__":
    main()
