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


def plot(rows: list[dict[str, float]], output: Path) -> None:
    minutes = [row["minute"] for row in rows]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)

    axes[0, 0].plot(minutes, [row["loss"] for row in rows], marker="o")
    axes[0, 0].set_title("median training objective")
    axes[0, 0].set_ylabel("loss")

    axes[0, 1].plot(
        minutes,
        [row["gradient_norm"] for row in rows],
        marker="o",
        label="gradient norm",
    )
    axes[0, 1].set_title("median gradient magnitude")
    axes[0, 1].set_ylabel("L2 norm")

    for band in range(4):
        axes[1, 0].plot(
            minutes,
            [row[f"band_{band}"] for row in rows],
            marker="o",
            label=f"scale {band}",
        )
    axes[1, 0].axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    axes[1, 0].set_title("relative band distortion")
    axes[1, 0].set_ylabel("error / null error")
    axes[1, 0].legend()

    axes[1, 1].plot(
        minutes,
        [row["d_loss_per_minute"] for row in rows],
        marker="o",
        label="d loss / minute",
    )
    axes[1, 1].plot(
        minutes,
        [row["d_gradient_norm_per_minute"] for row in rows],
        marker="o",
        label="d grad-norm / minute",
    )
    axes[1, 1].axhline(0.0, color="black", linewidth=0.8)
    axes[1, 1].set_title("wall-clock first derivatives")
    axes[1, 1].set_yscale("symlog", linthresh=0.01)
    axes[1, 1].legend()

    for axis in axes.flat:
        axis.set_xlabel("training minutes")
        axis.grid(alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=170)
    figure.savefig(output.with_suffix(".svg"))
    plt.close(figure)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin-seconds", type=float, default=60.0)
    arguments = parser.parse_args()
    rows = summarize(arguments.telemetry, arguments.bin_seconds)
    output = arguments.out
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(rows, indent=1) + "\n")
    plot(rows, output)
    print(output.with_suffix(".json"))


if __name__ == "__main__":
    main()
