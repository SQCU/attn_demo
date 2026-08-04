"""Compare matched continuous-SIT projection variants over wall-clock time."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = (
    "color_histogram_w1",
    "spatial_correlation",
    "allblack_or_unconditional_collapse_fraction",
    "sdf_svg_transport_distance",
    "centered_r2",
)


def _records(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _training(controller_root: Path, bin_seconds: float) -> list[dict[str, float]]:
    island_records = []
    for path in sorted(controller_root.glob("*/training.jsonl")):
        records = [
            row for row in _records(path) if row.get("phase") == "train"
        ]
        if records:
            island_records.append(records)
    maximum_bin = max(
        int(float(row["seconds"]) // bin_seconds)
        for records in island_records
        for row in records
    )
    rows = []
    for bin_index in range(maximum_bin + 1):
        lower = bin_index * bin_seconds
        upper = (bin_index + 1) * bin_seconds
        selected = [
            row
            for records in island_records
            for row in records
            if lower <= float(row["seconds"]) < upper
        ]
        if not selected:
            continue
        island_latest = []
        for records in island_records:
            eligible = [row for row in records if float(row["seconds"]) < upper]
            if eligible:
                island_latest.append(eligible[-1])
        elapsed = median(float(row["seconds"]) for row in island_latest)
        images = sum(
            int(row["training_state"]["images_seen"])
            for row in island_latest
        )
        rows.append(
            {
                "seconds": median(float(row["seconds"]) for row in selected),
                "loss": median(float(row["loss"]) for row in selected),
                "gradient_norm": median(
                    float(row["gradient_norm"]) for row in selected
                ),
                "images_seen": float(images),
                "cumulative_images_per_second": images / elapsed,
            }
        )
    return rows


def _evaluations(evaluation_root: Path) -> list[dict[str, float]]:
    chronological = []
    for path in sorted(evaluation_root.glob("*/*/eval.json")):
        report = json.loads(path.read_text())
        report["_evidence_path"] = str(path)
        chronological.append(report)
    chronological.sort(key=lambda report: float(report["training_seconds"]))
    grouped: list[list[dict[str, object]]] = []
    for report in chronological:
        second = float(report["training_seconds"])
        if not grouped or abs(
            second
            - median(
                float(member["training_seconds"])
                for member in grouped[-1]
            )
        ) > 2.0:
            grouped.append([])
        grouped[-1].append(report)
    rows = []
    for reports in grouped:
        statistic_fields = [
            (
                "image_statistics_by_complete_content_scales"
                if "image_statistics_by_complete_content_scales" in report
                else "image_statistics_by_continuous_latent_positions"
            )
            for report in reports
        ]
        rates = [
            max(
                int(rate)
                for rate in report[statistic_field]
            )
            for report, statistic_field in zip(reports, statistic_fields)
        ]
        statistics = [
            report[statistic_field][str(rate)]
            for report, statistic_field, rate in zip(
                reports,
                statistic_fields,
                rates,
            )
        ]
        rows.append(
            {
                "seconds": median(
                    float(report["training_seconds"]) for report in reports
                ),
                **{
                    name: median(float(row[name]) for row in statistics)
                    for name in METRICS
                },
                "reports": [
                    str(report["_evidence_path"]) for report in reports
                ],
            }
        )
    return rows


def _variant(value: str, bin_seconds: float) -> tuple[str, dict[str, object]]:
    label, separator, paths = value.partition("=")
    if not separator:
        raise ValueError("variant must be LABEL=RUN_ROOT::EVALUATION_ROOT")
    run_value, separator, evaluation_value = paths.partition("::")
    if not separator:
        raise ValueError("variant must be LABEL=RUN_ROOT::EVALUATION_ROOT")
    run_root = Path(run_value).expanduser().resolve()
    evaluation_root = Path(evaluation_value).expanduser().resolve()
    return label, {
        "run_root": str(run_root),
        "evaluation_root": str(evaluation_root),
        "training": _training(run_root, bin_seconds),
        "evaluation": _evaluations(evaluation_root),
    }


def _plot(variants: dict[str, dict[str, object]], destination: Path) -> None:
    figure, axes = plt.subplots(2, 4, figsize=(19, 9), constrained_layout=True)
    training_panels = (
        (axes[0, 0], "loss", "optimizer objective", "loss"),
        (axes[0, 1], "images_seen", "cumulative training examples", "images"),
        (
            axes[0, 2],
            "cumulative_images_per_second",
            "cumulative accelerator throughput",
            "images/s",
        ),
        (axes[0, 3], "gradient_norm", "gradient norm", "L2 norm"),
    )
    evaluation_panels = (
        (axes[1, 0], "color_histogram_w1", "colour histogram W1", "lower"),
        (axes[1, 1], "spatial_correlation", "spatial correlation", "higher"),
        (
            axes[1, 2],
            "allblack_or_unconditional_collapse_fraction",
            "collapsed-view fraction",
            "lower",
        ),
        (axes[1, 3], "sdf_svg_transport_distance", "SDF transport", "lower"),
    )
    for label, variant in variants.items():
        training = variant["training"]
        evaluation = variant["evaluation"]
        for axis, field, _, _ in training_panels:
            axis.plot(
                [row["seconds"] / 60.0 for row in training],
                [row[field] for row in training],
                marker="o",
                label=label,
            )
        for axis, field, _, _ in evaluation_panels:
            axis.plot(
                [row["seconds"] / 60.0 for row in evaluation],
                [row[field] for row in evaluation],
                marker="o",
                linewidth=1.8,
                label=label,
            )
    for axis, _, title, ylabel in (*training_panels, *evaluation_panels):
        axis.set_title(title)
        axis.set_xlabel("training minutes")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle(
        "Matched mixed Haar/Morton training: projection representation comparison"
    )
    figure.savefig(destination.with_suffix(".png"), dpi=180)
    figure.savefig(destination.with_suffix(".svg"))
    plt.close(figure)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--variant", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bin-seconds", type=float, default=60.0)
    arguments = parser.parse_args()
    variants = dict(
        _variant(value, arguments.bin_seconds) for value in arguments.variant
    )
    output = arguments.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "format": "sit_projection_factorization_comparison_v1",
                "variants": variants,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    _plot(variants, output)
    print(output.with_suffix(".json"))


if __name__ == "__main__":
    main()
