"""Compare literal Morton-block BPE against Morton LogSNRCat evidence."""

from argparse import ArgumentParser
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


METRICS = (
    ("coefficient", "coefficient metric bundle"),
    ("color_histogram_w1", "color-histogram W1"),
    ("sdf_svg_transport_distance", "SDF/SVG transport"),
    ("spatial_correlation", "spatial correlation"),
)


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


def _training_records(run: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (run / "training.jsonl").read_text().splitlines()
        if line.strip()
    ]


def _metric(report: dict[str, Any], rate: str, name: str) -> float:
    if name == "coefficient":
        return float(
            report["coefficient_reconstruction_by_payload_bytes"][rate][
                "total"
            ]
        )
    return float(report["image_statistics_by_payload_bytes"][rate][name])


def _final_curve(
    report: dict[str, Any], metric: str
) -> tuple[list[float], list[float]]:
    points = sorted(
        (
            float(rate),
            _metric(report, rate, metric),
        )
        for rate in report["image_statistics_by_payload_bytes"]
    )
    return (
        [point[0] for point in points],
        [point[1] for point in points],
    )


def _bpe_trajectory(
    reports: list[dict[str, Any]],
    granularity: int,
    metric: str,
) -> tuple[list[float], list[float], list[float]]:
    rows = []
    for report in reports:
        rates = report["granularity_by_payload_bytes"]
        rate = next(
            key for key, value in rates.items() if int(value) == granularity
        )
        rows.append(
            (
                float(report["training_seconds"]),
                float(rate),
                _metric(report, rate, metric),
            )
        )
    return (
        [row[0] for row in rows],
        [row[1] for row in rows],
        [row[2] for row in rows],
    )


def _logsnrcat_trajectory(
    reports: list[dict[str, Any]],
    target_rate: float,
    metric: str,
) -> tuple[list[float], list[float]]:
    rate = min(
        reports[0]["image_statistics_by_payload_bytes"],
        key=lambda value: abs(float(value) - target_rate),
    )
    return (
        [float(report["training_seconds"]) for report in reports],
        [_metric(report, rate, metric) for report in reports],
    )


def _comparison_figure(
    bpe_reports: list[dict[str, Any]],
    logsnrcat_reports: list[dict[str, Any]],
    output: Path,
) -> Path:
    figure, axes = plt.subplots(2, 4, figsize=(19, 9))
    bpe_final = bpe_reports[-1]
    logsnrcat_final = logsnrcat_reports[-1]
    for column, (metric, title) in enumerate(METRICS):
        bpe_x, bpe_y = _final_curve(bpe_final, metric)
        log_x, log_y = _final_curve(logsnrcat_final, metric)
        axes[0, column].plot(
            bpe_x,
            bpe_y,
            marker="o",
            linewidth=1.7,
            label="Morton block VQ+BPE",
        )
        axes[0, column].plot(
            log_x,
            log_y,
            marker="o",
            linewidth=1.7,
            label="Morton LogSNRCat",
        )
        axes[0, column].set_xscale("log")
        axes[0, column].set_title(f"final {title} / bytes")
        axes[0, column].set_xlabel("framed bytes / image")
        axes[0, column].set_ylabel(title)
        axes[0, column].grid(alpha=0.25)
        axes[0, column].legend(fontsize=8)

        for granularity in (1, 4, 16):
            seconds, rates, values = _bpe_trajectory(
                bpe_reports,
                granularity,
                metric,
            )
            axes[1, column].plot(
                seconds,
                values,
                marker="o",
                linewidth=1.4,
                label=(
                    f"BPE {granularity} brick/token "
                    f"({rates[-1]:.0f} B final)"
                ),
            )
        seconds, values = _logsnrcat_trajectory(
            logsnrcat_reports,
            5731.0,
            metric,
        )
        axes[1, column].plot(
            seconds,
            values,
            marker="o",
            linewidth=1.4,
            label="LogSNRCat 5731 B",
        )
        axes[1, column].set_title(f"{title} / training wall clock")
        axes[1, column].set_xlabel("active training seconds")
        axes[1, column].set_ylabel(title)
        axes[1, column].grid(alpha=0.25)
        axes[1, column].legend(fontsize=7)
    figure.suptitle(
        "Morton coefficient-patch tokenization: literal BPE baseline versus learned patch AE"
    )
    figure.tight_layout()
    path = output / "morton_bpe_vs_logsnrcat_metrics.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _render_figure(
    bpe_directory: Path,
    logsnrcat_directory: Path,
    bpe_report: dict[str, Any],
    output: Path,
) -> Path:
    bpe_rate = next(
        rate
        for rate, granularity in bpe_report[
            "granularity_by_payload_bytes"
        ].items()
        if int(granularity) == 1
    )
    logsnrcat_rate = "5731"
    figure, axes = plt.subplots(2, 4, figsize=(20, 10))
    for row, (directory, rate, label) in enumerate(
        (
            (bpe_directory, bpe_rate, "Morton block VQ+BPE"),
            (logsnrcat_directory, logsnrcat_rate, "Morton LogSNRCat"),
        )
    ):
        for view, axis in enumerate(axes[row]):
            path = (
                directory
                / "final"
                / f"view_{view}_mean_payload_bytes_{rate}_evidence.png"
            )
            axis.imshow(plt.imread(path))
            axis.set_title(f"{label}, {rate} B, view {view}")
            axis.axis("off")
    figure.suptitle(
        "Literal reference / reconstruction / histogram / contour / covariance evidence"
    )
    figure.tight_layout()
    path = output / "morton_bpe_vs_logsnrcat_renders.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def _training_figure(
    records: list[dict[str, Any]],
    output: Path,
) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for granularity in (1, 4, 16):
        lloyd = [
            record
            for record in records
            if record["phase"] == "lloyd"
            and int(record["granularity"]) == granularity
        ]
        axes[0].plot(
            [float(record["seconds"]) for record in lloyd],
            [
                float(record["mean_coordinate_distortion"])
                for record in lloyd
            ],
            linewidth=1.7,
            label=f"{granularity} brick/token",
        )
    bpe = [record for record in records if record["phase"] == "bpe"]
    labels = [f"{record['granularity']} brick" for record in bpe]
    positions = list(range(len(bpe)))
    axes[1].bar(
        [position - 0.18 for position in positions],
        [int(record["base_tokens"]) for record in bpe],
        width=0.36,
        label="base IDs",
    )
    axes[1].bar(
        [position + 0.18 for position in positions],
        [int(record["fused_tokens"]) for record in bpe],
        width=0.36,
        label="BPE IDs",
    )
    axes[1].set_xticks(positions, labels)
    axes[1].set_yscale("log")
    axes[0].set_title("Lloyd coefficient-patch loss / wall clock")
    axes[0].set_xlabel("active training seconds")
    axes[0].set_ylabel("mean squared error / coefficient")
    axes[1].set_title("Literal adjacent-pair fusion")
    axes[1].set_ylabel("training-corpus token count")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    path = output / "morton_bpe_training_loss_and_fusion.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--bpe-run", type=Path, required=True)
    parser.add_argument("--bpe-evaluations", type=Path, required=True)
    parser.add_argument("--logsnrcat-evaluations", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()

    bpe_reports = _reports(arguments.bpe_evaluations)
    logsnrcat_reports = _reports(arguments.logsnrcat_evaluations)
    output = arguments.output_directory
    output.mkdir(parents=True, exist_ok=True)
    training_records = _training_records(arguments.bpe_run)
    metric_figure = _comparison_figure(
        bpe_reports,
        logsnrcat_reports,
        output,
    )
    render_figure = _render_figure(
        arguments.bpe_evaluations,
        arguments.logsnrcat_evaluations,
        bpe_reports[-1],
        output,
    )
    training_figure = _training_figure(training_records, output)
    final = {
        "format": "morton_bpe_logsnrcat_comparison_v1",
        "bpe_final_report": bpe_reports[-1]["_path"],
        "logsnrcat_final_report": logsnrcat_reports[-1]["_path"],
        "bpe_training_seconds": float(
            bpe_reports[-1]["training_seconds"]
        ),
        "logsnrcat_training_seconds": float(
            logsnrcat_reports[-1]["training_seconds"]
        ),
        "bpe_granularities": bpe_reports[-1]["granularities"],
        "bpe_metrics": bpe_reports[-1][
            "image_statistics_by_payload_bytes"
        ],
        "bpe_coefficient_metrics": bpe_reports[-1][
            "coefficient_reconstruction_by_payload_bytes"
        ],
        "logsnrcat_metrics": logsnrcat_reports[-1][
            "image_statistics_by_payload_bytes"
        ],
        "logsnrcat_coefficient_metrics": logsnrcat_reports[-1][
            "coefficient_reconstruction_by_payload_bytes"
        ],
        "metric_figure": str(metric_figure),
        "render_figure": str(render_figure),
        "training_figure": str(training_figure),
        "bpe_training_records": training_records,
    }
    path = output / "comparison.json"
    path.write_text(json.dumps(final, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
