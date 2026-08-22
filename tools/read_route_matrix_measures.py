"""Report and render the route matrix's mandated measures.

Prints the all-mode table (spatial correlation, color-histogram W1,
coefficient MSE, row ratio; mean +/- std over draws), surfaces training
loss mean/variance from telemetry, and renders: per-mode measure bars,
quality-vs-retained-rows and histogram-error-vs-retained-rows scatters
from the matrix's rate_information_loss triples.
"""

from argparse import ArgumentParser
from pathlib import Path
import json
import statistics
import sys


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path, default=None)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    matrix = json.load(open(arguments.matrix))
    modes = list(matrix["route_distribution"].keys())

    print("mode | corr mean+/-std | hist_w1 mean+/-std | coeff_mse mean+/-std | row_ratio mean+/-std")
    table = {}
    for mode in modes:
        summary = matrix["measure_distribution"].get(mode, {})
        routing = matrix["route_distribution"][mode][
            "decoded_to_target_row_ratio"
        ]
        def cell(name):
            entry = summary.get(name, {})
            mean = entry.get("mean")
            std = entry.get("standard_deviation")
            if mean is None:
                return "-"
            return f"{mean:.4f}+/-{(std or 0.0):.4f}"
        table[mode] = {
            "corr": cell("spatial_correlation"),
            "hist": cell("color_histogram_w1"),
            "mse": cell("coefficient_mse"),
            "ratio": (
                f"{routing.get('mean'):.4f}+/-"
                f"{(routing.get('standard_deviation') or 0.0):.4f}"
            ),
        }
        print(
            f"{mode} | {table[mode]['corr']} | {table[mode]['hist']} | "
            f"{table[mode]['mse']} | {table[mode]['ratio']}"
        )

    if arguments.telemetry and arguments.telemetry.exists():
        rows = [
            json.loads(line)
            for line in open(arguments.telemetry)
            if line.strip()
        ]
        for key in ("total_loss", "loss", "coefficient_loss"):
            observations = [
                float(row[key]) for row in rows
                if isinstance(row.get(key), (int, float))
            ]
            if len(observations) > 1:
                tail = observations[max(0, len(observations) - 50):]
                print(
                    f"telemetry {key}: mean={statistics.fmean(observations):.5f} "
                    f"variance={statistics.pvariance(observations):.6f} "
                    f"tail50_mean={statistics.fmean(tail):.5f} "
                    f"tail50_variance={statistics.pvariance(tail):.6f}"
                )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)
    colors = {
        "ground_truth": "#444", "a_only": "#2a6",
        "b_only": "#a52", "public": "#26a",
    }
    triples = matrix.get("rate_information_loss", {})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for mode, rows in triples.items():
        color = colors.get(mode, "#888")
        xs = [row["decoded_rows"] for row in rows if row.get("decoded_rows")]
        corr = [
            row["spatial_correlation"] for row in rows
            if row.get("decoded_rows")
        ]
        hist = [
            row["color_histogram_w1"] for row in rows
            if row.get("decoded_rows")
        ]
        if xs and any(value is not None for value in corr):
            axes[0].scatter(xs, corr, label=mode, color=color, alpha=0.75)
        if xs and any(value is not None for value in hist):
            axes[1].scatter(xs, hist, label=mode, color=color, alpha=0.75)
    axes[0].set_xlabel("decoded rows"); axes[0].set_ylabel("spatial correlation")
    axes[0].set_title("Rate-information-loss: quality vs retained rows")
    axes[1].set_xlabel("decoded rows"); axes[1].set_ylabel("color histogram W1")
    axes[1].set_title("Color-histogram error vs retained rows")
    for axis in axes:
        axis.grid(alpha=0.3); axis.legend()
    fig.tight_layout()
    figure_path = out / "rate_information_loss.png"
    fig.savefig(figure_path, dpi=110); plt.close(fig)
    print(f"figure: {figure_path}")

    fig, axis = plt.subplots(figsize=(9, 4))
    names = ["spatial_correlation", "color_histogram_w1"]
    width = 0.35
    for offset, name in enumerate(names):
        means, stds = [], []
        for mode in modes:
            entry = matrix["measure_distribution"][mode].get(name, {})
            means.append(entry.get("mean") or 0.0)
            stds.append(entry.get("standard_deviation") or 0.0)
        positions = [
            index + (offset - 0.5) * width for index in range(len(modes))
        ]
        axis.bar(positions, means, width, yerr=stds, capsize=3, label=name)
    axis.set_xticks(range(len(modes))); axis.set_xticklabels(modes)
    axis.set_title("Mandated measures by route mode (mean +/- std over draws)")
    axis.grid(alpha=0.3, axis="y"); axis.legend()
    fig.tight_layout()
    bars_path = out / "mandated_measures.png"
    fig.savefig(bars_path, dpi=110); plt.close(fig)
    print(f"figure: {bars_path}")


if __name__ == "__main__":
    main()
