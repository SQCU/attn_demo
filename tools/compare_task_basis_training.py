"""Summarize actual optimizer telemetry, keeping startup separate from cadence."""

import argparse
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.artifact_publication import write_json_atomic
from src.literal_json import literal_json_loads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    observations = []
    for path in args.telemetry:
        rows = [literal_json_loads(line) for line in path.read_text().splitlines() if line]
        intervals = [
            {"seconds": after["training_seconds"] - before["training_seconds"],
             "documents": after["presented_documents"] - before["presented_documents"]}
            for before, after in zip(rows, rows[1:])
        ]
        elapsed = sum(item["seconds"] for item in intervals)
        documents = sum(item["documents"] for item in intervals)
        observations.append({
            "name": path.parent.name, "telemetry": str(path),
            "updates": len(rows), "first_update_seconds": rows[0]["training_seconds"],
            "first_update_loss": rows[0]["loss"],
            "warm_intervals": intervals,
            "warm_mean_seconds": statistics.mean(item["seconds"] for item in intervals),
            "warm_documents_per_second": documents / elapsed,
        })
    matched_count = min(len(item["warm_intervals"]) for item in observations)
    baseline = observations[0]
    for item in observations:
        matched = item["warm_intervals"][:matched_count]
        item["matched_warm_mean_seconds"] = statistics.mean(row["seconds"] for row in matched)
        item["matched_warm_documents_per_second"] = (
            sum(row["documents"] for row in matched) / sum(row["seconds"] for row in matched)
        )
        item["warm_throughput_ratio_to_baseline"] = (
            item["warm_documents_per_second"] / baseline["warm_documents_per_second"]
        )
        item["first_loss_relative_difference_to_baseline"] = (
            abs(item["first_update_loss"] - baseline["first_update_loss"])
            / abs(baseline["first_update_loss"])
        )
    args.output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output / "comparison.json", {
        "scope": "actual optimizer telemetry; first update separated; warm intervals include checkpoint work",
        "limitations": "short runs, no confidence interval; wallclock learning rates prevent later-step numerical equivalence claims",
        "matched_warm_update_count": matched_count,
        "runs": observations,
    }, indent=2)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    names = [item["name"].removeprefix("text_iteration_").removesuffix("_20260914") for item in observations]
    for axis, field, title in zip(axes, ("first_update_seconds", "matched_warm_mean_seconds"),
                                  ("First optimizer update (seconds)", f"First {matched_count} warm updates: mean seconds")):
        bars = axis.bar(names, [item[field] for item in observations])
        axis.bar_label(bars, fmt="%.2f")
        axis.set_title(title)
        axis.set_ylim(0, max(item[field] for item in observations) * 1.2)
    fig.suptitle("Full 640-document optimizer updates, H200, CPU call profiling enabled")
    fig.savefig(args.output / "iteration_seconds.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
