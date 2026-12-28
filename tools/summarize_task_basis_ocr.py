"""Plot retained terminal OCR edit distance against actual checkpoint seconds."""
from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from src.artifact_publication import write_json_atomic
from src.literal_json import literal_json_loads


def summarize(reports: list[Path], output: Path, budget_seconds: float) -> None:
    arrivals = [literal_json_loads(path.read_text()) for path in reports]
    artifacts = [report["outputs"][0]["artifacts"][0] for report in arrivals]
    observations = [artifact["terminal_text_metrics"]["documents"] for artifact in artifacts]
    # Eligibility depends only on successful nonempty input OCR at initialization.
    cohort = {
        document["source_identity"] for document in observations[0]
        if document["target_text"] and document["target_return_code"] == 0
        and not document["target_timed_out"]
    }
    trajectory = []
    for report, documents in zip(arrivals, observations):
        eligible = [document for document in documents if document["source_identity"] in cohort]
        distances = [document["character_edit_distance"] for document in eligible]
        normalized = [distance / max(len(document["target_text"]), len(document["reconstruction_text"]), 1)
                      for document, distance in zip(eligible, distances)]
        coefficient_values = report["outputs"][0]["task_relation"]["tables"][0]["columns"]["total_coefficient_mse"]
        trajectory.append(report["training_state"] | {
            "ocr_documents": len(documents), "readable_input_documents": len(eligible),
            "ocr_failures": sum(document["reconstruction_return_code"] != 0 or document["reconstruction_timed_out"] for document in eligible),
            "normalized_edit_distance": statistics.mean(normalized) if normalized else None,
            "character_error_rate": sum(distances) / sum(len(document["target_text"]) for document in eligible) if eligible else None,
            "exact_string_matches": sum(distance == 0 for distance in distances),
            "mean_coefficient_mse": statistics.mean(coefficient_values),
        })
    budget_index = max(index for index, point in enumerate(trajectory)
                       if point["training_seconds"] <= budget_seconds)
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output / "ocr_wallclock.json", {
        "comparison": "error after synthesis and OCR",
        "cohort_source_identities": sorted(cohort),
        "reports": [str(path.relative_to(ROOT)) for path in reports],
        "trajectory": trajectory,
        "budget_seconds": budget_seconds,
        "last_completed_checkpoint_within_budget": trajectory[budget_index],
    }, indent=2)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    seconds = [point["training_seconds"] for point in trajectory]
    axes[0].plot(seconds, [point["normalized_edit_distance"] for point in trajectory], "o-")
    axes[0].set(ylabel="Normalized OCR Levenshtein distance", ylim=(-.03, 1.03))
    axes[1].plot(seconds, [point["mean_coefficient_mse"] for point in trajectory], "o-")
    axes[1].set(ylabel="Mean complete-target coefficient MSE")
    for axis in axes:
        axis.set_xlabel("Actual training wallclock (seconds)")
        axis.grid(alpha=.25)
        axis.axvline(budget_seconds, color="gray", linestyle="--", linewidth=1)
    figure.suptitle(f"Full-backbone autoencoding · {len(cohort)} readable input pages")
    figure.savefig(output / "ocr_wallclock.png", dpi=160)
    plt.close(figure)
    by_identity = {document["source_identity"]: document for document in observations[budget_index]}
    representatives = artifacts[budget_index]["representatives"]
    figure, axes = plt.subplots(len(representatives), 2, figsize=(9, 2 * len(representatives)), squeeze=False, constrained_layout=True)
    for row, representative in zip(axes, representatives):
        document = by_identity[representative["source_identity"]]
        for axis, kind, text_key in zip(row, ("target", "reconstruction"), ("target_text", "reconstruction_text")):
            with Image.open(ROOT / representative["source_form_images"][kind]) as image:
                axis.imshow(image, interpolation="nearest")
            axis.set_title(f"{kind} · ID {document['source_identity']}\nOCR: {document[text_key]!r}", fontsize=9)
            axis.axis("off")
    figure.suptitle(f"Latest completed checkpoint within {budget_seconds:g} seconds\n"
                    f"Model state at {seconds[budget_index]:.2f} seconds")
    figure.savefig(output / "ocr_pages.png", dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--budget-seconds", required=True, type=float)
    args = parser.parse_args()
    summarize([path.resolve() for path in args.reports], args.output, args.budget_seconds)
