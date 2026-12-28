"""Compare task-basis training telemetry or isowallclock evaluation artifacts."""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.artifact_publication import bytes_sha256, write_json_atomic
from src.literal_json import literal_json_loads


def _matplotlib_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def compare_training(telemetry: list[Path], output: Path) -> None:
    """Summarize actual optimizer telemetry, keeping startup separate from cadence."""

    observations = []
    for path in telemetry:
        rows = [literal_json_loads(line) for line in path.read_text().splitlines() if line]
        intervals = [
            {
                "seconds": after["training_seconds"] - before["training_seconds"],
                "documents": after["presented_documents"] - before["presented_documents"],
            }
            for before, after in zip(rows, rows[1:])
        ]
        elapsed = sum(item["seconds"] for item in intervals)
        documents = sum(item["documents"] for item in intervals)
        observations.append({
            "name": path.parent.name,
            "telemetry": str(path),
            "updates": len(rows),
            "first_update_seconds": rows[0]["training_seconds"],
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
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        output / "comparison.json",
        {
            "scope": "actual optimizer telemetry; first update separated; warm intervals include checkpoint work",
            "limitations": "short runs, no confidence interval; wallclock learning rates prevent later-step numerical equivalence claims",
            "matched_warm_update_count": matched_count,
            "runs": observations,
        },
        indent=2,
    )
    plt = _matplotlib_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    names = [item["name"].removeprefix("text_iteration_").removesuffix("_20260914") for item in observations]
    for axis, field, title in zip(
        axes,
        ("first_update_seconds", "matched_warm_mean_seconds"),
        ("First optimizer update (seconds)", f"First {matched_count} warm updates: mean seconds"),
    ):
        bars = axis.bar(names, [item[field] for item in observations])
        axis.bar_label(bars, fmt="%.2f")
        axis.set_title(title)
        axis.set_ylim(0, max(item[field] for item in observations) * 1.2)
    fig.suptitle("Full 640-document optimizer updates, H200, CPU call profiling enabled")
    fig.savefig(output / "iteration_seconds.png", dpi=160)
    plt.close(fig)


def moments(values):
    finite = [float(value) for value in values if value is not None]
    return {
        "count": len(finite),
        "mean": statistics.mean(finite) if finite else None,
        "variance": statistics.pvariance(finite) if finite else None,
    }


def pixels(root: Path, name: str):
    from PIL import Image
    import torch

    with Image.open(root / name) as image:
        rgb = image.convert("RGB")
        buf = bytearray(rgb.tobytes())
        return torch.frombuffer(buf, dtype=torch.uint8).reshape(rgb.height, rgb.width, 3).to(torch.float64) / 255.0


def structural_metrics(target, reconstruction):
    import torch
    from codec.metrics import (
        _gradient_cosine_error,
        _spatial_correlation_error,
    )

    luminance = torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float64)
    gray_target = (target @ luminance).unsqueeze(-1)
    gray_output = (reconstruction @ luminance).unsqueeze(-1)
    return {
        "grayscale_correlation": 1.0 - float(_spatial_correlation_error(gray_target, gray_output)),
        "signed_edge_cosine": 1.0 - float(_gradient_cosine_error(gray_target, gray_output)),
        "rgb_raster_mse": float((target - reconstruction).square().mean()),
        "reconstruction_grayscale_variance": float(gray_output.var(correction=0)),
        "target_pixels_sha256": bytes_sha256(
            ctypes.string_at(target.data_ptr(), target.numel() * target.element_size())
        ),
    }


def compare_isowallclock(roots: dict[str, Path], output: Path) -> None:
    """Compare retained coefficient error, terminal OCR and signed image structure."""

    reference_arm = next(iter(roots))
    reports = {
        arm: {
            stage: literal_json_loads(
                (root / f"figures/training_evidence/text_isowallclock_{arm}_20260914/haar_tinystories/{stage}/eval.json").read_text()
            )
            for stage in ("initial", "budget")
        }
        for arm, root in roots.items()
    }
    initial_ocr = reports[reference_arm]["initial"]["outputs"][0]["artifacts"][0]["terminal_text_metrics"]["documents"]
    cohort = {
        row["source_identity"]
        for row in initial_ocr
        if row["target_text"] and row["target_return_code"] == 0 and not row["target_timed_out"]
    }
    observations, images = [], {}
    for arm, stages in reports.items():
        for stage, report in stages.items():
            member = report["outputs"][0]
            artifacts = member["artifacts"][0]
            ocr = {row["source_identity"]: row for row in artifacts["terminal_text_metrics"]["documents"]}
            documents = []
            for representative in artifacts["representatives"]:
                identity = representative["source_identity"]
                pair = representative["source_form_images"]
                target, reconstruction = pixels(roots[arm], pair["target"]), pixels(roots[arm], pair["reconstruction"])
                images[arm, stage, identity] = (target, reconstruction)
                documents.append({"source_identity": identity, **ocr[identity], **structural_metrics(target, reconstruction)})
            for document in documents:
                identity = document["source_identity"]
                target, reconstruction = images[arm, stage, identity]
                mismatched = [
                    structural_metrics(images[arm, stage, other["source_identity"]][0], reconstruction)
                    for other in documents
                    if other["source_identity"] != identity and images[arm, stage, other["source_identity"]][0].shape == target.shape
                ]
                for key in ("grayscale_correlation", "signed_edge_cosine"):
                    mismatch = moments(row[key] for row in mismatched)["mean"]
                    document[f"mismatched_{key}"] = mismatch
                    document[f"paired_gain_{key}"] = document[key] - mismatch if mismatch is not None else None
            eligible = [row for row in documents if row["source_identity"] in cohort]
            distances = [row["character_edit_distance"] for row in eligible]
            normalized = [row["character_edit_distance"] / max(len(row["target_text"]), len(row["reconstruction_text"]), 1) for row in eligible]
            coefficients = member["task_relation"]["tables"][0]["columns"]["total_coefficient_mse"]
            observations.append({
                "arm": arm,
                "stage": stage,
                **report["training_state"],
                "coefficient_mse": moments(coefficients),
                "ocr_normalized_edit_distance": moments(normalized),
                "ocr_character_error_rate": sum(distances) / sum(len(row["target_text"]) for row in eligible) if eligible else None,
                "ocr_exact_matches": sum(distance == 0 for distance in distances),
                "ocr_nonempty_outputs": sum(bool(row["reconstruction_text"]) for row in eligible),
                "ocr_runtime_failures": sum(row["reconstruction_return_code"] != 0 or row["reconstruction_timed_out"] for row in eligible),
                "structure": {
                    key: moments(row[key] for row in documents)
                    for key in (
                        "grayscale_correlation",
                        "signed_edge_cosine",
                        "rgb_raster_mse",
                        "paired_gain_grayscale_correlation",
                        "paired_gain_signed_edge_cosine",
                    )
                },
                "documents": documents,
            })
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        output / "comparison.json",
        {
            "budget_seconds": 600,
            "cohort_source_identities": sorted(cohort),
            "observations": observations,
            "structure_domain": "error and correlation after source RGB synthesis; fixed luminance coefficients; codec.image_source_form_metrics spatial correlation and gradient cosine",
            "mismatched_control": "Every different-identity target with matching native raster geometry; no rescaling. Positive paired gain measures input-specific alignment beyond a shared spatial pattern.",
            "scope": "single-source diagnostic; initialization and last completed update within 600 seconds; no statistical replication",
        },
        indent=2,
    )
    plt = _matplotlib_pyplot()
    identities = [row["source_identity"] for row in observations[0]["documents"]]
    final = {row["arm"]: {doc["source_identity"]: doc for doc in row["documents"]} for row in observations if row["stage"] == "budget"}
    figure, axes = plt.subplots(len(identities), len(roots) + 1, figsize=(4 * (len(roots) + 1), 2.1 * len(identities)), squeeze=False, constrained_layout=True)
    for row_axes, identity in zip(axes, identities):
        panes = [("target", images[reference_arm, "budget", identity][0], final[reference_arm][identity]["target_text"])]
        panes += [(arm, images[arm, "budget", identity][1], final[arm][identity]["reconstruction_text"]) for arm in roots]
        for axis, (label, image, text) in zip(row_axes, panes):
            axis.imshow(image.tolist(), interpolation="nearest")
            axis.set_title(f"{label} · ID {identity} · OCR {text!r}", fontsize=9)
            axis.axis("off")
    figure.suptitle("Text autoencoding: last completed optimizer update within 600 seconds")
    figure.savefig(output / "paired_reconstructions.png", dpi=140)
    plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for arm in roots:
        points = [row for row in observations if row["arm"] == arm]
        seconds = [row["training_seconds"] for row in points]
        for axis, values in zip(
            axes,
            (
                [row["coefficient_mse"]["mean"] for row in points],
                [row["ocr_normalized_edit_distance"]["mean"] for row in points],
                [row["structure"]["signed_edge_cosine"]["mean"] for row in points],
            ),
        ):
            axis.plot(seconds, values, "o-", label=arm)
    for axis, label in zip(axes, ("Coefficient MSE", "OCR normalized edit distance", "Signed edge cosine after synthesis")):
        axis.set(xlabel="Completed-update wallclock (s)", ylabel=label)
        axis.axvline(600, color="gray", linestyle="--")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.savefig(output / "comparison.png", dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    training_parser = subparsers.add_parser(
        "training",
        help="Summarize actual optimizer telemetry, keeping startup separate from cadence.",
    )
    training_parser.add_argument("--telemetry", type=Path, nargs="+", required=True)
    training_parser.add_argument("--output", type=Path, required=True)

    isowallclock_parser = subparsers.add_parser(
        "isowallclock",
        help="Compare retained coefficient error, terminal OCR and signed image structure.",
    )
    isowallclock_parser.add_argument(
        "--arm",
        required=True,
        action="append",
        nargs=2,
        metavar=("NAME", "ROOT"),
        help="Ordered run name and artifact root; first defines the fixed cohort",
    )
    isowallclock_parser.add_argument("--output", type=Path, required=True)

    arguments = parser.parse_args()
    match arguments.mode:
        case "training":
            compare_training(arguments.telemetry, arguments.output)
        case "isowallclock":
            compare_isowallclock({name: Path(root) for name, root in arguments.arm}, arguments.output)


match __name__:
    case "__main__":
        main()
    case _:
        pass
