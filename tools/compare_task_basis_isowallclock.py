"""Compare retained coefficient error, terminal OCR and signed image structure."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from src.artifact_publication import write_json_atomic
from src.literal_json import literal_json_loads


def moments(values):
    finite = [float(value) for value in values if value is not None]
    return {"count": len(finite), "mean": statistics.mean(finite) if finite else None,
            "variance": statistics.pvariance(finite) if finite else None}


def cosine(left, right):
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.vdot(left, right) / denominator) if denominator else None


def pixels(root, name):
    with Image.open(root / name) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0


def structural_metrics(target, reconstruction):
    gray_target = target @ np.array([.2126, .7152, .0722])
    gray_output = reconstruction @ np.array([.2126, .7152, .0722])
    target_edges = np.concatenate([value.ravel() for value in np.gradient(gray_target)])
    output_edges = np.concatenate([value.ravel() for value in np.gradient(gray_output)])
    return {
        "grayscale_correlation": cosine((gray_target-gray_target.mean()).ravel(),
                                         (gray_output-gray_output.mean()).ravel()),
        "signed_edge_cosine": cosine(target_edges, output_edges),
        "rgb_raster_mse": float(np.square(target-reconstruction).mean()),
        "reconstruction_grayscale_variance": float(gray_output.var()),
        "target_pixels_sha256": hashlib.sha256(target.tobytes()).hexdigest(),
    }


def compare(roots, output):
    reference_arm = next(iter(roots))
    reports = {}
    for arm, root in roots.items():
        directory = root / f"figures/training_evidence/text_isowallclock_{arm}_20260914"
        reports[arm] = {stage: literal_json_loads((directory/"haar_tinystories"/stage/"eval.json").read_text())
                        for stage in ("initial", "budget")}
    initial_ocr = reports[reference_arm]["initial"]["outputs"][0]["artifacts"][0]["terminal_text_metrics"]["documents"]
    cohort = {row["source_identity"] for row in initial_ocr
              if row["target_text"] and row["target_return_code"] == 0 and not row["target_timed_out"]}
    observations = []
    images = {}
    for arm, stages in reports.items():
        for stage, report in stages.items():
            member = report["outputs"][0]
            artifacts = member["artifacts"][0]
            ocr = {row["source_identity"]: row for row in artifacts["terminal_text_metrics"]["documents"]}
            documents = []
            for representative in artifacts["representatives"]:
                identity = representative["source_identity"]
                pair = representative["source_form_images"]
                target = pixels(roots[arm], pair["target"])
                reconstruction = pixels(roots[arm], pair["reconstruction"])
                images[arm, stage, identity] = (target, reconstruction)
                documents.append({"source_identity": identity, **ocr[identity],
                                  **structural_metrics(target, reconstruction)})
            for document in documents:
                identity = document["source_identity"]
                target, reconstruction = images[arm, stage, identity]
                mismatched = [structural_metrics(images[arm, stage, other["source_identity"]][0], reconstruction)
                              for other in documents if other["source_identity"] != identity
                              and images[arm, stage, other["source_identity"]][0].shape == target.shape]
                for key in ("grayscale_correlation", "signed_edge_cosine"):
                    mismatch = moments(row[key] for row in mismatched)["mean"]
                    document[f"mismatched_{key}"] = mismatch
                    document[f"paired_gain_{key}"] = (
                        document[key] - mismatch
                        if document[key] is not None and mismatch is not None else None
                    )
            eligible = [row for row in documents if row["source_identity"] in cohort]
            distances = [row["character_edit_distance"] for row in eligible]
            normalized = [row["character_edit_distance"] / max(len(row["target_text"]), len(row["reconstruction_text"]), 1) for row in eligible]
            coefficients = member["task_relation"]["tables"][0]["columns"]["total_coefficient_mse"]
            observations.append({"arm": arm, "stage": stage, **report["training_state"],
                "coefficient_mse": moments(coefficients), "ocr_normalized_edit_distance": moments(normalized),
                "ocr_character_error_rate": sum(distances)/sum(len(row["target_text"]) for row in eligible) if eligible else None,
                "ocr_exact_matches": sum(distance == 0 for distance in distances),
                "ocr_nonempty_outputs": sum(bool(row["reconstruction_text"]) for row in eligible),
                "ocr_runtime_failures": sum(row["reconstruction_return_code"] != 0 or row["reconstruction_timed_out"] for row in eligible),
                "structure": {key: moments(row[key] for row in documents) for key in
                              ("grayscale_correlation", "signed_edge_cosine", "rgb_raster_mse",
                               "paired_gain_grayscale_correlation", "paired_gain_signed_edge_cosine")},
                "documents": documents})
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output/"comparison.json", {"budget_seconds": 600,
        "cohort_source_identities": sorted(cohort), "observations": observations,
        "structure_domain": "error and correlation after source RGB synthesis; fixed luminance coefficients; signed central-difference edges",
        "mismatched_control": "Every different-identity target with matching native raster geometry; no rescaling. Positive paired gain measures input-specific alignment beyond a shared spatial pattern.",
        "scope": "single-source diagnostic; initialization and last completed update within 600 seconds; no statistical replication"}, indent=2)
    identities = [row["source_identity"] for row in observations[0]["documents"]]
    figure, axes = plt.subplots(len(identities), len(roots)+1, figsize=(4*(len(roots)+1), 2.1*len(identities)), squeeze=False, constrained_layout=True)
    final = {row["arm"]: {doc["source_identity"]: doc for doc in row["documents"]}
             for row in observations if row["stage"] == "budget"}
    for row_axes, identity in zip(axes, identities):
        panes = [("target", images[reference_arm, "budget", identity][0], final[reference_arm][identity]["target_text"])]
        panes += [(arm, images[arm, "budget", identity][1], final[arm][identity]["reconstruction_text"]) for arm in roots]
        for axis, (label, image, text) in zip(row_axes, panes):
            axis.imshow(image, interpolation="nearest")
            axis.set_title(f"{label} · ID {identity} · OCR {text!r}", fontsize=9)
            axis.axis("off")
    figure.suptitle("Text autoencoding: last completed optimizer update within 600 seconds")
    figure.savefig(output/"paired_reconstructions.png", dpi=140)
    plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for arm in roots:
        points = [row for row in observations if row["arm"] == arm]
        seconds = [row["training_seconds"] for row in points]
        for axis, values in zip(axes, ([row["coefficient_mse"]["mean"] for row in points],
             [row["ocr_normalized_edit_distance"]["mean"] for row in points],
             [row["structure"]["signed_edge_cosine"]["mean"] for row in points])):
            axis.plot(seconds, values, "o-", label=arm)
    for axis, label in zip(axes, ("Coefficient MSE", "OCR normalized edit distance", "Signed edge cosine after synthesis")):
        axis.set(xlabel="Completed-update wallclock (s)", ylabel=label)
        axis.axvline(600, color="gray", linestyle="--")
        axis.grid(alpha=.25)
        axis.legend()
    figure.savefig(output/"comparison.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, action="append", nargs=2,
                        metavar=("NAME", "ROOT"), help="Ordered run name and artifact root; first defines the fixed cohort")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    compare({name: Path(root) for name, root in args.arm}, args.output)
