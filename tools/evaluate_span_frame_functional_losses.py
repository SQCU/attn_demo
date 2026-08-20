"""Evaluate the functional losses on packaged span-frame streams.

Demonstrates that every training functional is a well-defined number on
the packaged causal stream before any training exists: the coefficient
reconstruction functional per embedding-table class (with the Parseval
identity tying coefficient-domain loss to signal-domain error), and the
continuous epsilon/ZTC field objective evaluated from the published
exact tau targets and successor labels, reported for an uninformative
baseline predictor (per-frame mean tau, unit precision) and for the
oracle field at unit precision (the calibration floor).
"""

from argparse import ArgumentParser
import importlib.util
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name: str, relative: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


span_frame_types = _load("span_frame_types", "src/data/span_frame_types.py")
tables = _load("span_pack_tables", "src/data/span_pack_tables.py")
field_targets_module = _load(
    "span_frame_field_targets",
    "src/data/span_frame_field_targets.py",
)
export_module = _load("span_frame_export", "src/data/span_frame_export.py")
packets_module = _load(
    "span_frame_model_packets",
    "src/data/span_frame_model_packets.py",
)
runner = _load(
    "run_span_frame_packaged_autoembed",
    "tools/run_span_frame_packaged_autoembed.py",
)

# SEARCHED: the nine historical log-epsilon anchors.
LOG_EPSILONS = [
    math.log(value)
    for value in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
]


def field_bce(log_tau: torch.Tensor, predicted: torch.Tensor) -> float:
    """Mean BCE over cells and anchors at unit precision."""

    total = 0.0
    for u in LOG_EPSILONS:
        labels = (log_tau > u).to(torch.float64)
        logits = predicted - u
        total += float(
            torch.nn.functional.binary_cross_entropy_with_logits(
                logits,
                labels,
            ).item()
        )
    return total / len(LOG_EPSILONS)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=72)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--latent-dim", type=int, default=512)
    arguments = parser.parse_args()
    composites = runner.sandwich_composites(arguments.latent_dim, 0)
    report: dict = {}

    for epsilon in (0.0, 0.03):
        frames, audio, pack, routed, packets, _ = runner.build_pipeline(
            arguments.frames,
            arguments.size,
            epsilon,
        )
        payloads = runner.replaced_payloads(routed, composites, False)
        reconstruction = {}
        coefficient_sse = 0.0
        for class_id, nonsense in payloads.items():
            gt = routed[class_id].rows
            if gt.shape[0] == 0:
                continue
            sse = float(((nonsense - gt) ** 2).sum().item())
            coefficient_sse += sse
            reconstruction[str(class_id)] = {
                "rows": int(gt.shape[0]),
                "mse": sse / gt.numel(),
            }
        entry = {"reconstruction_per_class": reconstruction}

        if epsilon == 0.0:
            nonsense_frames = packets_module.reassemble_pack(
                pack,
                routed,
                payloads,
            )
            gt_docs = runner.documents_from_frames(pack, pack.span_frames)
            nonsense_docs = runner.documents_from_frames(
                pack,
                nonsense_frames,
            )
            pixel_sse = 0.0
            for gt_doc, nonsense_doc in zip(gt_docs, nonsense_docs):
                gt_export = export_module.export_document(gt_doc)
                nonsense_export = export_module.export_document(nonsense_doc)
                for key in ("video", "audio"):
                    for (_, gt_out), (_, bad_out) in zip(
                        sorted(gt_export[key]),
                        sorted(nonsense_export[key]),
                    ):
                        if key == "video":
                            for gt_frame, bad_frame in zip(gt_out, bad_out):
                                pixel_sse += float(
                                    ((bad_frame - gt_frame) ** 2)
                                    .sum()
                                    .item()
                                )
                        else:
                            pixel_sse += float(
                                ((bad_out - gt_out) ** 2).sum().item()
                            )
            entry["parseval_identity"] = {
                "coefficient_sse": coefficient_sse,
                "signal_sse": pixel_sse,
                "relative_gap": abs(coefficient_sse - pixel_sse)
                / max(coefficient_sse, 1e-30),
            }

        modal_tau: dict[int, list] = {}
        supervised_cells = 0
        successor_rows = 0
        positive = 0
        slots = 0
        bound_violations = 0
        baseline = {}
        oracle = {}
        for frame in pack.span_frames:
            targets = field_targets_module.field_targets(frame)
            if targets.log_tau.shape[0] == 0:
                continue
            modality = int(
                frame.header[span_frame_types.HEADER_MODALITY].item()
            )
            modal_tau.setdefault(modality, []).append(targets.log_tau)
            supervised_cells += targets.log_tau.shape[0]
            successor_rows += targets.successor_labels.shape[0]
            positive += int(targets.successor_labels.sum().item())
            slots += targets.successor_labels.numel()
            if targets.successor_labels.shape[0] > targets.log_tau.shape[0]:
                bound_violations += 1
        for modality, taus in modal_tau.items():
            log_tau = torch.cat(taus)
            finite = bool(torch.isfinite(log_tau).all().item())
            mean = log_tau.mean()
            baseline[str(modality)] = field_bce(
                log_tau,
                torch.full_like(log_tau, float(mean)),
            )
            oracle[str(modality)] = field_bce(log_tau, log_tau)
            entry.setdefault("tau", {})[str(modality)] = {
                "cells": int(log_tau.shape[0]),
                "finite": finite,
                "min": float(log_tau.min()),
                "mean": float(mean),
                "max": float(log_tau.max()),
            }
        entry["field_supervision"] = {
            "supervised_cells": supervised_cells,
            "successor_label_rows": successor_rows,
            "successor_positive_rate": positive / max(slots, 1),
            "successor_bound_violations": bound_violations,
            "baseline_field_bce_per_modality": baseline,
            "oracle_unit_precision_bce_per_modality": oracle,
        }
        report[f"epsilon_{epsilon}"] = entry

    print(json.dumps(report, indent=2))
    out = ROOT / "figures" / "training_evidence" / "span_frame_losses"
    out.mkdir(parents=True, exist_ok=True)
    (out / "receipt.json").write_text(json.dumps(report, indent=2))
    print(f"receipt: {out}")


if __name__ == "__main__":
    main()
