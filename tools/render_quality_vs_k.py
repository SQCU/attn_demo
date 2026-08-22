"""Render quality-vs-pinned-budget curves for brick-layout comparisons."""

import json
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def collect(evidence_root: str, suffix_pattern: str):
    points = {}
    for path in sorted(glob.glob(
        f"{evidence_root}/final_{suffix_pattern}_b_only_draw_0*/eval.json"
    )):
        d = json.load(open(path))
        stats = d.get("image_statistics_by_complete_content_scales", {})
        deepest = max(stats.keys(), key=int)
        corr = float(stats[deepest]["spatial_correlation"])
        routing = d["routing"]
        rows = sum(
            sum(doc) for doc in routing["decoded_rows_by_document_and_scale"]
        ) / max(len(routing["decoded_rows_by_document_and_scale"]), 1)
        points.setdefault("corr", []).append(corr)
        points.setdefault("rows", []).append(rows)
    return points


def mean_std(values):
    n = len(values)
    if not n:
        return float("nan"), float("nan")
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / max(n - 1, 1)
    return mean, var ** 0.5


def main() -> None:
    output = sys.argv[1]
    layouts = {}
    for spec in sys.argv[2:]:
        label, evidence_root, prefix = spec.split(":", 2)
        layouts[label] = (evidence_root, prefix)
    ks = [16, 32, 64, 96, 128]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    table = {}
    for label, (root, prefix) in layouts.items():
        corr_means, corr_stds, row_means, row_stds = [], [], [], []
        for k in ks:
            points = collect(root, f"{prefix}{k}")
            cm, cs = mean_std(points.get("corr", []))
            rm, rs = mean_std(points.get("rows", []))
            corr_means.append(cm); corr_stds.append(cs)
            row_means.append(rm); row_stds.append(rs)
            table.setdefault(label, {})[k] = (
                cm, cs, rm, rs, len(points.get("corr", []))
            )
        axes[0].errorbar(ks, corr_means, yerr=corr_stds, marker="o",
                         capsize=4, label=label)
        axes[1].errorbar(ks, row_means, yerr=row_stds, marker="o",
                         capsize=4, label=label)
    axes[0].set_xlabel("pinned count budget k")
    axes[0].set_ylabel("spatial correlation (deepest complete scale)")
    axes[0].set_title("Quality vs rate point (b_only, 8 draws, mean±std)")
    axes[0].grid(alpha=0.3); axes[0].legend()
    axes[1].set_xlabel("pinned count budget k")
    axes[1].set_ylabel("realized decoded rows per document")
    axes[1].set_title("Realized rate and its variance")
    axes[1].grid(alpha=0.3); axes[1].legend()
    fig.tight_layout()
    fig.savefig(output, dpi=110)
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
