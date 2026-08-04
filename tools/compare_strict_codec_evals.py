"""Compare strict codec reports without promoting MSE/SSIM to headline metrics."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codec.eval_figures import write_trajectory_montage                 # noqa: E402


_RATE_AXES = (
    ("image_statistics_by_budget", "budget"),
    ("image_statistics_by_payload_bytes", "payload_bytes"),
    (
        "image_statistics_by_complete_content_scales",
        "complete_content_scales",
    ),
    (
        "image_statistics_by_continuous_latent_positions",
        "continuous_latent_positions",
    ),
)


def _statistics(report: dict) -> tuple[dict, int | None, str | None]:
    if "image_statistics" in report:
        return report["image_statistics"], None, None
    for field, evidence_field in _RATE_AXES:
        values = report.get(field)
        if values:
            rate = max(int(value) for value in values)
            return values[str(rate)], rate, evidence_field
    raise ValueError("strict report has no recognized image-statistics rate axis")


def _evidence(
    report: dict,
    rate: int | None,
    evidence_field: str | None,
) -> dict:
    evidence = report["strict_image_evaluation"]["evidence"]
    if rate is None:
        return evidence[0]
    return next(
        item
        for item in evidence
        if item["view"] == 0 and item["rate"] == rate
    )


def _plot(destination: Path, rows: list[dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "comparison plots require `uv sync --extra viz`"
        ) from error

    labels = [row["label"] for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    lower = (
        ("color_histogram_w1", "histogram W1"),
        ("sdf_svg_transport_distance", "SDF/SVG transport"),
        ("boundary_sdf_svg_transport_distance", "boundary transport"),
        ("texture_sdf_svg_transport_distance", "texture transport"),
        (
            "texture_envelope_sdf_svg_transport_distance",
            "texture-envelope transport",
        ),
        (
            "texture_region_sdf_svg_transport_distance",
            "texture-region transport",
        ),
        (
            "texture_partition_sdf_svg_transport_distance",
            "texture-partition transport",
        ),
        (
            "texture_structure_sdf_svg_transport_distance",
            "texture-structure transport",
        ),
        ("sdf_svg_contour_transport", "contour transport"),
        ("sdf_svg_volume_transport", "volume transport"),
    )
    higher = (
        ("color_histogram_conditioning", "hist conditioning"),
        ("chroma_target_mass_recalled", "chroma recalled"),
        ("spatial_correlation", "spatial correlation"),
        ("color_histogram_recovery_fraction", "colour recovery"),
        ("sdf_svg_recovery_fraction", "geometry recovery"),
        ("boundary_sdf_svg_recovery_fraction", "boundary recovery"),
        ("texture_sdf_svg_recovery_fraction", "texture recovery"),
        (
            "texture_envelope_sdf_svg_recovery_fraction",
            "texture-envelope recovery",
        ),
        (
            "texture_region_sdf_svg_recovery_fraction",
            "texture-region recovery",
        ),
        (
            "texture_partition_sdf_svg_recovery_fraction",
            "texture-partition recovery",
        ),
        (
            "texture_structure_sdf_svg_recovery_fraction",
            "texture-structure recovery",
        ),
    )
    lower = tuple(
        item
        for item in lower
        if all(item[0] in row["metrics"] for row in rows)
    )
    higher = tuple(
        item
        for item in higher
        if all(item[0] in row["metrics"] for row in rows)
    )
    width = 0.8 / len(lower)
    positions = list(range(len(rows)))
    for index, (metric, label) in enumerate(lower):
        axes[0].bar(
            [position - 0.4 + width * (index + 0.5) for position in positions],
            [row["metrics"][metric] for row in rows],
            width=width,
            label=label,
        )
    axes[0].set_title("distribution/geometry distances — lower is better")
    axes[0].set_xticks(positions, labels, rotation=20, ha="right")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    width = 0.8 / len(higher)
    for index, (metric, label) in enumerate(higher):
        axes[1].bar(
            [position - 0.4 + width * (index + 0.5) for position in positions],
            [row["metrics"][metric] for row in rows],
            width=width,
            label=label,
        )
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_title("conditional recovery — higher is better")
    axes[1].set_xticks(positions, labels, rotation=20, ha="right")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)
    figure.savefig(destination.with_suffix(".png"), dpi=160)
    figure.savefig(destination.with_suffix(".svg"))
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        action="append",
        required=True,
        metavar="[LABEL=]REPORT",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if len(args.report) < 2:
        raise ValueError("strict comparison requires at least two reports")

    rows = []
    montage = []
    for value in args.report:
        explicit_label, separator, path_value = value.partition("=")
        path = Path(path_value if separator else value).resolve()
        report = json.loads(path.read_text())
        statistics, rate, evidence_field = _statistics(report)
        label = (
            explicit_label
            if separator
            else f"{path.parent.parent.name}/{path.parent.name}"
        )
        rows.append(
            {
                "label": label,
                "report": str(path),
                "rate": rate,
                "rate_axis": evidence_field,
                "metrics": {
                    name: statistics[name]
                    for name in (
                        "color_histogram_w1",
                        "color_histogram_conditioning",
                        "color_histogram_recovery_fraction",
                        "sdf_svg_transport_distance",
                        "sdf_svg_contour_transport",
                        "sdf_svg_volume_transport",
                        "sdf_svg_recovery_fraction",
                        "boundary_sdf_svg_transport_distance",
                        "boundary_sdf_svg_recovery_fraction",
                        "texture_sdf_svg_transport_distance",
                        "texture_sdf_svg_recovery_fraction",
                        "texture_envelope_sdf_svg_transport_distance",
                        "texture_envelope_sdf_svg_recovery_fraction",
                        "texture_region_sdf_svg_transport_distance",
                        "texture_region_sdf_svg_recovery_fraction",
                        "texture_partition_sdf_svg_transport_distance",
                        "texture_partition_sdf_svg_recovery_fraction",
                        "texture_structure_sdf_svg_transport_distance",
                        "texture_structure_sdf_svg_recovery_fraction",
                        "chroma_target_mass_recalled",
                        "spatial_correlation",
                    )
                    if name in statistics
                },
            }
        )
        item = _evidence(report, rate, evidence_field)
        montage.append(
            (
                (
                    f"{label}\n"
                    f"hist {statistics['color_histogram_w1']:.3f}\n"
                    f"SDF/SVG {statistics['sdf_svg_transport_distance']:.3f}"
                ),
                path.parent / item["evidence_png"],
            )
        )

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    comparison = {
        "reports": rows,
        "figures": {
            "rendered_evidence": "rendered_evidence.png",
            "strict_metrics_png": "strict_metrics.png",
            "strict_metrics_svg": "strict_metrics.svg",
        },
    }
    (output / "comparison.json").write_text(
        json.dumps(comparison, indent=1) + "\n"
    )
    write_trajectory_montage(output / "rendered_evidence.png", montage)
    _plot(output / "strict_metrics", rows)
    print(json.dumps(comparison, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
