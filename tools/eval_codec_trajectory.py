"""Evaluate and render a codec across multiple optimization checkpoints."""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codec.eval_figures import write_trajectory_montage                 # noqa: E402


def _checkpoint_paths(explicit: list[str], patterns: list[str]) -> list[Path]:
    paths = [Path(value) for value in explicit]
    for pattern in patterns:
        paths.extend(Path(value) for value in glob.glob(pattern))
    unique = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            if not resolved.is_file():
                raise FileNotFoundError(resolved)
            unique.append(resolved)
            seen.add(resolved)
    metadata = []
    for path in unique:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        metadata.append(
            (
                int(checkpoint.get("steps", -1)),
                float(checkpoint.get("seconds", -1.0)),
                path,
            )
        )
    metadata.sort()
    return [path for _, _, path in metadata]


def _plot_trajectory(destination: Path, records: list[dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "trajectory plots require `uv sync --extra viz`"
        ) from error

    seconds = [record["training_seconds"] for record in records]
    if len(set(seconds)) == 1:
        horizontal = [record["steps"] for record in records]
        horizontal_label = "optimization step"
    else:
        horizontal = seconds
        horizontal_label = "training wallclock seconds"

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    panels = (
        (
            axes[0, 0],
            (
                ("color_histogram_w1", "per-image histogram W1"),
                ("color_sliced_w1", "joint RGB sliced W1"),
                ("spatial_color_sliced_w1", "spatial colour sliced W1"),
            ),
            "colour transport (lower is better)",
        ),
        (
            axes[0, 1],
            (
                ("color_histogram_conditioning", "conditioning gain"),
                ("color_histogram_conditioning_cka", "histogram CKA"),
                (
                    "color_histogram_recovery_fraction",
                    "colour recovery vs mean",
                ),
                ("sdf_svg_recovery_fraction", "geometry recovery vs wrong image"),
            ),
            "conditional recovery fractions (higher is better)",
        ),
        (
            axes[1, 0],
            (
                ("sdf_svg_transport_distance", "combined"),
                ("sdf_svg_contour_transport", "vector contour"),
                ("sdf_svg_volume_transport", "filled volume"),
                ("sdf_svg_sdf_l1", "signed-distance L1"),
            ),
            "SDF→SVG transport (lower is better)",
        ),
        (
            axes[1, 1],
            (
                ("sdf_svg_contour_w1", "contour W1"),
                ("sdf_svg_perimeter_mismatch", "perimeter mismatch"),
                ("sdf_svg_volume_w1", "volume W1"),
                ("sdf_svg_area_mismatch", "area mismatch"),
            ),
            "geometry failure decomposition (lower is better)",
        ),
    )
    for axis, metrics, title in panels:
        for metric, label in metrics:
            axis.plot(
                horizontal,
                [record["metrics"][metric] for record in records],
                marker="o",
                linewidth=2,
                label=label,
            )
        axis.set_title(title)
        axis.set_xlabel(horizontal_label)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle(
        "Codec optimization trajectory — distribution and geometry evidence",
        fontsize=14,
    )
    figure.savefig(destination.with_suffix(".png"), dpi=160)
    figure.savefig(destination.with_suffix(".svg"))
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", action="append", default=[])
    parser.add_argument("--checkpoint-glob", action="append", default=[])
    parser.add_argument("--config", required=True)
    parser.add_argument("--scheme", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--views", type=int, default=256)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--renders", type=int, default=2)
    parser.add_argument("--defpoints", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=900)
    parser.add_argument("--sheet-pool-size", type=int, default=6)
    parser.add_argument("--histogram-bins", type=int, default=64)
    parser.add_argument("--geometry-views", type=int, default=64)
    parser.add_argument("--geometry-side", type=int, default=64)
    parser.add_argument("--geometry-directions", type=int, default=16)
    parser.add_argument(
        "--geometry-workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
    )
    args = parser.parse_args()
    if args.geometry_directions < 2:
        raise ValueError("--geometry-directions must be at least two")
    if args.sheet_pool_size < 1:
        raise ValueError("--sheet-pool-size must be positive")
    if args.histogram_bins < 2:
        raise ValueError("--histogram-bins must be at least two")
    if args.renders < 1:
        raise ValueError(
            "trajectory evaluation requires rendered colour/SDF/SVG "
            "evidence at every checkpoint"
        )

    checkpoints = _checkpoint_paths(
        args.checkpoint,
        args.checkpoint_glob,
    )
    if len(checkpoints) < 3:
        raise ValueError(
            "trajectory evaluation requires at least three distinct checkpoints"
        )

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    evaluator = Path(__file__).with_name("eval_codex_codecs.py")
    records = []
    montage_rows = []
    for order, checkpoint_path in enumerate(checkpoints):
        metadata = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if metadata.get("scheme") != args.scheme:
            raise ValueError(
                f"checkpoint {checkpoint_path} uses scheme "
                f"{metadata.get('scheme')!r}, expected {args.scheme!r}"
            )
        step = int(metadata["steps"])
        checkpoint_output = output / f"checkpoint_{order:02d}_step{step:08d}"
        command = [
            sys.executable,
            str(evaluator),
            "--ckpt",
            str(checkpoint_path),
            "--config",
            args.config,
            "--scheme",
            args.scheme,
            "--out",
            str(checkpoint_output),
            "--device",
            args.device,
            "--views",
            str(args.views),
            "--batch",
            str(args.batch),
            "--side",
            str(args.side),
            "--renders",
            str(args.renders),
            "--defpoints",
            str(args.defpoints),
            "--seed",
            str(args.seed),
            "--sheet-pool-size",
            str(args.sheet_pool_size),
            "--histogram-bins",
            str(args.histogram_bins),
            "--geometry-views",
            str(args.geometry_views),
            "--geometry-side",
            str(args.geometry_side),
            "--geometry-directions",
            str(args.geometry_directions),
            "--geometry-workers",
            str(args.geometry_workers),
        ]
        if args.height:
            command.extend(("--height", str(args.height)))
        if args.width:
            command.extend(("--width", str(args.width)))
        checkpoint_output.mkdir(parents=True, exist_ok=True)
        with (checkpoint_output / "eval.stdout").open("w") as log:
            subprocess.run(
                command,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        report_path = checkpoint_output / "eval.json"
        report = json.loads(report_path.read_text())
        budget = max(
            int(value)
            for value in report["image_statistics_by_budget"]
        )
        metrics = report["image_statistics_by_budget"][str(budget)]
        full_rate = report["tokens"]["rate_by_budget"][str(budget)]
        record = {
            "checkpoint": str(checkpoint_path),
            "report": str(report_path),
            "steps": int(report["steps"]),
            "images_seen": int(report["images_seen"]),
            "training_seconds": float(report["training_seconds"]),
            "full_budget": budget,
            "full_rate": full_rate,
            "metrics": {
                name: metrics[name]
                for name in (
                    "color_histogram_w1",
                    "color_sliced_w1",
                    "spatial_color_sliced_w1",
                    "color_histogram_conditioning",
                    "color_histogram_conditioning_cka",
                    "color_histogram_recovery_fraction",
                    "sdf_svg_transport_distance",
                    "sdf_svg_recovery_fraction",
                    "sdf_svg_contour_transport",
                    "sdf_svg_contour_recovery_fraction",
                    "sdf_svg_contour_w1",
                    "sdf_svg_perimeter_mismatch",
                    "sdf_svg_volume_transport",
                    "sdf_svg_volume_recovery_fraction",
                    "sdf_svg_volume_w1",
                    "sdf_svg_area_mismatch",
                    "sdf_svg_sdf_l1",
                )
            },
        }
        records.append(record)
        evidence = next(
            item
            for item in report["strict_image_evaluation"]["evidence"]
            if item["view"] == 0 and item["budget"] == budget
        )
        montage_rows.append(
            (
                (
                    f"step {record['steps']}\n"
                    f"{record['training_seconds']:.1f}s\n"
                    f"{budget} tokens / "
                    f"{full_rate['nominal_bytes_per_image']:.2f} B"
                ),
                checkpoint_output / evidence["evidence_png"],
            )
        )

    trajectory = {
        "scheme": args.scheme,
        "config": args.config,
        "checkpoints": records,
        "primary_figures": {
            "metric_trajectory_png": "metric_trajectory.png",
            "metric_trajectory_svg": "metric_trajectory.svg",
            "rendered_trajectory": "rendered_trajectory.png",
        },
    }
    (output / "trajectory.json").write_text(json.dumps(trajectory, indent=1) + "\n")
    _plot_trajectory(output / "metric_trajectory", records)
    write_trajectory_montage(
        output / "rendered_trajectory.png",
        montage_rows,
    )
    print(json.dumps(trajectory, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
