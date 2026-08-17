"""Apply the strict colour/SDF/SVG suite to existing codec render strips."""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.covariance_metrics import reconstruction_covariance          # noqa: E402
from codec.eval_figures import write_evidence_png                        # noqa: E402
from codec.sit_evaluation_configuration import (                        # noqa: E402
    resolve_evaluation_configuration,
)
from codec.terminal_statistical_program import (                         # noqa: E402
    evaluate_statistical_relation,
)
from src.data.sdf_svg_metrics import (                                  # noqa: E402
    analyze_image_geometry,
    write_contour_svg,
)


def _infer_panels(path: Path) -> int:
    suffix = path.stem.split("_in_", 1)
    if len(suffix) != 2:
        raise ValueError(
            f"cannot infer panel count from {path.name}; pass --panels"
        )
    if suffix[1] == "vs_recon":
        return 2
    return 1 + len(suffix[1].split("_"))


def _load_pairs(
    paths: list[Path],
    *,
    panels: int,
    reconstruction_panel: int,
) -> tuple[np.ndarray, np.ndarray]:
    targets = []
    reconstructions = []
    expected_shape = None
    for path in paths:
        pixels = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        if pixels.shape[1] % panels:
            raise ValueError(
                f"{path} width {pixels.shape[1]} is not divisible by {panels} panels"
            )
        width = pixels.shape[1] // panels
        panel = reconstruction_panel % panels
        if panel == 0:
            raise ValueError("panel zero is the target, not a reconstruction")
        target = pixels[:, :width]
        reconstruction = pixels[:, panel * width : (panel + 1) * width]
        if expected_shape is None:
            expected_shape = target.shape
        if target.shape != expected_shape:
            raise ValueError("every render strip must have the same panel shape")
        targets.append(np.moveaxis(target, -1, 0))
        reconstructions.append(np.moveaxis(reconstruction, -1, 0))
    return np.stack(targets), np.stack(reconstructions)


def _occupied_runs(values: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    indices = np.flatnonzero(values > threshold)
    runs: list[list[int]] = []
    for index in indices:
        if not runs or index > runs[-1][-1] + 1:
            runs.append([int(index)])
        else:
            runs[-1].append(int(index))
    return [(run[0], run[-1] + 1) for run in runs]


def _load_matplotlib_grid_pairs(
    path: Path,
    *,
    columns: int,
    target_column: int,
    reconstruction_column: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover image panels from an upstream Matplotlib evaluation grid."""

    pixels = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    occupancy = (
        (pixels.max(axis=2) - pixels.min(axis=2) > 8.0 / 255.0)
        | (pixels.mean(axis=2) < 230.0 / 255.0)
    )
    row_runs = _occupied_runs(occupancy.mean(axis=1), 0.15)
    column_runs = _occupied_runs(occupancy.mean(axis=0), 0.15)
    image_rows = sorted(row_runs, key=lambda run: run[1] - run[0], reverse=True)
    image_columns = sorted(
        column_runs,
        key=lambda run: run[1] - run[0],
        reverse=True,
    )
    panel_side = min(
        min(run[1] - run[0] for run in image_rows[:2]),
        min(run[1] - run[0] for run in image_columns[:columns]),
    )
    image_rows = sorted(
        (run for run in image_rows if run[1] - run[0] >= panel_side),
        key=lambda run: run[0],
    )
    image_columns = sorted(image_columns[:columns], key=lambda run: run[0])
    targets = []
    reconstructions = []
    for row_start, row_end in image_rows:
        target_start, target_end = image_columns[target_column]
        recon_start, recon_end = image_columns[reconstruction_column]
        target = pixels[row_start:row_end, target_start:target_end]
        reconstruction = pixels[row_start:row_end, recon_start:recon_end]
        targets.append(np.moveaxis(target, -1, 0))
        reconstructions.append(np.moveaxis(reconstruction, -1, 0))
    return np.stack(targets), np.stack(reconstructions)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strip-glob", action="append", default=[])
    parser.add_argument("--grid-file")
    parser.add_argument("--grid-columns", type=int, default=5)
    parser.add_argument("--grid-target-column", type=int, default=0)
    parser.add_argument("--grid-reconstruction-column", type=int, default=1)
    parser.add_argument(
        "--panels",
        type=int,
        default=0,
        help="total panels including the input; zero infers from filenames",
    )
    parser.add_argument(
        "--reconstruction-panel",
        type=int,
        default=-1,
        help="zero-based panel to evaluate; -1 selects the final reconstruction",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--renders", type=int, default=8)
    parser.add_argument("--histogram-bins", type=int, default=64)
    parser.add_argument("--geometry-views", type=int, default=64)
    parser.add_argument("--geometry-side", type=int, default=64)
    parser.add_argument(
        "--geometry-workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
    )
    args = parser.parse_args()
    if args.renders < 1:
        raise ValueError(
            "strict codec evaluation requires at least one rendered "
            "colour/SDF/SVG evidence figure"
        )

    paths = sorted(
        {
            Path(value).resolve()
            for pattern in args.strip_glob
            for value in glob.glob(pattern)
        }
    )
    if args.grid_file:
        grid_path = Path(args.grid_file).resolve()
        targets, reconstructions = _load_matplotlib_grid_pairs(
            grid_path,
            columns=args.grid_columns,
            target_column=args.grid_target_column,
            reconstruction_column=args.grid_reconstruction_column,
        )
        paths = [grid_path]
        panels = args.grid_columns
        reconstruction_panel = args.grid_reconstruction_column
    else:
        if len(paths) < 2:
            raise ValueError("strict rendered evaluation needs at least two strips")
        panels = args.panels or _infer_panels(paths[0])
        if panels < 2:
            raise ValueError("a render strip needs input and reconstruction panels")
        targets, reconstructions = _load_pairs(
            paths,
            panels=panels,
            reconstruction_panel=args.reconstruction_panel,
        )
        reconstruction_panel = args.reconstruction_panel % panels
    views = targets.shape[0]
    geometry_views = min(args.geometry_views, views)
    if geometry_views < 2:
        raise ValueError("strict geometry evaluation needs at least two views")
    evaluation_configuration = resolve_evaluation_configuration(
        {},
        profile=None,
        overrides={
            "histogram_bins": args.histogram_bins,
            "geometry_views": geometry_views,
            "geometry_side": args.geometry_side,
            "geometry_workers": args.geometry_workers,
        },
    )
    strict = evaluate_statistical_relation(
        tuple(targets),
        (tuple(reconstructions),),
        sample_keys=tuple(range(views)),
        rate_values=(reconstruction_panel,),
        configuration=evaluation_configuration,
    )

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    evidence = []
    measurement_columns = strict["measurement_relation"]["columns"]
    for index in range(min(args.renders, views)):
        geometry = analyze_image_geometry(
            reconstructions[index],
            targets[index],
        )
        histogram_w1 = float(
            measurement_columns["color_histogram_w1"][0][index]
        )
        covariance = reconstruction_covariance(
            reconstructions[index],
            targets[index],
            lag_radius=16,
            eps=1e-8,
        )
        evidence_name = f"view{index:02d}_evidence.png"
        svg_name = f"view{index:02d}_sdf_contours.svg"
        write_evidence_png(
            output / evidence_name,
            target=targets[index],
            reconstruction=reconstructions[index],
            geometry=geometry,
            covariance=covariance,
            color_histogram_w1=histogram_w1,
            budget=reconstruction_panel,
            checkpoint_step=-1,
            context=output.name,
        )
        write_contour_svg(
            output / svg_name,
            geometry,
            title=f"{paths[min(index, len(paths) - 1)].name}, panel {reconstruction_panel}",
        )
        evidence.append(
            {
                "source_strip": str(paths[min(index, len(paths) - 1)]),
                "evidence_png": evidence_name,
                "contours_svg": svg_name,
                "color_histogram_w1": round(histogram_w1, 6),
                "sdf_svg_transport_distance": round(
                    geometry.statistics["sdf_svg_transport_distance"],
                    6,
                ),
            }
        )

    report = {
        "source_strips": [str(path) for path in paths],
        "panels": panels,
        "reconstruction_panel": reconstruction_panel,
        "strict_image_evaluation": {
            **strict["configuration"],
            "geometry_nulls": strict["geometry_nulls"],
            "measurement_relation": strict["measurement_relation"],
            "control_relations": strict["control_relations"],
            "evidence": evidence,
        },
        "image_statistics": strict["statistics_by_rate"][0],
        "color_histogram_conditioning_controls": (
            strict["histogram_conditioning_controls_by_rate"][0]
        ),
        "image_statistic_nulls": strict["image_statistic_nulls"],
    }
    (output / "eval.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
