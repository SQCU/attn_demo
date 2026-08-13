"""Render the epsilon x scale-prefix compression ablation figures.

Assembles existing sparse-evaluation outputs (docs/sparse-eval-review.md
section 4.3) into two experimental figures:

``matrix``
    One input document rendered under the full epsilon x scale-prefix
    compression ablation: rows are constant-epsilon evaluation runs,
    columns are complete-content-scale prefixes, each cell is the
    RECONSTRUCTION panel cropped out of that run's existing evidence
    strip.  The top-left cell is the input panel.

``rd``
    Rate-distortion traces: each measure from
    ``image_statistics_by_complete_content_scales`` against the realized
    content tokens per source pixel, one trace per (route mode, epsilon)
    with the per-document rate scatter behind the per-cell mean line,
    null-referenced horizontal lines from ``image_statistic_nulls``, and
    the ground_truth-vs-sampled vertical gap labeled as the routing tax.

Both subcommands consume per-run evaluation output directories written by
``tools/eval_sit_sparse_multilod_checkpoint.py`` (one directory per
epsilon point, produced against a constant-epsilon data configuration
with a sampled_epsilon input support, same sample keys and checkpoint).

Panel geometry is computed exactly from ``codec.eval_figures
.write_evidence_png``: the canvas is one row of six side-by-side square
panels of ``side`` pixels under a text header, so ``side = width // 6``
and ``header = height - side``; panel ``i`` occupies the box
``(i * side, header, (i + 1) * side, header + side)``.  Panel 0 is the
input, panel 1 the reconstruction.

Tokens per pixel: one retained physical brick row is one content token
(AGENTS.md, coefficient data authority), and ``continuous_rates[*]
.content_positions_by_document`` counts exactly those realized decoded
rows within the scale prefix, so the rate axis is
``content_positions / (native_height * native_width)`` with the native
shape taken from ``source_native_shapes`` (the source field, not the
display-clamped export shape).  Route RVQ tokens and literal metadata
tokens are side-channel counts and are reported in the manifest, not on
the content-rate axis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


RATE_UNIT = "complete_content_scales"
EVIDENCE_PANEL_COUNT = 6
INPUT_PANEL_INDEX = 0
RECONSTRUCTION_PANEL_INDEX = 1
DEFAULT_MEASURES = (
    "mse",
    "sdf_svg_recovery_fraction",
    "boundary_sdf_svg_recovery_fraction",
    "color_histogram_w1",
    "spatial_correlation",
)
GROUND_TRUTH_MODE = "ground_truth"
ABLATION_STATEMENT = "one input; epsilon x scale-prefix compression ablation"
BACKGROUND = (9, 9, 11)
TILE_BACKGROUND = (14, 14, 16)
TEXT_COLOUR = (238, 238, 238)
FAINT_TEXT_COLOUR = (150, 150, 150)
_HIGHER_IS_BETTER_SUFFIXES = (
    "_recovery_fraction",
    "correlation",
    "cosine",
    "centered_r2",
)
_LOWER_IS_BETTER_SUFFIXES = ("mse", "_w1", "_distance", "_error")


def _parse_cell(value: str) -> tuple[str, Path]:
    label, separator, directory = value.partition("=")
    if not separator or not label or not directory:
        raise ValueError(
            f"cell {value!r} must have the form LABEL=EVAL_OUTPUT_DIRECTORY"
        )
    return label, Path(directory).expanduser().resolve()


def _parse_mode_cell(value: str) -> tuple[str, str, Path]:
    mode, separator, remainder = value.partition(":")
    if not separator or not mode:
        raise ValueError(
            f"mode cell {value!r} must have the form MODE:LABEL=DIRECTORY"
        )
    label, directory = _parse_cell(remainder)
    return mode, label, directory


def _load_report(directory: Path) -> dict:
    report_path = directory / "eval.json"
    if not report_path.is_file():
        raise FileNotFoundError(
            f"{directory} does not contain eval.json; pass the per-run "
            "evaluation output directory written by "
            "tools/eval_sit_sparse_multilod_checkpoint.py"
        )
    return json.loads(report_path.read_text())


def _prefixes(report: dict) -> tuple[int, ...]:
    statistics = report["image_statistics_by_complete_content_scales"]
    return tuple(sorted(int(rate) for rate in statistics))


def _content_positions(report: dict) -> dict[int, list[int]]:
    return {
        int(entry["complete_scales"]): [
            int(count) for count in entry["content_positions_by_document"]
        ]
        for entry in report["continuous_rates"]
    }


def _native_areas(report: dict) -> list[int]:
    shapes = report.get("source_native_shapes")
    if shapes is None:
        shapes = [document["native_shape"] for document in report["documents"]]
    return [int(shape[0]) * int(shape[1]) for shape in shapes]


def _tokens_per_pixel(report: dict) -> dict[int, list[float]]:
    areas = _native_areas(report)
    return {
        prefix: [
            positions[document] / max(areas[document], 1)
            for document in range(len(positions))
        ]
        for prefix, positions in _content_positions(report).items()
    }


def _evidence_path(directory: Path, view: int, prefix: int) -> Path:
    return directory / f"view_{view}_{RATE_UNIT}_{prefix}_evidence.png"


def _panel_geometry(strip: Image.Image) -> tuple[int, int]:
    """Recover (side, header) from a write_evidence_png canvas.

    write_evidence_png lays out ``columns * side`` pixels of width for one
    row of square panels below a ``header_height`` text band, so the side
    is exactly ``width // EVIDENCE_PANEL_COUNT`` and the header is the
    remaining height above one panel row.
    """

    if strip.width % EVIDENCE_PANEL_COUNT != 0:
        raise ValueError(
            f"evidence strip width {strip.width} is not a multiple of "
            f"{EVIDENCE_PANEL_COUNT} panels; refusing to guess geometry"
        )
    side = strip.width // EVIDENCE_PANEL_COUNT
    header = strip.height - side
    if header <= 0:
        raise ValueError(
            f"evidence strip {strip.width}x{strip.height} has no header "
            "band above one panel row; not a write_evidence_png canvas"
        )
    return side, header


def _crop_panel(path: Path, panel_index: int) -> Image.Image:
    with Image.open(path) as strip:
        strip = strip.convert("RGB")
        side, header = _panel_geometry(strip)
        return strip.crop(
            (
                panel_index * side,
                header,
                (panel_index + 1) * side,
                header + side,
            )
        )


def _text_tile(
    width: int,
    height: int,
    lines: list[str],
    *,
    fill: tuple[int, int, int] = TILE_BACKGROUND,
    colour: tuple[int, int, int] = TEXT_COLOUR,
) -> Image.Image:
    tile = Image.new("RGB", (width, height), fill)
    draw = ImageDraw.Draw(tile)
    for index, line in enumerate(lines):
        draw.text((6, 5 + 13 * index), line, fill=colour)
    return tile


def _placeholder_tile(side: int, caption_height: int, reason: str) -> Image.Image:
    tile = _text_tile(side, side + caption_height, [], fill=(24, 20, 20))
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, side - 1, side - 1), outline=(90, 60, 60))
    draw.text((8, side // 2 - 6), f"missing: {reason}", fill=(220, 160, 160))
    return tile


def _first_existing_evidence(
    directory: Path,
    report: dict,
    view: int,
) -> Path | None:
    for prefix in reversed(_prefixes(report)):
        candidate = _evidence_path(directory, view, prefix)
        if candidate.is_file():
            return candidate
    return None


def _measure_direction(measure: str) -> str:
    if any(measure.endswith(suffix) for suffix in _HIGHER_IS_BETTER_SUFFIXES):
        return "higher is better"
    if any(measure.endswith(suffix) for suffix in _LOWER_IS_BETTER_SUFFIXES):
        return "lower is better"
    return ""


def run_matrix(arguments: argparse.Namespace) -> dict:
    cells = [_parse_cell(value) for value in arguments.cell]
    reports = [
        (label, directory, _load_report(directory))
        for label, directory in cells
    ]
    sample_keys = reports[0][2]["sample_keys"]
    for label, directory, report in reports[1:]:
        if report["sample_keys"] != sample_keys:
            raise ValueError(
                "compression matrix cells must evaluate the same documents: "
                f"{directory} has sample_keys {report['sample_keys']} but "
                f"{reports[0][1]} has {sample_keys}"
            )
    route_modes = sorted(
        {str(report.get("route_mode", "?")) for _, _, report in reports}
    )
    prefixes = sorted(
        {prefix for _, _, report in reports for prefix in _prefixes(report)}
    )
    output = Path(arguments.out)
    output.mkdir(parents=True, exist_ok=True)

    manifest_views = []
    for view in arguments.view:
        anchor = None
        anchor_label = None
        for label, directory, report in reports:
            anchor = _first_existing_evidence(directory, report, view)
            if anchor is not None:
                anchor_label = label
                break
        if anchor is None:
            raise FileNotFoundError(
                f"no evidence PNG found for view {view} in any cell "
                "directory; the evaluation runs must be rendered with "
                "evidence_rate_policy covering the requested prefixes"
            )
        with Image.open(anchor) as strip:
            side, _ = _panel_geometry(strip.convert("RGB"))
        caption_height = 32
        header_height = 78
        cell_height = side + caption_height
        columns = 1 + len(prefixes)
        rows = 1 + len(reports)
        canvas = Image.new(
            "RGB",
            (columns * side, header_height + rows * cell_height),
            BACKGROUND,
        )

        first_report = reports[0][2]
        checkpoint = Path(str(first_report["checkpoint"])).name
        display_shape = first_report["evaluation_shapes"][view]
        native_shape = (
            first_report.get("source_native_shapes")
            or [
                document["native_shape"]
                for document in first_report["documents"]
            ]
        )[view]
        draw = ImageDraw.Draw(canvas)
        header_lines = [
            (
                f"compression matrix  view={view}  "
                f"sample_key={sample_keys[view]}  "
                f"native={native_shape[0]}x{native_shape[1]}  "
                f"display={display_shape[0]}x{display_shape[1]}"
            ),
            (
                f"checkpoint={checkpoint}  step={first_report['steps']}  "
                f"route_mode={','.join(route_modes)}"
            ),
            f"ablation: {ABLATION_STATEMENT}",
            (
                "rows=epsilon (constant-epsilon data configuration, "
                "sampled_epsilon input support)  columns=complete-content-"
                "scale prefix  cell=reconstruction panel  "
                "tpp=content tokens / native pixels"
            ),
        ]
        for index, line in enumerate(header_lines):
            draw.text((8, 6 + 17 * index), line, fill=TEXT_COLOUR)

        input_tile = Image.new("RGB", (side, cell_height), TILE_BACKGROUND)
        input_tile.paste(
            _crop_panel(anchor, INPUT_PANEL_INDEX),
            (0, 0),
        )
        input_caption = _text_tile(
            side,
            caption_height,
            [f"input  eps={anchor_label}", "full-prefix support"],
        )
        input_tile.paste(input_caption, (0, side))
        canvas.paste(input_tile, (0, header_height))
        for column, prefix in enumerate(prefixes, start=1):
            canvas.paste(
                _text_tile(
                    side,
                    cell_height,
                    [f"scale prefix = {prefix}", f"({RATE_UNIT})"],
                    fill=BACKGROUND,
                    colour=FAINT_TEXT_COLOUR,
                ),
                (column * side, header_height),
            )

        manifest_cells = []
        for row, (label, directory, report) in enumerate(reports, start=1):
            top = header_height + row * cell_height
            row_mode = str(report.get("route_mode", "?"))
            row_lines = [f"epsilon = {label}"]
            if len(route_modes) > 1:
                row_lines.append(f"mode = {row_mode}")
            canvas.paste(
                _text_tile(
                    side,
                    cell_height,
                    row_lines,
                    fill=BACKGROUND,
                    colour=FAINT_TEXT_COLOUR,
                ),
                (0, top),
            )
            positions_by_prefix = _content_positions(report)
            rate_by_prefix = _tokens_per_pixel(report)
            for column, prefix in enumerate(prefixes, start=1):
                left = column * side
                evidence = _evidence_path(directory, view, prefix)
                if prefix not in positions_by_prefix or not evidence.is_file():
                    reason = (
                        "prefix not evaluated"
                        if prefix not in positions_by_prefix
                        else evidence.name
                    )
                    canvas.paste(
                        _placeholder_tile(side, caption_height, reason),
                        (left, top),
                    )
                    manifest_cells.append(
                        {
                            "epsilon": label,
                            "prefix": prefix,
                            "missing": reason,
                        }
                    )
                    continue
                positions = positions_by_prefix[prefix][view]
                rate = rate_by_prefix[prefix][view]
                tile = Image.new(
                    "RGB", (side, cell_height), TILE_BACKGROUND
                )
                tile.paste(
                    _crop_panel(evidence, RECONSTRUCTION_PANEL_INDEX),
                    (0, 0),
                )
                tile.paste(
                    _text_tile(
                        side,
                        caption_height,
                        [
                            f"eps={label}  prefix={prefix}",
                            f"tokens={positions}  tpp={rate:.6f}",
                        ],
                    ),
                    (0, side),
                )
                canvas.paste(tile, (left, top))
                manifest_cells.append(
                    {
                        "epsilon": label,
                        "prefix": prefix,
                        "route_mode": row_mode,
                        "evidence_png": str(evidence),
                        "content_positions": positions,
                        "tokens_per_pixel": rate,
                        "route_rvq_tokens": report["documents"][view][
                            "compact_route_tokens"
                        ],
                        "literal_metadata_tokens": report["documents"][view][
                            "literal_metadata_tokens"
                        ],
                    }
                )
        figure_path = output / f"compression_matrix_view_{view}.png"
        canvas.save(figure_path)
        manifest_views.append(
            {
                "view": view,
                "sample_key": int(sample_keys[view]),
                "figure": str(figure_path),
                "native_shape": list(native_shape),
                "display_shape": list(display_shape),
                "cells": manifest_cells,
            }
        )

    manifest = {
        "figure": "compression_matrix",
        "ablation": ABLATION_STATEMENT,
        "checkpoint": str(reports[0][2]["checkpoint"]),
        "rate_unit": RATE_UNIT,
        "tokens_per_pixel_definition": (
            "continuous_rates.content_positions_by_document (one retained "
            "physical brick row = one content token) divided by the source "
            "native pixel count; route RVQ and literal metadata tokens are "
            "excluded side channels reported per cell"
        ),
        "cells": [
            {"epsilon": label, "directory": str(directory)}
            for label, directory in cells
        ],
        "views": manifest_views,
    }
    (Path(arguments.out) / "compression_matrix.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return manifest


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "rate-distortion figures require matplotlib: "
            "`uv sync --extra viz`"
        ) from error
    return plt


def _per_document_values(
    report: dict,
    measure: str,
    prefix: int,
) -> dict[int, float]:
    """Per-view measure values, where the evidence table carries them.

    ``image_statistics_by_complete_content_scales`` stores view means
    only; ``strict_image_evaluation.evidence`` additionally stores a few
    per-view values (histogram W1, transport distances, covariance
    statistics) for the rendered evidence views.
    """

    values: dict[int, float] = {}
    for entry in report.get("strict_image_evaluation", {}).get("evidence", ()):
        if int(entry["rate"]) == prefix and measure in entry:
            values[int(entry["view"])] = float(entry[measure])
    return values


def _cell_series(report: dict, measure: str) -> list[dict]:
    statistics = report["image_statistics_by_complete_content_scales"]
    rates = _tokens_per_pixel(report)
    series = []
    for prefix in _prefixes(report):
        row = statistics[str(prefix)]
        if measure not in row or prefix not in rates:
            continue
        per_document = rates[prefix]
        series.append(
            {
                "prefix": prefix,
                "mean_tokens_per_pixel": (
                    sum(per_document) / max(len(per_document), 1)
                ),
                "per_document_tokens_per_pixel": per_document,
                "value": float(row[measure]),
                "per_document_values": _per_document_values(
                    report, measure, prefix
                ),
            }
        )
    return series


def run_rd(arguments: argparse.Namespace) -> dict:
    families = []
    for value in arguments.cell or ():
        label, directory = _parse_cell(value)
        report = _load_report(directory)
        families.append(
            (str(report.get("route_mode", GROUND_TRUTH_MODE)), label,
             directory, report)
        )
    for value in arguments.mode_cell or ():
        mode, label, directory = _parse_mode_cell(value)
        families.append((mode, label, directory, _load_report(directory)))
    if not families:
        raise ValueError("rd requires at least one --cell or --mode-cell")

    reference_keys = families[0][3]["sample_keys"]
    for mode, label, directory, report in families[1:]:
        if report["sample_keys"] != reference_keys:
            print(
                f"warning: {directory} sample_keys differ from "
                f"{families[0][2]}; per-cell traces remain valid but "
                "matched-rate comparisons across cells are not iso-document",
                file=sys.stderr,
            )
            break

    measures = tuple(arguments.measure or DEFAULT_MEASURES)
    plt = _pyplot()
    output = Path(arguments.out)
    output.mkdir(parents=True, exist_ok=True)

    modes = []
    epsilon_labels = []
    for mode, label, _, _ in families:
        if mode not in modes:
            modes.append(mode)
        if label not in epsilon_labels:
            epsilon_labels.append(label)
    colour_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colour_by_epsilon = {
        label: colour_cycle[index % len(colour_cycle)]
        for index, label in enumerate(epsilon_labels)
    }
    sampled_styles = ("--", "-.", ":")
    style_by_mode = {}
    sampled_index = 0
    for mode in modes:
        if mode == GROUND_TRUTH_MODE:
            style_by_mode[mode] = "-"
        else:
            style_by_mode[mode] = sampled_styles[
                sampled_index % len(sampled_styles)
            ]
            sampled_index += 1

    nulls = families[0][3].get("image_statistic_nulls", {})
    manifest_measures = {}
    for measure in measures:
        figure, axis = plt.subplots(
            figsize=(9.0, 6.0), constrained_layout=True
        )
        series_by_family = {}
        for mode, label, directory, report in families:
            series = _cell_series(report, measure)
            if not series:
                continue
            series_by_family[(mode, label)] = series
            colour = colour_by_epsilon[label]
            for point in series:
                mean_value = point["value"]
                per_document_values = point["per_document_values"]
                scatter_x = point["per_document_tokens_per_pixel"]
                scatter_y = [
                    per_document_values.get(document, mean_value)
                    for document in range(len(scatter_x))
                ]
                axis.scatter(
                    scatter_x,
                    scatter_y,
                    s=8,
                    alpha=0.22,
                    color=colour,
                    linewidths=0,
                    zorder=1,
                )
            axis.plot(
                [point["mean_tokens_per_pixel"] for point in series],
                [point["value"] for point in series],
                style_by_mode[mode],
                color=colour,
                marker="o",
                markersize=4,
                linewidth=1.6,
                zorder=3,
                label=f"{mode}  eps={label}",
            )
        if not series_by_family:
            plt.close(figure)
            print(
                f"warning: measure {measure!r} absent from every cell; "
                "no figure written",
                file=sys.stderr,
            )
            continue

        drew_null = False
        for null_name, null_row in nulls.items():
            if measure in null_row:
                axis.axhline(
                    float(null_row[measure]),
                    color="0.45",
                    linestyle=":",
                    linewidth=1.0,
                    zorder=2,
                    label=f"null: {null_name} = {float(null_row[measure]):.4g}",
                )
                drew_null = True
        if not drew_null and measure.endswith("_recovery_fraction"):
            axis.axhline(
                0.0,
                color="0.45",
                linestyle=":",
                linewidth=1.0,
                zorder=2,
                label="null: wrong_image (0 by construction)",
            )

        tax_lines = []
        for mode in modes:
            if mode == GROUND_TRUTH_MODE:
                continue
            gaps = []
            arrow_drawn = False
            for label in epsilon_labels:
                truth = series_by_family.get((GROUND_TRUTH_MODE, label))
                sampled = series_by_family.get((mode, label))
                if not truth or not sampled:
                    continue
                truth_by_prefix = {
                    point["prefix"]: point for point in truth
                }
                for point in sampled:
                    matched = truth_by_prefix.get(point["prefix"])
                    if matched is None:
                        continue
                    gaps.append(point["value"] - matched["value"])
                    if not arrow_drawn and point is sampled[-1]:
                        axis.annotate(
                            "",
                            xy=(
                                point["mean_tokens_per_pixel"],
                                point["value"],
                            ),
                            xytext=(
                                matched["mean_tokens_per_pixel"],
                                matched["value"],
                            ),
                            arrowprops={
                                "arrowstyle": "<->",
                                "color": "0.25",
                                "linewidth": 1.0,
                            },
                        )
                        arrow_drawn = True
            if gaps:
                tax_lines.append(
                    f"routing tax {mode} - {GROUND_TRUTH_MODE} "
                    f"(matched eps,prefix): mean {sum(gaps) / len(gaps):+.5g}"
                    f" over {len(gaps)} points"
                )
        if tax_lines:
            axis.text(
                0.02,
                0.02,
                "\n".join(tax_lines),
                transform=axis.transAxes,
                fontsize=8,
                verticalalignment="bottom",
                bbox={"facecolor": "white", "alpha": 0.75, "pad": 4},
            )

        axis.set_xscale("log")
        axis.set_xlabel(
            "realized content tokens per source pixel\n"
            "(content_positions / native HxW; "
            "one retained brick row = one token)"
        )
        direction = _measure_direction(measure)
        axis.set_ylabel(
            measure if not direction else f"{measure}  ({direction})"
        )
        axis.set_title(
            f"{measure} vs realized rate — {ABLATION_STATEMENT}\n"
            "traces per (route mode, epsilon); scatter = per-document rate"
        )
        axis.grid(alpha=0.25, which="both")
        axis.legend(fontsize=8)
        destination = output / f"rate_distortion_{measure}"
        figure.savefig(destination.with_suffix(".png"), dpi=160)
        figure.savefig(destination.with_suffix(".svg"))
        plt.close(figure)
        manifest_measures[measure] = {
            "figure_png": f"rate_distortion_{measure}.png",
            "figure_svg": f"rate_distortion_{measure}.svg",
            "series": {
                f"{mode}:{label}": [
                    {
                        "prefix": point["prefix"],
                        "mean_tokens_per_pixel": (
                            point["mean_tokens_per_pixel"]
                        ),
                        "value": point["value"],
                    }
                    for point in series
                ]
                for (mode, label), series in series_by_family.items()
            },
        }

    manifest = {
        "figure": "rate_distortion",
        "ablation": ABLATION_STATEMENT,
        "trace_policy": (
            "one trace per (route mode, epsilon): within a trace only the "
            "scale prefix varies, across traces only epsilon or route mode "
            "varies; a single rate-sorted trace would interleave the two "
            "ablation axes and hide epsilon-conditional structure"
        ),
        "rate_definition": (
            "continuous_rates.content_positions_by_document / source native "
            "pixel count, per document; per-cell mean over documents"
        ),
        "cells": [
            {
                "mode": mode,
                "epsilon": label,
                "directory": str(directory),
                "checkpoint": str(report["checkpoint"]),
                "sample_keys": report["sample_keys"],
            }
            for mode, label, directory, report in families
        ],
        "measures": manifest_measures,
    }
    (output / "rate_distortion.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    matrix = subparsers.add_parser(
        "matrix",
        help=(
            "single-input compression matrix: rows=epsilon runs, "
            "columns=scale prefixes, cells=reconstruction panels"
        ),
    )
    matrix.add_argument(
        "--cell",
        action="append",
        required=True,
        metavar="LABEL=DIR",
        help=(
            "one constant-epsilon evaluation output directory per epsilon "
            "point, in row order (repeatable)"
        ),
    )
    matrix.add_argument(
        "--view",
        type=int,
        action="append",
        required=True,
        help="document view index to render (repeatable)",
    )
    matrix.add_argument("--out", required=True, help="output directory")
    matrix.set_defaults(handler=run_matrix)

    rd = subparsers.add_parser(
        "rd",
        help=(
            "rate-distortion traces of the measure battery against "
            "realized tokens per pixel"
        ),
    )
    rd.add_argument(
        "--cell",
        action="append",
        metavar="LABEL=DIR",
        help=(
            "evaluation output directory per epsilon point; the trace "
            "family comes from the report's own route_mode (repeatable)"
        ),
    )
    rd.add_argument(
        "--mode-cell",
        action="append",
        metavar="MODE:LABEL=DIR",
        help=(
            "evaluation output directory with an explicit route-mode "
            "family, for ground_truth-vs-sampled routing-tax figures "
            "(repeatable)"
        ),
    )
    rd.add_argument(
        "--measure",
        action="append",
        help=(
            "measure name from image_statistics_by_complete_content_scales "
            f"(repeatable; default: {', '.join(DEFAULT_MEASURES)})"
        ),
    )
    rd.add_argument("--out", required=True, help="output directory")
    rd.set_defaults(handler=run_rd)

    arguments = parser.parse_args()
    manifest = arguments.handler(arguments)
    print(json.dumps({name: manifest[name] for name in ("figure", "ablation")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
