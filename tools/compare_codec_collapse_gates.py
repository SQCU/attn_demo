"""Render one strict collapse-gate row per selected codec evaluation rate."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


STATISTIC_MAP_NAMES = (
    "image_statistics_by_payload_bytes",
    "image_statistics_by_token_bytes",
    "image_statistics_by_tokens",
    "image_statistics_by_bytes",
    "image_statistics_by_budget",
)


def _statistics(report: dict, rate: str) -> tuple[str, dict]:
    if rate == "single" and "image_statistics" in report:
        return "render grid", report["image_statistics"]
    for name in STATISTIC_MAP_NAMES:
        values = report.get(name)
        if values is not None and rate in values:
            return name.removeprefix("image_statistics_by_"), values[rate]
    strict = report.get("strict_image_evaluation", report)
    values = strict.get("statistics_by_rate", {})
    return "rate", values[rate]


def _entry(values: list[str]) -> dict:
    label, source, rate = values
    path = Path(source).expanduser().resolve()
    report = json.loads(path.read_text())
    unit, statistics = _statistics(report, rate)
    return {
        "codec": label,
        "rate": rate,
        "rate_unit": unit,
        "color_support_kl": statistics["color_support_kl"],
        "black_color_support_kl": statistics["black_color_support_kl"],
        "recovery_from_black": statistics[
            "color_support_recovery_from_black"
        ],
        "input_conditioning": statistics[
            "color_support_input_conditioning"
        ],
        "gate_margin": statistics[
            "conditional_color_support_gate_margin"
        ],
        "collapse_fraction": statistics[
            "allblack_or_unconditional_collapse_fraction"
        ],
        "histogram_w1": statistics["color_histogram_w1"],
        "spatial_correlation": statistics["spatial_correlation"],
        "chroma_spatial_correlation": statistics[
            "chroma_spatial_correlation"
        ],
        "sdf_svg_transport": statistics["sdf_svg_transport_distance"],
    }


def _write_table(destination: Path, rows: list[dict]) -> None:
    columns = (
        ("codec / rate", lambda row: f"{row['codec']}\n{row['rate']} {row['rate_unit']}"),
        ("support KL\n↓", lambda row: f"{row['color_support_kl']:.3f}"),
        ("black-null KL\n↑", lambda row: f"{row['black_color_support_kl']:.3f}"),
        ("recovery from\nblack ↑", lambda row: f"{row['recovery_from_black']:+.3f}"),
        ("input\nconditioning ↑", lambda row: f"{row['input_conditioning']:+.3f}"),
        ("joint gate\nmargin ↑", lambda row: f"{row['gate_margin']:+.3f}"),
        ("collapsed\nviews ↓", lambda row: f"{row['collapse_fraction']:.0%}"),
        ("spatial\ncorr ↑", lambda row: f"{row['spatial_correlation']:+.3f}"),
        ("chroma\ncorr ↑", lambda row: f"{row['chroma_spatial_correlation']:+.3f}"),
        ("hist W1\n↓", lambda row: f"{row['histogram_w1']:.3f}"),
        ("SDF/SVG\n↓", lambda row: f"{row['sdf_svg_transport']:.3f}"),
    )
    figure, axis = plt.subplots(
        figsize=(2.0 * len(columns), 0.8 + 0.9 * len(rows)),
    )
    axis.axis("off")
    table = axis.table(
        cellText=[[formatter(row) for _, formatter in columns] for row in rows],
        colLabels=[name for name, _ in columns],
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 2.0)
    for index, row in enumerate(rows, start=1):
        color = "#d8f3dc" if row["gate_margin"] > 0.0 else "#ffd6d6"
        for column in range(len(columns)):
            table[(index, column)].set_facecolor(color)
    axis.set_title(
        "Strict terminal reconstruction gate: green beats black and mismatched-input controls",
        pad=18,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--entry",
        action="append",
        nargs=3,
        metavar=("LABEL", "EVAL_JSON", "RATE"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    rows = [_entry(values) for values in arguments.entry]
    output = arguments.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "collapse_gate_rows.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )
    _write_table(output / "collapse_gate_table.png", rows)
    for row in rows:
        print(
            f"{row['codec']:28s} {row['rate']:>8s} {row['rate_unit']:18s} "
            f"support_KL={row['color_support_kl']:9.4f} "
            f"black_recovery={row['recovery_from_black']:+8.4f} "
            f"conditioning={row['input_conditioning']:+8.4f} "
            f"gate={row['gate_margin']:+8.4f} "
            f"collapsed={row['collapse_fraction']:.0%}"
        )


if __name__ == "__main__":
    main()
