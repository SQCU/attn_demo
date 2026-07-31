"""Measure and visualize Morton support branching in dragon coefficients."""

from argparse import ArgumentParser
from collections import Counter
import html
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.morton_branching_metrics import (  # noqa: E402
    document_branching_signatures,
)
from src.data import open_source, prepare_batch  # noqa: E402
from src.data.export import write_png  # noqa: E402


def _configuration(path: Path) -> dict[str, object]:
    return json.loads(path.expanduser().resolve().read_text())


def _policy_values(
    configuration: dict[str, object],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    policies = configuration["support_policies"]
    return (
        tuple(float(value) for value in policies["relative_rms"]),
        tuple(float(value) for value in policies["retained_energy"]),
    )


def _measure(
    configuration_path: Path,
    *,
    device_name: str,
    rank: int,
    world_size: int,
    output: Path,
) -> Path:
    configuration = _configuration(configuration_path)
    sampling = configuration["sampling"]
    sample_start = int(sampling["sample_key_start"])
    sample_count = int(sampling["sample_count"])
    call_size = int(sampling["documents_per_source_call"])
    sample_keys = tuple(
        sample_start + index
        for index in range(rank, sample_count, world_size)
    )
    device = torch.device(device_name)
    source = open_source(
        str(configuration["source"]),
        config=configuration["source_config"],
        device=device,
    )
    relative_rms, retained_energy = _policy_values(configuration)
    records = []
    with torch.no_grad():
        for start in range(0, len(sample_keys), call_size):
            keys = sample_keys[start : start + call_size]
            batch = prepare_batch(source, keys)
            for local_index, sample_key in enumerate(keys):
                document = batch.document(local_index)
                signatures = document_branching_signatures(
                    document.bricks,
                    relative_rms=relative_rms,
                    retained_energy=retained_energy,
                )
                records.append(
                    {
                        "sample_key": sample_key,
                        "height": document.layout.height,
                        "width": document.layout.width,
                        "coefficient_count": (
                            document.layout.coefficient_count
                        ),
                        "coefficient_blocks": (
                            document.bricks.shape[0]
                        ),
                        "aspect_ratio": (
                            document.layout.width
                            / document.layout.height
                        ),
                        "source_parameters": (
                            document.source_parameters.detach()
                            .float()
                            .cpu()
                            .tolist()
                        ),
                        "policies": signatures,
                    }
                )
            print(
                json.dumps(
                    {
                        "rank": rank,
                        "completed": len(records),
                        "assigned": len(sample_keys),
                        "last_sample_key": keys[-1],
                    }
                ),
                flush=True,
            )
    result = {
        "format": "dragon_morton_branching_shard_v1",
        "configuration": str(configuration_path.expanduser().resolve()),
        "rank": rank,
        "world_size": world_size,
        "sample_count": len(records),
        "records": records,
    }
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f"{output.suffix}.pending")
    temporary.write_text(json.dumps(result, separators=(",", ":")))
    temporary.replace(output)
    return output


def _quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        name: float(value)
        for name, value in zip(
            ("minimum", "q10", "q25", "median", "q75", "q90", "maximum"),
            np.quantile(array, (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)),
        )
    }


def _aggregate_policy(
    records: list[dict[str, object]],
    policy: str,
) -> dict[str, object]:
    signatures = [record["policies"][policy] for record in records]
    maximum_depth = max(
        int(signature["tree_depth"]) for signature in signatures
    )
    levels = [
        {
            "depth": depth,
            "valid_nodes": 0,
            "active_nodes": 0,
        }
        for depth in range(maximum_depth + 1)
    ]
    branches = [
        {
            "depth": depth,
            "active_parents": 0,
            "active_child_count": [0, 0, 0, 0, 0],
        }
        for depth in range(maximum_depth)
    ]
    for signature in signatures:
        depth_offset = maximum_depth - int(signature["tree_depth"])
        for row in signature["levels"]:
            target = levels[depth_offset + int(row["depth"])]
            target["valid_nodes"] += int(row["valid_nodes"])
            target["active_nodes"] += int(row["active_nodes"])
        for row in signature["branches"]:
            target = branches[depth_offset + int(row["depth"])]
            target["active_parents"] += int(row["active_parents"])
            for factor, count in enumerate(row["active_child_count"]):
                target["active_child_count"][factor] += int(count)
    for row in levels:
        row["active_fraction"] = (
            row["active_nodes"] / row["valid_nodes"]
            if row["valid_nodes"]
            else 0.0
        )
    for row in branches:
        total = sum(row["active_child_count"])
        row["branching_pdf"] = [
            count / total if total else 0.0
            for count in row["active_child_count"]
        ]
    majority_histogram = Counter(
        int(signature["majority_zero_depth_count"])
        for signature in signatures
    )
    last_branch_histogram = Counter(
        (
            -1
            if signature["last_multiple_branch_depth"] is None
            else int(signature["last_multiple_branch_depth"])
        )
        for signature in signatures
    )
    return {
        "levels": levels,
        "branches": branches,
        "active_leaf_fraction": _quantiles(
            [
                float(signature["active_leaf_fraction"])
                for signature in signatures
            ]
        ),
        "active_leaf_count": _quantiles(
            [
                float(signature["active_leaf_count"])
                for signature in signatures
            ]
        ),
        "active_serialization_runs": _quantiles(
            [
                float(signature["active_serialization_runs"])
                for signature in signatures
            ]
        ),
        "majority_zero_depth_count_pdf": {
            str(key): value / len(signatures)
            for key, value in sorted(majority_histogram.items())
        },
        "last_multiple_branch_depth_pdf": {
            str(key): value / len(signatures)
            for key, value in sorted(last_branch_histogram.items())
        },
    }


def _aggregate(
    records: list[dict[str, object]],
) -> dict[str, object]:
    policies = tuple(records[0]["policies"])
    return {
        "sample_count": len(records),
        "raster_equivalent_coefficients": _quantiles(
            [float(record["coefficient_count"]) for record in records]
        ),
        "width": _quantiles(
            [float(record["width"]) for record in records]
        ),
        "height": _quantiles(
            [float(record["height"]) for record in records]
        ),
        "aspect_ratio": _quantiles(
            [float(record["aspect_ratio"]) for record in records]
        ),
        "policies": {
            policy: _aggregate_policy(records, policy)
            for policy in policies
        },
    }


def _distinct_exemplars(
    records: list[dict[str, object]],
    policy: str,
    count: int,
) -> list[dict[str, object]]:
    features = []
    for record in records:
        signature = record["policies"][policy]
        tree_depth = max(1, int(signature["tree_depth"]))
        active_count = max(1, int(signature["active_leaf_count"]))
        features.append(
            (
                math.log(float(record["coefficient_count"])),
                math.log(float(record["aspect_ratio"])),
                float(signature["active_leaf_fraction"]),
                float(signature["majority_zero_depth_count"])
                / tree_depth,
                float(
                    signature["last_multiple_branch_depth"]
                    if signature["last_multiple_branch_depth"] is not None
                    else -1
                )
                / tree_depth,
                float(signature["active_serialization_runs"])
                / active_count,
            )
        )
    matrix = np.asarray(features, dtype=np.float64)
    matrix = (
        matrix - matrix.mean(axis=0, keepdims=True)
    ) / np.maximum(
        matrix.std(axis=0, keepdims=True),
        1e-8,
    )
    center = np.square(matrix).sum(axis=1)
    selected = [int(center.argmin())]
    distances = np.square(matrix - matrix[selected[0]]).sum(axis=1)
    while len(selected) < min(count, len(records)):
        next_index = int(distances.argmax())
        selected.append(next_index)
        distances = np.minimum(
            distances,
            np.square(matrix - matrix[next_index]).sum(axis=1),
        )
    return [records[index] for index in selected]


def _polyline(
    values: list[float],
    *,
    left: float,
    top: float,
    width: float,
    height: float,
) -> str:
    denominator = max(1, len(values) - 1)
    return " ".join(
        f"{left + width * index / denominator:.2f},"
        f"{top + height * (1.0 - value):.2f}"
        for index, value in enumerate(values)
    )


def _write_summary_svg(
    aggregate: dict[str, object],
    destination: Path,
    *,
    primary_policy: str,
) -> None:
    selected_policies = tuple(aggregate["policies"])[:]
    colors = (
        "#62d7ff",
        "#ffcc66",
        "#ff7f96",
        "#8ee18d",
        "#c9a7ff",
        "#ffffff",
        "#57a0ff",
        "#f28cff",
        "#a8e6cf",
        "#ffd3a5",
        "#ffaaa5",
        "#dcedc1",
    )
    width = 1280
    height = 900
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0c0e13"/>',
        '<style>text{font-family:ui-monospace,monospace;fill:#e8edf5}'
        '.axis{stroke:#526070;stroke-width:1}.grid{stroke:#252c36;'
        'stroke-width:1}</style>',
        '<text x="48" y="42" font-size="24">Dragon Morton branching PDF — '
        f'{aggregate["sample_count"]} coefficient documents</text>',
    ]
    panels = (
        (55, 80, 560, 330, "active node fraction by aligned tree depth"),
        (665, 80, 560, 330, "primary-policy branching factor PDF"),
        (55, 480, 560, 330, "majority-zero depth-count PDF"),
        (665, 480, 560, 330, "active leaf fraction quantiles"),
    )
    for left, top, panel_width, panel_height, title in panels:
        lines.extend(
            (
                f'<rect x="{left}" y="{top}" width="{panel_width}" '
                f'height="{panel_height}" fill="#141922" rx="8"/>',
                f'<text x="{left + 18}" y="{top + 30}" '
                f'font-size="16">{html.escape(title)}</text>',
            )
        )

    plot_left, plot_top, plot_width, plot_height = 85, 135, 500, 235
    for index, policy in enumerate(selected_policies):
        levels = aggregate["policies"][policy]["levels"]
        values = [float(row["active_fraction"]) for row in levels]
        points = _polyline(
            values,
            left=plot_left,
            top=plot_top,
            width=plot_width,
            height=plot_height,
        )
        color = colors[index % len(colors)]
        lines.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" '
            'stroke-width="2"/>'
        )
        legend_x = 80 + (index % 3) * 175
        legend_y = 392 + (index // 3) * 18
        lines.append(
            f'<text x="{legend_x}" y="{legend_y}" font-size="10" '
            f'fill="{color}">{html.escape(policy)}</text>'
        )

    primary = primary_policy
    branches = aggregate["policies"][primary]["branches"]
    branch_left, branch_top = 695, 135
    branch_width, branch_height = 500, 235
    for factor in range(1, 5):
        values = [
            float(row["branching_pdf"][factor])
            for row in branches
        ]
        points = _polyline(
            values,
            left=branch_left,
            top=branch_top,
            width=branch_width,
            height=branch_height,
        )
        lines.append(
            f'<polyline points="{points}" fill="none" '
            f'stroke="{colors[factor - 1]}" stroke-width="3"/>'
        )
        lines.append(
            f'<text x="{700 + (factor - 1) * 120}" y="398" '
            f'font-size="12">B={factor}</text>'
        )
    lines.append(
        f'<text x="680" y="425" font-size="11">policy: '
        f'{html.escape(primary)}</text>'
    )

    histogram = aggregate["policies"][primary][
        "majority_zero_depth_count_pdf"
    ]
    hist_left, hist_top, hist_width, hist_height = 85, 535, 500, 235
    hist_values = [float(value) for value in histogram.values()]
    bar_width = hist_width / max(1, len(hist_values))
    for index, (label, value) in enumerate(histogram.items()):
        bar_height = value * hist_height
        lines.extend(
            (
                f'<rect x="{hist_left + index * bar_width + 2:.2f}" '
                f'y="{hist_top + hist_height - bar_height:.2f}" '
                f'width="{max(1, bar_width - 4):.2f}" '
                f'height="{bar_height:.2f}" fill="#62d7ff"/>',
                f'<text x="{hist_left + (index + 0.5) * bar_width:.2f}" '
                f'y="{hist_top + hist_height + 18}" font-size="10" '
                f'text-anchor="middle">{label}</text>',
            )
        )

    quantile_names = ("minimum", "q10", "q25", "median", "q75", "q90", "maximum")
    primary_quantiles = aggregate["policies"][primary][
        "active_leaf_fraction"
    ]
    for index, name in enumerate(quantile_names):
        value = float(primary_quantiles[name])
        y = 540 + index * 34
        lines.extend(
            (
                f'<text x="690" y="{y + 14}" font-size="12" '
                f'width="80">{name}</text>',
                f'<rect x="780" y="{y}" width="{400 * value:.2f}" '
                'height="18" fill="#ffcc66"/>',
                f'<text x="1190" y="{y + 14}" font-size="12" '
                f'text-anchor="end">{value:.6f}</text>',
            )
        )
    lines.append("</svg>")
    destination.write_text("\n".join(lines))


def _bin_occupancy(
    active: list[bool],
    valid: list[bool],
    bins: int,
) -> list[float]:
    count = len(active)
    output = []
    for index in range(min(bins, count)):
        start = index * count // min(bins, count)
        stop = (index + 1) * count // min(bins, count)
        valid_count = sum(valid[start:stop])
        output.append(
            sum(active[start:stop]) / valid_count
            if valid_count
            else -1.0
        )
    return output


def _write_tree_svg(
    signature: dict[str, object],
    destination: Path,
    *,
    depth_limit: int,
) -> None:
    rows = signature["node_rows"]
    valid_rows = signature["valid_node_rows"]
    start_depth = max(0, len(rows) - depth_limit - 1)
    rows = rows[start_depth:]
    valid_rows = valid_rows[start_depth:]
    width = 620
    row_height = 32
    height = 52 + row_height * len(rows)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0c0e13"/>',
        '<style>text{font-family:ui-monospace,monospace;fill:#e8edf5}</style>',
        '<text x="12" y="22" font-size="13">Morton support occupancy; '
        'root → leaves, blue=active, dark=zero, blank=outside document</text>',
    ]
    for row_index, (active, valid) in enumerate(zip(rows, valid_rows)):
        occupancy = _bin_occupancy(active, valid, 512)
        y = 36 + row_index * row_height
        cell_width = 560 / max(1, len(occupancy))
        depth = start_depth + row_index
        lines.append(
            f'<text x="8" y="{y + 17}" font-size="11">d{depth}</text>'
        )
        for index, value in enumerate(occupancy):
            if value < 0:
                color = "#0c0e13"
            else:
                blue = round(45 + 210 * value)
                green = round(35 + 170 * value)
                color = f"rgb(35,{green},{blue})"
            lines.append(
                f'<rect x="{48 + index * cell_width:.2f}" y="{y}" '
                f'width="{cell_width + 0.2:.2f}" height="20" '
                f'fill="{color}"/>'
            )
    lines.append("</svg>")
    destination.write_text("\n".join(lines))


def _exemplar_caption(
    record: dict[str, object],
    policy: str,
) -> str:
    signature = record["policies"][policy]
    return (
        f'{record["width"]}×{record["height"]}; '
        f'{int(signature["active_leaf_count"]):,}/'
        f'{int(signature["leaf_count"]):,} active blocks '
        f'({100 * float(signature["active_leaf_fraction"]):.3f}%); '
        f'{signature["majority_zero_depth_count"]}/'
        f'{signature["tree_depth"] + 1} majority-zero levels; '
        f'last multi-branch depth '
        f'{signature["last_multiple_branch_depth"]}; '
        f'{int(signature["active_serialization_runs"]):,} active Morton runs'
    )


def _write_viewer(
    records: list[dict[str, object]],
    configuration: dict[str, object],
    output_directory: Path,
    *,
    device_name: str,
) -> Path:
    viewer_config = configuration["viewer"]
    policy = str(viewer_config["primary_policy"])
    policy_names = tuple(records[0]["policies"])
    exemplars = _distinct_exemplars(
        records,
        policy,
        int(viewer_config["exemplars_per_policy"]),
    )
    viewer = output_directory / "viewer"
    assets = viewer / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    source = open_source(
        str(configuration["source"]),
        config=configuration["source_config"],
        device=torch.device(device_name),
    )
    relative_rms, retained_energy = _policy_values(configuration)
    cards = []
    policy_data = {}
    with torch.no_grad():
        for index, record in enumerate(exemplars):
            sample_key = int(record["sample_key"])
            batch = prepare_batch(source, (sample_key,))
            document = batch.document(0)
            signatures = document_branching_signatures(
                document.bricks,
                relative_rms=relative_rms,
                retained_energy=retained_energy,
                include_node_rows=True,
            )
            image_name = f"exemplar_{index:02d}_{sample_key}.png"
            write_png(
                document.bricks,
                document.layout,
                assets / image_name,
            )
            sample_policy_data = {}
            for policy_name in policy_names:
                tree_name = (
                    f"exemplar_{index:02d}_{sample_key}_"
                    f"{policy_name}_tree.svg"
                )
                _write_tree_svg(
                    signatures[policy_name],
                    assets / tree_name,
                    depth_limit=int(
                        viewer_config["tree_depth_limit"]
                    ),
                )
                sample_policy_data[policy_name] = {
                    "tree": f"assets/{tree_name}",
                    "caption": _exemplar_caption(
                        record,
                        policy_name,
                    ),
                }
            policy_data[str(sample_key)] = sample_policy_data
            caption = sample_policy_data[policy]["caption"]
            cards.append(
                f'<article class="card" data-sample="{sample_key}">'
                f'<header><b>sample {sample_key}</b>'
                f'<span class="caption">{html.escape(caption)}</span></header>'
                '<div class="diptych">'
                f'<img src="assets/{image_name}" alt="dragon coefficient-field export">'
                f'<img class="tree" src="{sample_policy_data[policy]["tree"]}" '
                'alt="Morton branching occupancy">'
                "</div></article>"
            )
    policy_options = "".join(
        f'<option value="{html.escape(policy_name)}"'
        f'{" selected" if policy_name == policy else ""}>'
        f'{html.escape(policy_name)}</option>'
        for policy_name in policy_names
    )
    serialized_policy_data = json.dumps(
        policy_data,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    document = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Dragon Morton branching viewer</title>
<style>
:root{{color-scheme:dark;font-family:ui-monospace,SFMono-Regular,monospace}}
body{{margin:0;background:#090b10;color:#e8edf5}}
main{{max-width:1500px;margin:auto;padding:28px}}
h1{{font-size:24px;margin:0 0 8px}}p{{color:#aeb8c7;max-width:1050px}}
.controls{{position:sticky;top:0;z-index:2;background:#090b10e8;padding:12px 0}}
select{{background:#161d28;color:#e8edf5;border:1px solid #40506a;border-radius:6px;padding:8px}}
.card{{background:#121722;border:1px solid #293241;border-radius:12px;margin:24px 0;overflow:hidden}}
header{{display:flex;gap:24px;align-items:baseline;padding:14px 18px;border-bottom:1px solid #293241}}
header span{{font-size:12px;color:#b9c5d6}}
.diptych{{display:grid;grid-template-columns:minmax(280px,0.9fr) minmax(480px,1.4fr);gap:0}}
.diptych img{{width:100%;height:420px;object-fit:contain;background:#0c0e13}}
@media(max-width:900px){{.diptych{{grid-template-columns:1fr}}header{{display:block}}}}
</style></head><body><main>
<h1>Dragon Morton graph-shape exemplars</h1>
<p>Each diptych places the terminal coefficient-field
export beside the support occupancy of its Morton prefix tree. Exemplars are selected by
farthest-point sampling over resolution, aspect ratio, active-leaf fraction,
majority-zero depth count, last branching depth, and serialization fragmentation.</p>
<div class="controls"><label>Support law <select id="policy">{policy_options}</select></label></div>
{''.join(cards)}
<script>
const policyData={serialized_policy_data};
document.querySelector("#policy").addEventListener("change", event=>{{
  const policy=event.target.value;
  document.querySelectorAll(".card").forEach(card=>{{
    const values=policyData[card.dataset.sample][policy];
    card.querySelector(".tree").src=values.tree;
    card.querySelector(".caption").textContent=values.caption;
  }});
}});
</script>
</main></body></html>"""
    path = viewer / "index.html"
    path.write_text(document)
    return path


def _merge(
    configuration_path: Path,
    shard_paths: tuple[Path, ...],
    *,
    output_directory: Path,
    device_name: str,
) -> Path:
    configuration = _configuration(configuration_path)
    shards = [
        json.loads(path.expanduser().resolve().read_text())
        for path in shard_paths
    ]
    records = sorted(
        (
            record
            for shard in shards
            for record in shard["records"]
        ),
        key=lambda record: int(record["sample_key"]),
    )
    aggregate = _aggregate(records)
    output_directory = output_directory.expanduser().resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    report = {
        "format": "dragon_morton_branching_report_v1",
        "configuration": str(configuration_path.expanduser().resolve()),
        "shards": [
            str(path.expanduser().resolve()) for path in shard_paths
        ],
        "aggregate": aggregate,
        "records": records,
    }
    report_path = output_directory / "branching_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    _write_summary_svg(
        aggregate,
        output_directory / "branching_pdf.svg",
        primary_policy=str(
            configuration["viewer"]["primary_policy"]
        ),
    )
    viewer_path = _write_viewer(
        records,
        configuration,
        output_directory,
        device_name=device_name,
    )
    manifest = {
        "report": str(report_path),
        "summary_figure": str(output_directory / "branching_pdf.svg"),
        "viewer": str(viewer_path),
        "sample_count": len(records),
    }
    manifest_path = output_directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path


def main() -> None:
    parser = ArgumentParser()
    subparsers = parser.add_subparsers(dest="operation", required=True)
    measure = subparsers.add_parser("measure")
    measure.add_argument("--config", type=Path, required=True)
    measure.add_argument("--device", required=True)
    measure.add_argument("--rank", type=int, required=True)
    measure.add_argument("--world-size", type=int, required=True)
    measure.add_argument("--output", type=Path, required=True)
    merge = subparsers.add_parser("merge")
    merge.add_argument("--config", type=Path, required=True)
    merge.add_argument("--shards", type=Path, nargs="+", required=True)
    merge.add_argument("--output-directory", type=Path, required=True)
    merge.add_argument("--device", required=True)
    arguments = parser.parse_args()
    if arguments.operation == "measure":
        result = _measure(
            arguments.config,
            device_name=arguments.device,
            rank=arguments.rank,
            world_size=arguments.world_size,
            output=arguments.output,
        )
    else:
        result = _merge(
            arguments.config,
            tuple(arguments.shards),
            output_directory=arguments.output_directory,
            device_name=arguments.device,
        )
    print(result)


if __name__ == "__main__":
    main()
