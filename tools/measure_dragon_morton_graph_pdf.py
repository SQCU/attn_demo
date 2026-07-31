"""Measure the graph-shaped Morton successor PDF and context model."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.morton_successor_graph import (  # noqa: E402
    literal_nonzero_bricks,
    rectangular_successor_graph,
    transition_statistics,
)
from src.data import open_source, prepare_batch  # noqa: E402


def _configuration(path: Path) -> dict[str, object]:
    return json.loads(path.expanduser().resolve().read_text())


def _tree_depth(configuration: dict[str, object]) -> int:
    source = configuration["source_config"]
    geometry = source["geometry"]
    maximum_coefficients = int(
        geometry["maximum_coefficients"]
    )
    maximum_axis_ratio = max(
        float(geometry["maximum_aspect_ratio"]),
        1.0 / float(geometry["minimum_aspect_ratio"]),
    )
    dimension_quantum = int(geometry["dimension_quantum"])
    maximum_axis = (
        math.ceil(
            math.sqrt(
                maximum_coefficients * maximum_axis_ratio
            )
            / dimension_quantum
        )
        * dimension_quantum
    )
    maximum_tile_axis = -(-maximum_axis // 4)
    return math.ceil(math.log2(max(1, maximum_tile_axis)))


def _empty_sections(
    tree_depth: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.zeros(
            4**depth,
            4,
            dtype=torch.int64,
            device=device,
        )
        for depth in range(tree_depth)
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
    tree_depth = _tree_depth(configuration)
    nonzero_counts = _empty_sections(tree_depth, device=device)
    valid_counts = _empty_sections(tree_depth, device=device)
    train_unigrams = torch.zeros(
        tree_depth,
        16,
        dtype=torch.int64,
        device=device,
    )
    train_transitions = torch.zeros(
        tree_depth,
        16,
        16,
        dtype=torch.int64,
        device=device,
    )
    eval_unigrams = torch.zeros_like(train_unigrams)
    eval_transitions = torch.zeros_like(train_transitions)
    with torch.no_grad():
        for completed, sample_key in enumerate(sample_keys, start=1):
            document = prepare_batch(source, (sample_key,)).document(0)
            graph = rectangular_successor_graph(
                literal_nonzero_bricks(document.bricks),
                coefficient_height=document.layout.height,
                coefficient_width=document.layout.width,
                tree_depth=tree_depth,
            )
            for depth, (nonzero, valid) in enumerate(
                zip(graph.nonzero, graph.valid)
            ):
                nonzero_counts[depth].add_(nonzero)
                valid_counts[depth].add_(valid)
            unigrams, transitions = transition_statistics(graph)
            if int(sample_key) % 5:
                train_unigrams.add_(unigrams)
                train_transitions.add_(transitions)
            else:
                eval_unigrams.add_(unigrams)
                eval_transitions.add_(transitions)
            if completed % 16 == 0 or completed == len(sample_keys):
                print(
                    json.dumps(
                        {
                            "rank": rank,
                            "completed": completed,
                            "assigned": len(sample_keys),
                            "last_sample_key": sample_key,
                        }
                    ),
                    flush=True,
                )
    result = {
        "format": "dragon_morton_successor_graph_shard_v1",
        "configuration": str(
            configuration_path.expanduser().resolve()
        ),
        "rank": rank,
        "world_size": world_size,
        "sample_count": len(sample_keys),
        "tree_depth": tree_depth,
        "nonzero_counts": tuple(
            values.cpu() for values in nonzero_counts
        ),
        "valid_counts": tuple(
            values.cpu() for values in valid_counts
        ),
        "train_unigrams": train_unigrams.cpu(),
        "train_transitions": train_transitions.cpu(),
        "eval_unigrams": eval_unigrams.cpu(),
        "eval_transitions": eval_transitions.cpu(),
    }
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f"{output.suffix}.pending")
    torch.save(result, temporary)
    temporary.replace(output)
    return output


def _smoothed_probabilities(
    counts: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    values = counts.to(torch.float64) + alpha
    return values / values.sum(dim=-1, keepdim=True)


def _cross_entropy(
    counts: torch.Tensor,
    probabilities: torch.Tensor,
) -> tuple[float, int]:
    event_count = int(counts.sum().item())
    bits = -(
        counts.to(torch.float64)
        * probabilities.log2()
    ).sum()
    return (
        float(bits.item() / event_count)
        if event_count
        else 0.0,
        event_count,
    )


def _context_report(
    train_unigrams: torch.Tensor,
    train_transitions: torch.Tensor,
    eval_unigrams: torch.Tensor,
    eval_transitions: torch.Tensor,
    *,
    alpha: float,
) -> dict[str, object]:
    sections = []
    total_unigram_bits = 0.0
    total_conditional_bits = 0.0
    total_events = 0
    for depth in range(train_unigrams.shape[0]):
        unigram_probability = _smoothed_probabilities(
            train_unigrams[depth],
            alpha,
        )
        conditional_probability = _smoothed_probabilities(
            train_transitions[depth],
            alpha,
        )
        unigram_bits, unigram_events = _cross_entropy(
            eval_unigrams[depth],
            unigram_probability,
        )
        conditional_bits, conditional_events = _cross_entropy(
            eval_transitions[depth],
            conditional_probability,
        )
        event_count = min(unigram_events, conditional_events)
        eval_context_counts = eval_transitions[depth].sum(dim=-1)
        unseen_context_events = int(
            eval_context_counts[
                train_transitions[depth].sum(dim=-1) == 0
            ].sum().item()
        )
        total_unigram_bits += unigram_bits * event_count
        total_conditional_bits += conditional_bits * event_count
        total_events += event_count
        sections.append(
            {
                "depth": depth,
                "heldout_events": event_count,
                "unigram_bits_per_code": unigram_bits,
                "previous_code_bits_per_code": conditional_bits,
                "unigram_bits_per_valid_successor": (
                    unigram_bits / 4.0
                ),
                "previous_code_bits_per_valid_successor": (
                    conditional_bits / 4.0
                ),
                "context_gain_bits_per_code": (
                    unigram_bits - conditional_bits
                ),
                "heldout_savings_bits": (
                    (unigram_bits - conditional_bits)
                    * event_count
                ),
                "unseen_previous_code_fraction": (
                    unseen_context_events / event_count
                    if event_count
                    else 0.0
                ),
                "unigram_perplexity": 2.0**unigram_bits,
                "previous_code_perplexity": (
                    2.0**conditional_bits
                ),
                "unigram_nll_nats": (
                    unigram_bits * event_count * math.log(2.0)
                ),
                "previous_code_nll_nats": (
                    conditional_bits
                    * event_count
                    * math.log(2.0)
                ),
                "unigram_probability": (
                    unigram_probability.tolist()
                ),
                "previous_code_probability": (
                    conditional_probability.tolist()
                ),
            }
        )
    return {
        "train_split": "sample_key modulo 5 in {1,2,3,4}",
        "eval_split": "sample_key modulo 5 equals 0",
        "dirichlet_alpha": alpha,
        "heldout_events": total_events,
        "unigram_bits_per_code": (
            total_unigram_bits / total_events
            if total_events
            else 0.0
        ),
        "previous_code_bits_per_code": (
            total_conditional_bits / total_events
            if total_events
            else 0.0
        ),
        "context_gain_bits_per_code": (
            (total_unigram_bits - total_conditional_bits)
            / total_events
            if total_events
            else 0.0
        ),
        "unigram_bits_per_valid_successor": (
            total_unigram_bits / total_events / 4.0
            if total_events
            else 0.0
        ),
        "previous_code_bits_per_valid_successor": (
            total_conditional_bits / total_events / 4.0
            if total_events
            else 0.0
        ),
        "heldout_savings_bits": (
            total_unigram_bits - total_conditional_bits
        ),
        "unigram_perplexity": (
            2.0 ** (total_unigram_bits / total_events)
            if total_events
            else 1.0
        ),
        "previous_code_perplexity": (
            2.0 ** (total_conditional_bits / total_events)
            if total_events
            else 1.0
        ),
        "unigram_nll_nats": total_unigram_bits * math.log(2.0),
        "previous_code_nll_nats": (
            total_conditional_bits * math.log(2.0)
        ),
        "sections": sections,
    }


def _color(probability: float) -> str:
    red = round(14 + 60 * probability)
    green = round(18 + 200 * probability)
    blue = round(26 + 225 * probability)
    return f"rgb({red},{green},{blue})"


def _binned_probability(
    nonzero: np.ndarray,
    valid: np.ndarray,
    bins: int,
) -> np.ndarray:
    parent_count = nonzero.shape[0]
    bin_count = min(parent_count, bins)
    output = np.full(
        (bin_count, 4),
        np.nan,
        dtype=np.float64,
    )
    for index in range(bin_count):
        start = index * parent_count // bin_count
        stop = (index + 1) * parent_count // bin_count
        numerator = nonzero[start:stop].sum(axis=0)
        denominator = valid[start:stop].sum(axis=0)
        output[index] = np.divide(
            numerator,
            denominator,
            out=np.full(4, np.nan, dtype=np.float64),
            where=denominator != 0,
        )
    return output


def _write_section_svg(
    depth: int,
    nonzero: np.ndarray,
    valid: np.ndarray,
    destination: Path,
) -> None:
    probabilities = _binned_probability(nonzero, valid, 1024)
    width = 1260
    height = 250
    left = 180
    plot_width = 1040
    cell_width = plot_width / probabilities.shape[0]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0c0e13"/>',
        '<style>text{font-family:ui-monospace,monospace;fill:#e8edf5}</style>',
        f'<text x="20" y="28" font-size="18">section d={depth}; '
        f'{nonzero.shape[0]:,} parents × 4 ordered successors</text>',
    ]
    for child in range(4):
        y = 48 + child * 45
        lines.append(
            f'<text x="20" y="{y + 25}" font-size="14">'
            f'successor {child}</text>'
        )
        for index, probability in enumerate(
            probabilities[:, child]
        ):
            color = (
                "#0c0e13"
                if math.isnan(float(probability))
                else _color(float(probability))
            )
            lines.append(
                f'<rect x="{left + index * cell_width:.3f}" '
                f'y="{y}" width="{cell_width + 0.2:.3f}" '
                f'height="34" fill="{color}"/>'
            )
    lines.append(
        '<text x="180" y="242" font-size="11">'
        'parent Morton ordinal →; dark=zero probability, cyan=nonzero probability'
        "</text>"
    )
    lines.append("</svg>")
    destination.write_text("\n".join(lines))


def _write_summary_svg(
    graph_sections: list[dict[str, object]],
    context: dict[str, object],
    destination: Path,
) -> None:
    width = 1260
    height = 760
    colors = ("#62d7ff", "#8ce68b", "#ffcc66", "#ff7894")
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0c0e13"/>',
        '<style>text{font-family:ui-monospace,monospace;fill:#e8edf5}'
        '.panel{fill:#141922}</style>',
        '<text x="44" y="45" font-size="25">Dragon Morton successor '
        "nonzero PDF</text>",
        '<rect class="panel" x="45" y="75" width="1170" height="300" rx="8"/>',
        '<text x="70" y="110" font-size="17">elementwise graph PDF, '
        "summarized by successor slot</text>",
    ]
    plot_left, plot_top, plot_width, plot_height = 90, 135, 1080, 200
    for child in range(4):
        values = [
            float(section["successor_probability"][child])
            for section in graph_sections
        ]
        maximum = max(1, len(values) - 1)
        points = " ".join(
            f"{plot_left + index * plot_width / maximum:.2f},"
            f"{plot_top + (1.0 - value) * plot_height:.2f}"
            for index, value in enumerate(values)
        )
        lines.append(
            f'<polyline points="{points}" fill="none" '
            f'stroke="{colors[child]}" stroke-width="3"/>'
        )
        lines.append(
            f'<text x="{100 + child * 250}" y="360" '
            f'font-size="13">successor {child}</text>'
        )
    lines.extend(
        (
            '<rect class="panel" x="45" y="405" width="1170" '
            'height="300" rx="8"/>',
            '<text x="70" y="440" font-size="17">held-out successor-code '
            "likelihood by section</text>",
        )
    )
    sections = context["sections"]
    values_by_model = (
        (
            "unigram P(m|d)",
            [float(row["unigram_bits_per_code"]) for row in sections],
            "#ffcc66",
        ),
        (
            "context P(m|previous,d)",
            [
                float(row["previous_code_bits_per_code"])
                for row in sections
            ],
            "#62d7ff",
        ),
    )
    maximum_bits = max(
        1.0,
        *(
            value
            for _, values, _ in values_by_model
            for value in values
        ),
    )
    for label, values, color in values_by_model:
        maximum = max(1, len(values) - 1)
        points = " ".join(
            f"{90 + index * 1080 / maximum:.2f},"
            f"{475 + value / maximum_bits * 170:.2f}"
            for index, value in enumerate(values)
        )
        lines.append(
            f'<polyline points="{points}" fill="none" '
            f'stroke="{color}" stroke-width="3"/>'
        )
    lines.extend(
        (
            '<text x="90" y="685" font-size="13">yellow: unigram; '
            "cyan: previous-code conditional</text>",
            f'<text x="700" y="685" font-size="13">overall gain: '
            f'{float(context["context_gain_bits_per_code"]):.6f} '
            "bits/code</text>",
            "</svg>",
        )
    )
    destination.write_text("\n".join(lines))


def _write_viewer(
    section_assets: list[str],
    output_directory: Path,
) -> Path:
    options = "".join(
        f'<option value="{depth}">section {depth}</option>'
        for depth in range(len(section_assets))
    )
    assets = json.dumps(section_assets).replace("</", "<\\/")
    document = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Morton successor graph PDF</title><style>
:root{{color-scheme:dark;font-family:ui-monospace,monospace}}
body{{margin:0;background:#090b10;color:#e8edf5}}
main{{max-width:1320px;margin:auto;padding:28px}}
select{{background:#161d28;color:#e8edf5;padding:8px}}
img{{width:100%;margin-top:20px;background:#0c0e13}}
</style></head><body><main>
<h1>Graph-shaped Morton successor nonzero PDF</h1>
<p>The horizontal axis is parent Morton ordinal. The four rows are the ordered
successor slots. Every pixel is an elementwise probability from the same graph
coordinate; no parent or successor identity is collapsed.</p>
<label>k-tree section <select id="section">{options}</select></label>
<img id="graph" src="{section_assets[0]}">
<script>const assets={assets};const picker=document.querySelector("#section");
picker.addEventListener("change",()=>document.querySelector("#graph").src=assets[picker.value]);
</script></main></body></html>"""
    destination = output_directory / "index.html"
    destination.write_text(document)
    return destination


def _merge(
    shard_paths: tuple[Path, ...],
    *,
    output_directory: Path,
) -> Path:
    shards = [
        torch.load(
            path.expanduser().resolve(),
            map_location="cpu",
            weights_only=False,
        )
        for path in shard_paths
    ]
    tree_depth = int(shards[0]["tree_depth"])
    nonzero_counts = tuple(
        sum(
            (
                shard["nonzero_counts"][depth]
                for shard in shards
            ),
            torch.zeros_like(shards[0]["nonzero_counts"][depth]),
        )
        for depth in range(tree_depth)
    )
    valid_counts = tuple(
        sum(
            (
                shard["valid_counts"][depth]
                for shard in shards
            ),
            torch.zeros_like(shards[0]["valid_counts"][depth]),
        )
        for depth in range(tree_depth)
    )
    train_unigrams = sum(
        (shard["train_unigrams"] for shard in shards),
        torch.zeros_like(shards[0]["train_unigrams"]),
    )
    train_transitions = sum(
        (shard["train_transitions"] for shard in shards),
        torch.zeros_like(shards[0]["train_transitions"]),
    )
    eval_unigrams = sum(
        (shard["eval_unigrams"] for shard in shards),
        torch.zeros_like(shards[0]["eval_unigrams"]),
    )
    eval_transitions = sum(
        (shard["eval_transitions"] for shard in shards),
        torch.zeros_like(shards[0]["eval_transitions"]),
    )
    output_directory = output_directory.expanduser().resolve()
    sections_directory = output_directory / "sections"
    viewer_directory = output_directory / "viewer"
    sections_directory.mkdir(parents=True, exist_ok=True)
    viewer_directory.mkdir(parents=True, exist_ok=True)
    graph_sections = []
    section_assets = []
    for depth, (nonzero, valid) in enumerate(
        zip(nonzero_counts, valid_counts)
    ):
        nonzero_array = nonzero.numpy()
        valid_array = valid.numpy()
        probability = np.divide(
            nonzero_array,
            valid_array,
            out=np.full_like(
                nonzero_array,
                np.nan,
                dtype=np.float32,
            ),
            where=valid_array != 0,
        )
        np.savez_compressed(
            sections_directory / f"section_{depth:02d}.npz",
            nonzero_count=nonzero_array,
            valid_count=valid_array,
            probability=probability,
        )
        valid_by_child = valid_array.sum(axis=0)
        nonzero_by_child = nonzero_array.sum(axis=0)
        successor_probability = np.divide(
            nonzero_by_child,
            valid_by_child,
            out=np.full(4, np.nan, dtype=np.float64),
            where=valid_by_child != 0,
        )
        graph_sections.append(
            {
                "depth": depth,
                "shape": list(nonzero_array.shape),
                "nonzero_count": nonzero_by_child.tolist(),
                "valid_count": valid_by_child.tolist(),
                "successor_probability": (
                    successor_probability.tolist()
                ),
                "data": f"sections/section_{depth:02d}.npz",
            }
        )
        asset_name = f"section_{depth:02d}.svg"
        _write_section_svg(
            depth,
            nonzero_array,
            valid_array,
            viewer_directory / asset_name,
        )
        section_assets.append(asset_name)
    context = _context_report(
        train_unigrams,
        train_transitions,
        eval_unigrams,
        eval_transitions,
        alpha=0.5,
    )
    report = {
        "format": "dragon_morton_successor_graph_pdf_v1",
        "sample_count": sum(
            int(shard["sample_count"]) for shard in shards
        ),
        "definition": (
            "section[d][parent_morton_ordinal][successor_slot] is the "
            "probability that the complete successor subtree contains at "
            "least one coefficient exactly unequal to zero"
        ),
        "tree_depth": tree_depth,
        "sections": graph_sections,
        "context_model": context,
    }
    report_path = output_directory / "graph_pdf_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    context_path = output_directory / "context_model.json"
    context_path.write_text(json.dumps(context, indent=2))
    summary_path = output_directory / "graph_pdf.svg"
    _write_summary_svg(graph_sections, context, summary_path)
    viewer_path = _write_viewer(
        section_assets,
        viewer_directory,
    )
    manifest = {
        "report": str(report_path),
        "summary_figure": str(summary_path),
        "graph_viewer": str(viewer_path),
        "context_model": str(context_path),
        "sample_count": report["sample_count"],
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
    merge.add_argument("--shards", type=Path, nargs="+", required=True)
    merge.add_argument("--output-directory", type=Path, required=True)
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
            tuple(arguments.shards),
            output_directory=arguments.output_directory,
        )
    print(result)


if __name__ == "__main__":
    main()
