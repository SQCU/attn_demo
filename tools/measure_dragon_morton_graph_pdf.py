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
    brick_maximum_magnitude,
    epsilon_transition_statistics,
    predict_successor_graph,
    rectangular_successor_magnitude_graph,
    successor_codes,
)
from codec.morton_graph_visualization import (  # noqa: E402
    write_successor_prediction_panels,
)
from src.data import open_source, prepare_batch  # noqa: E402
from src.data.export import write_png  # noqa: E402
from src.terminal_host import (  # noqa: E402
    terminal_host_array,
    terminal_host_tensor,
    terminal_host_values,
)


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
    leading_shape: tuple[int, ...] = (),
    dtype: torch.dtype = torch.int64,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.zeros(
            *leading_shape,
            4**depth,
            4,
            dtype=dtype,
            device=device,
        )
        for depth in range(tree_depth)
    )


def _document_magnitude_graph(
    document: object,
    tree_depth: int,
) -> object:
    document_rms = document.bricks.float().square().mean().sqrt()
    return rectangular_successor_magnitude_graph(
        brick_maximum_magnitude(
            document.bricks.float()
        ).div(document_rms),
        coefficient_height=document.layout.height,
        coefficient_width=document.layout.width,
        tree_depth=tree_depth,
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
    epsilon_values = torch.tensor(
        configuration["epsilon_values"],
        dtype=torch.float32,
        device=device,
    )
    epsilon_count = int(epsilon_values.numel())
    tree_depth = _tree_depth(configuration)
    nonzero_counts = _empty_sections(
        tree_depth,
        leading_shape=(epsilon_count,),
        dtype=torch.int32,
        device=device,
    )
    valid_counts = _empty_sections(tree_depth, device=device)
    train_unigrams = torch.zeros(
        epsilon_count,
        tree_depth,
        16,
        dtype=torch.int64,
        device=device,
    )
    train_transitions = torch.zeros(
        epsilon_count,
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
            magnitude_graph = _document_magnitude_graph(
                document,
                tree_depth,
            )
            for depth, (magnitude, valid) in enumerate(
                zip(
                    magnitude_graph.magnitude,
                    magnitude_graph.valid,
                )
            ):
                nonzero_counts[depth].add_(
                    magnitude.unsqueeze(0).gt(
                        epsilon_values[:, None, None]
                    )
                )
                valid_counts[depth].add_(valid)
            unigrams, transitions = epsilon_transition_statistics(
                magnitude_graph,
                epsilon_values,
            )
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
        "format": "dragon_morton_successor_graph_epsilon_shard_v2",
        "configuration": str(
            configuration_path.expanduser().resolve()
        ),
        "rank": rank,
        "world_size": world_size,
        "sample_count": len(sample_keys),
        "tree_depth": tree_depth,
        "epsilon_values": terminal_host_tensor(epsilon_values),
        "nonzero_counts": tuple(
            terminal_host_tensor(values) for values in nonzero_counts
        ),
        "valid_counts": tuple(
            terminal_host_tensor(values) for values in valid_counts
        ),
        "train_unigrams": terminal_host_tensor(train_unigrams),
        "train_transitions": terminal_host_tensor(train_transitions),
        "eval_unigrams": terminal_host_tensor(eval_unigrams),
        "eval_transitions": terminal_host_tensor(eval_transitions),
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
    epsilon: float,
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
        f'ε={epsilon:g} × document RMS; '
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
        'parent Morton ordinal →; dark=dead probability, cyan=live probability'
        "</text>"
    )
    lines.append("</svg>")
    destination.write_text("\n".join(lines))


def _write_summary_svg(
    graph_sections: list[dict[str, object]],
    context_models: list[dict[str, object]],
    epsilon_values: list[float],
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
        "survival field</text>",
        '<rect class="panel" x="45" y="75" width="1170" height="300" rx="8"/>',
        '<text x="70" y="110" font-size="17">P(subtree maximum &gt; ε), '
        "summarized across successor slots</text>",
    ]
    plot_left, plot_top, plot_width, plot_height = 90, 135, 1080, 200
    selected_epsilon_indices = sorted(
        {
            0,
            len(epsilon_values) // 4,
            len(epsilon_values) // 2,
            3 * len(epsilon_values) // 4,
            len(epsilon_values) - 1,
        }
    )
    palette = ("#62d7ff", "#8ce68b", "#ffcc66", "#ff7894", "#c9a7ff")
    for color_index, epsilon_index in enumerate(selected_epsilon_indices):
        values = [
            float(
                np.nanmean(
                    np.asarray(
                        section["successor_probability"][epsilon_index],
                        dtype=np.float64,
                    )
                )
            )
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
            f'stroke="{palette[color_index]}" stroke-width="3"/>'
        )
        lines.append(
            f'<text x="{80 + color_index * 225}" y="360" '
            f'font-size="13">ε={epsilon_values[epsilon_index]:g}</text>'
        )
    lines.extend(
        (
            '<rect class="panel" x="45" y="405" width="1170" '
            'height="300" rx="8"/>',
            '<text x="70" y="440" font-size="17">held-out previous-code '
            "model across ε</text>",
        )
    )
    values_by_model = (
        (
            "unigram P(m|d,ε)",
            [
                float(row["unigram_bits_per_code"])
                for row in context_models
            ],
            "#ffcc66",
        ),
        (
            "context P(m|previous,d,ε)",
            [
                float(row["previous_code_bits_per_code"])
                for row in context_models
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
            f"{475 + (1.0 - value / maximum_bits) * 170:.2f}"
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
            '<text x="700" y="685" font-size="13">horizontal axis: '
            "increasing ε → increasing sparsity</text>",
            "</svg>",
        )
    )
    destination.write_text("\n".join(lines))


def _write_viewer(
    section_assets: list[list[str]],
    epsilon_values: list[float],
    output_directory: Path,
) -> Path:
    options = "".join(
        f'<option value="{depth}">section {depth}</option>'
        for depth in range(len(section_assets))
    )
    epsilon_options = "".join(
        f'<option value="{index}">ε={value:g} × RMS</option>'
        for index, value in enumerate(epsilon_values)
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
<h1>Graph-shaped Morton successor ε-survival field</h1>
<p>The horizontal axis is parent Morton ordinal. The four rows are the ordered
successor slots. Every pixel is an elementwise probability from the same graph
coordinate; no parent or successor identity is collapsed. Increasing ε follows
one coherent survival process because all views threshold the same measured
subtree maximum.</p>
<label>epsilon <select id="epsilon">{epsilon_options}</select></label>
<label>k-tree section <select id="section">{options}</select></label>
<img id="graph" src="{section_assets[0][0]}">
<script>const assets={assets};
const section=document.querySelector("#section");
const epsilon=document.querySelector("#epsilon");
const update=()=>document.querySelector("#graph").src=
  assets[section.value][epsilon.value];
section.addEventListener("change",update);
epsilon.addEventListener("change",update);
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
    epsilon_values = [
        float(value)
        for value in shards[0]["epsilon_values"].tolist()
    ]
    epsilon_count = len(epsilon_values)
    nonzero_counts = tuple(
        sum(
            (
                shard["nonzero_counts"][depth].to(torch.int64)
                for shard in shards
            ),
            torch.zeros_like(
                shards[0]["nonzero_counts"][depth],
                dtype=torch.int64,
            ),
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
        nonzero_array = terminal_host_array(nonzero)
        valid_array = terminal_host_array(valid)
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
            epsilon_values=np.asarray(
                epsilon_values,
                dtype=np.float32,
            ),
            nonzero_count=nonzero_array,
            valid_count=valid_array,
            probability=probability,
        )
        valid_by_child = valid_array.sum(axis=0)
        nonzero_by_child = nonzero_array.sum(axis=1)
        successor_probability = np.divide(
            nonzero_by_child,
            valid_by_child[None, :],
            out=np.full(
                (epsilon_count, 4),
                np.nan,
                dtype=np.float64,
            ),
            where=valid_by_child[None, :] != 0,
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
        depth_assets = []
        for epsilon_index, epsilon in enumerate(epsilon_values):
            asset_name = (
                f"section_{depth:02d}_epsilon_"
                f"{epsilon_index:02d}.svg"
            )
            _write_section_svg(
                depth,
                epsilon,
                nonzero_array[epsilon_index],
                valid_array,
                viewer_directory / asset_name,
            )
            depth_assets.append(asset_name)
        section_assets.append(depth_assets)
    context_models = []
    for epsilon_index, epsilon in enumerate(epsilon_values):
        context = _context_report(
            train_unigrams[epsilon_index],
            train_transitions[epsilon_index],
            eval_unigrams[epsilon_index],
            eval_transitions[epsilon_index],
            alpha=0.5,
        )
        context["epsilon"] = epsilon
        context_models.append(context)
    report = {
        "format": "dragon_morton_successor_graph_epsilon_pdf_v2",
        "sample_count": sum(
            int(shard["sample_count"]) for shard in shards
        ),
        "epsilon_values": epsilon_values,
        "epsilon_units": "document coefficient RMS",
        "definition": (
            "section[d][parent_morton_ordinal][successor_slot] is the "
            "probability that the complete successor subtree contains at "
            "least one coefficient whose absolute value exceeds epsilon "
            "times that document's coefficient RMS"
        ),
        "tree_depth": tree_depth,
        "sections": graph_sections,
        "context_models": context_models,
    }
    report_path = output_directory / "graph_pdf_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    context_path = output_directory / "context_models.json"
    context_path.write_text(json.dumps(context_models, indent=2))
    summary_path = output_directory / "graph_pdf.svg"
    _write_summary_svg(
        graph_sections,
        context_models,
        epsilon_values,
        summary_path,
    )
    viewer_path = _write_viewer(
        section_assets,
        epsilon_values,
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


def _model_tensors(
    report: dict[str, object],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    unigram = torch.tensor(
        [
            [
                section["unigram_probability"]
                for section in model["sections"]
            ]
            for model in report["context_models"]
        ],
        dtype=torch.float32,
        device=device,
    )
    conditional = torch.tensor(
        [
            [
                section["previous_code_probability"]
                for section in model["sections"]
            ]
            for model in report["context_models"]
        ],
        dtype=torch.float32,
        device=device,
    )
    return unigram, conditional


def _score(
    configuration_path: Path,
    report_path: Path,
    *,
    device_name: str,
    rank: int,
    world_size: int,
    output: Path,
) -> Path:
    configuration = _configuration(configuration_path)
    report = json.loads(
        report_path.expanduser().resolve().read_text()
    )
    sampling = configuration["sampling"]
    sample_start = int(sampling["sample_key_start"])
    sample_count = int(sampling["sample_count"])
    heldout_keys = tuple(
        sample_start + index
        for index in range(sample_count)
        if (sample_start + index) % 5 == 0
    )
    sample_keys = heldout_keys[rank::world_size]
    device = torch.device(device_name)
    source = open_source(
        str(configuration["source"]),
        config=configuration["source_config"],
        device=device,
    )
    epsilon_values = torch.tensor(
        report["epsilon_values"],
        dtype=torch.float32,
        device=device,
    )
    unigram_probability, conditional_probability = _model_tensors(
        report,
        device,
    )
    tree_depth = int(report["tree_depth"])
    records = []
    with torch.no_grad():
        for completed, sample_key in enumerate(sample_keys, start=1):
            document = prepare_batch(source, (sample_key,)).document(0)
            magnitude_graph = _document_magnitude_graph(
                document,
                tree_depth,
            )
            epsilon_count = int(epsilon_values.numel())
            epsilon_indices = torch.arange(
                epsilon_count,
                dtype=torch.int64,
                device=device,
            )
            epsilon_unigram_bits = torch.zeros(
                epsilon_count,
                dtype=torch.float32,
                device=device,
            )
            epsilon_conditional_bits = torch.zeros_like(
                epsilon_unigram_bits
            )
            epsilon_events = torch.zeros(
                epsilon_count,
                dtype=torch.int64,
                device=device,
            )
            epsilon_transition_count = torch.zeros_like(
                epsilon_events
            )
            epsilon_depth_bits = torch.zeros(
                epsilon_count,
                tree_depth,
                dtype=torch.float32,
                device=device,
            )
            epsilon_depth_events = torch.zeros(
                epsilon_count,
                tree_depth,
                dtype=torch.int64,
                device=device,
            )
            leaf_magnitude = magnitude_graph.magnitude[-1]
            leaf_valid = magnitude_graph.valid[-1]
            for depth, (magnitude, valid) in enumerate(
                zip(
                    magnitude_graph.magnitude,
                    magnitude_graph.valid,
                )
            ):
                codes = successor_codes(
                    magnitude.unsqueeze(0).gt(
                        epsilon_values[:, None, None]
                    )
                )
                complete_codes = codes[:, valid.all(dim=-1)]
                previous = complete_codes[:, :-1]
                current = complete_codes[:, 1:]
                section_events = int(current.shape[1])
                section_unigram_bits = -unigram_probability[
                    epsilon_indices[:, None],
                    depth,
                    current,
                ].log2().sum(dim=-1)
                section_conditional_bits = -conditional_probability[
                    epsilon_indices[:, None],
                    depth,
                    previous,
                    current,
                ].log2().sum(dim=-1)
                epsilon_unigram_bits.add_(
                    section_unigram_bits
                )
                epsilon_conditional_bits.add_(
                    section_conditional_bits
                )
                epsilon_events.add_(section_events)
                epsilon_transition_count.add_(
                    previous.ne(current).sum(dim=-1)
                )
                epsilon_depth_bits[:, depth] = (
                    section_conditional_bits
                )
                epsilon_depth_events[:, depth] = section_events
            live_count = (
                leaf_magnitude[None, :, :]
                .gt(epsilon_values[:, None, None])
                .logical_and(leaf_valid[None, :, :])
                .sum(dim=(1, 2))
            )
            valid_count = leaf_valid.sum()
            epsilon_live_fraction = (
                live_count.to(torch.float32).div(valid_count)
            )
            epsilon_transition_fraction = (
                epsilon_transition_count.to(torch.float32)
                .div(epsilon_events)
            )
            records.append(
                {
                    "sample_key": int(sample_key),
                    "height": int(document.layout.height),
                    "width": int(document.layout.width),
                    "coefficient_count": int(
                        document.layout.coefficient_count
                    ),
                    "source_parameters": terminal_host_values(
                        document.source_parameters.float()
                    ),
                    "unigram_bits": (
                        terminal_host_values(epsilon_unigram_bits)
                    ),
                    "conditional_bits": (
                        terminal_host_values(epsilon_conditional_bits)
                    ),
                    "events": terminal_host_values(epsilon_events),
                    "live_fraction": (
                        terminal_host_values(epsilon_live_fraction)
                    ),
                    "transition_fraction": (
                        terminal_host_values(epsilon_transition_fraction)
                    ),
                    "depth_conditional_bits": (
                        terminal_host_values(epsilon_depth_bits)
                    ),
                    "depth_events": (
                        terminal_host_values(epsilon_depth_events)
                    ),
                }
            )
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
        "format": "dragon_morton_successor_perplexity_shard_v2",
        "configuration": str(
            configuration_path.expanduser().resolve()
        ),
        "report": str(report_path.expanduser().resolve()),
        "rank": rank,
        "world_size": world_size,
        "sample_count": len(records),
        "epsilon_values": [
            float(value) for value in terminal_host_values(epsilon_values)
        ],
        "records": records,
    }
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f"{output.suffix}.pending")
    temporary.write_text(json.dumps(result, separators=(",", ":")))
    temporary.replace(output)
    return output


def _standard_scores(values: np.ndarray) -> np.ndarray:
    return (
        values - values.mean(axis=0, keepdims=True)
    ) / np.maximum(
        values.std(axis=0, keepdims=True),
        1e-12,
    )


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_centered = left - left.mean()
    right_centered = right - right.mean()
    denominator = math.sqrt(
        float(np.square(left_centered).sum())
        * float(np.square(right_centered).sum())
    )
    return (
        float(
            (left_centered * right_centered).sum()
            / denominator
        )
        if denominator
        else 0.0
    )


def _threshold_path_indices(
    mean_live_fraction: np.ndarray,
    targets: tuple[float, ...],
) -> list[tuple[float, int]]:
    selected = []
    for target in targets:
        candidates = np.flatnonzero(
            mean_live_fraction <= target
        )
        index = (
            int(candidates[0])
            if candidates.size
            else len(mean_live_fraction) - 1
        )
        if not selected or selected[-1][1] != index:
            selected.append((target, index))
    return selected


def _semantic_label(
    feature_names: tuple[str, ...],
    feature_scores: np.ndarray,
) -> str:
    index = int(np.abs(feature_scores).argmax())
    direction = "high" if feature_scores[index] >= 0 else "low"
    return f"{direction}_{feature_names[index]}"


def _write_outlier_viewer(
    records: list[dict[str, object]],
    selected_indices: list[int],
    configuration: dict[str, object],
    epsilon_values: np.ndarray,
    path_indices: list[tuple[float, int]],
    *,
    output_directory: Path,
    device_name: str,
) -> Path:
    viewer = output_directory / "outlier_viewer"
    assets = viewer / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    source = open_source(
        str(configuration["source"]),
        config=configuration["source_config"],
        device=torch.device(device_name),
    )
    path_colors = (
        "#62d7ff",
        "#8ce68b",
        "#ffcc66",
        "#ff7894",
        "#c9a7ff",
        "#f29e5b",
        "#7ee8d1",
    )
    cards = []
    arc_offsets = (34, 14, 2, 14, 34, 54, 70)
    with torch.no_grad():
        for card_index, record_index in enumerate(selected_indices):
            record = records[record_index]
            sample_key = int(record["sample_key"])
            document = prepare_batch(source, (sample_key,)).document(0)
            original_name = (
                f"outlier_{card_index:02d}_{sample_key}_original.png"
            )
            write_png(
                document.bricks,
                document.layout,
                assets / original_name,
            )
            document_rms = (
                document.bricks.float().square().mean().sqrt()
            )
            path_items = []
            for path_position, (target, epsilon_index) in enumerate(
                path_indices
            ):
                epsilon = float(epsilon_values[epsilon_index])
                threshold = document_rms * epsilon
                retained = document.bricks * document.bricks.abs().gt(
                    threshold
                )
                image_name = (
                    f"outlier_{card_index:02d}_{sample_key}_"
                    f"epsilon_{epsilon_index:02d}.png"
                )
                write_png(
                    retained,
                    document.layout,
                    assets / image_name,
                )
                color = path_colors[
                    path_position % len(path_colors)
                ]
                offset = arc_offsets[
                    min(path_position, len(arc_offsets) - 1)
                ]
                live = float(
                    record["live_fraction"][epsilon_index]
                )
                path_items.append(
                    '<figure style="'
                    f'--path-color:{color};--arc-offset:{offset}px">'
                    f'<img src="assets/{image_name}">'
                    f"<figcaption>target p≤{target:g}<br>"
                    f"ε={epsilon:g}; live={live:.4f}</figcaption>"
                    "</figure>"
                )
            cards.append(
                '<article><header>'
                f'<b>sample {sample_key}</b> · '
                f'{record["width"]}×{record["height"]} · '
                f'{record["semantic_label"]} · '
                f'max z={float(record["maximum_surprisal_z"]):.3f}'
                '</header><div class="diptych">'
                f'<figure class="reference"><img src="assets/{original_name}">'
                "<figcaption>unthresholded coefficient field</figcaption>"
                '</figure><div class="path">'
                f'{"".join(path_items)}</div></div></article>'
            )
    document = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Morton ε-perplexity outliers</title><style>
:root{{color-scheme:dark;font-family:ui-monospace,SFMono-Regular,monospace}}
body{{margin:0;background:#090b10;color:#e8edf5}}
main{{max-width:1800px;margin:auto;padding:28px}}
p{{max-width:1200px;color:#aeb8c7}}
article{{background:#121722;border:1px solid #293241;border-radius:12px;
margin:28px 0;overflow:hidden}}
header{{padding:14px 18px;border-bottom:1px solid #293241}}
.diptych{{display:grid;grid-template-columns:300px 1fr;min-height:390px}}
figure{{margin:0}}img{{width:100%;height:270px;object-fit:contain;background:#0c0e13}}
figcaption{{font-size:11px;color:#b9c5d6;padding:7px}}
.reference{{border-right:1px solid #293241;padding:18px}}
.path{{display:flex;gap:10px;align-items:flex-start;padding:18px;overflow-x:auto}}
.path figure{{min-width:190px;transform:translateY(var(--arc-offset));
border-top:4px solid var(--path-color);background:#0c0e13}}
.path figure img{{height:220px}}
@media(max-width:900px){{.diptych{{grid-template-columns:1fr}}}}
</style></head><body><main>
<h1>Held-out Morton support-perplexity outliers</h1>
<p>Left: the unthresholded coefficient-field export. Right: one coherent
ε-survival path, color-coded from dense to sparse. Each ε is the first fitted
threshold reaching the displayed corpus mean top-p live-block target. High
perplexity means the ordered successor-mask transitions were surprising under
the fitted dragon model at that ε; it is not a perceptual quality score.</p>
{''.join(cards)}
</main></body></html>"""
    destination = viewer / "index.html"
    destination.write_text(document)
    return destination


def _analyze(
    configuration_path: Path,
    report_path: Path,
    score_paths: tuple[Path, ...],
    *,
    output_directory: Path,
    device_name: str,
) -> Path:
    configuration = _configuration(configuration_path)
    report = json.loads(
        report_path.expanduser().resolve().read_text()
    )
    shards = [
        json.loads(path.expanduser().resolve().read_text())
        for path in score_paths
    ]
    records = sorted(
        (
            record
            for shard in shards
            for record in shard["records"]
        ),
        key=lambda record: int(record["sample_key"]),
    )
    epsilon_values = np.asarray(
        report["epsilon_values"],
        dtype=np.float64,
    )
    conditional_bits = np.asarray(
        [record["conditional_bits"] for record in records],
        dtype=np.float64,
    )
    unigram_bits = np.asarray(
        [record["unigram_bits"] for record in records],
        dtype=np.float64,
    )
    events = np.asarray(
        [record["events"] for record in records],
        dtype=np.float64,
    )
    bits_per_code = conditional_bits / np.maximum(events, 1.0)
    unigram_bits_per_code = unigram_bits / np.maximum(events, 1.0)
    perplexity = np.exp2(bits_per_code)
    live_fraction = np.asarray(
        [record["live_fraction"] for record in records],
        dtype=np.float64,
    )
    transition_fraction = np.asarray(
        [record["transition_fraction"] for record in records],
        dtype=np.float64,
    )
    area = np.asarray(
        [record["coefficient_count"] for record in records],
        dtype=np.float64,
    )
    aspect = np.asarray(
        [
            float(record["width"]) / float(record["height"])
            for record in records
        ],
        dtype=np.float64,
    )
    surprisal_z = _standard_scores(bits_per_code)
    modeled_epsilon_indices = np.flatnonzero(
        epsilon_values > 0.0
    )
    maximum_surprisal_z = surprisal_z[
        :,
        modeled_epsilon_indices,
    ].max(axis=1)
    peak_epsilon_indices = modeled_epsilon_indices[
        surprisal_z[:, modeled_epsilon_indices].argmax(axis=1)
    ]
    feature_names = (
        "live_support",
        "morton_fragmentation",
        "document_area",
        "aspect_extremity",
    )
    live_fraction_z = _standard_scores(live_fraction)
    transition_fraction_z = _standard_scores(
        transition_fraction
    )
    area_z = _standard_scores(np.log(area)[:, None])[:, 0]
    aspect_z = _standard_scores(
        np.abs(np.log(aspect))[:, None]
    )[:, 0]
    selected_count = int(
        configuration["viewer"]["perplexity_outlier_count"]
    )
    selected_indices = np.argsort(maximum_surprisal_z)[
        -selected_count:
    ][::-1].tolist()
    for index, record in enumerate(records):
        peak_epsilon_index = int(peak_epsilon_indices[index])
        record["maximum_surprisal_z"] = float(
            maximum_surprisal_z[index]
        )
        record["semantic_label"] = _semantic_label(
            feature_names,
            np.asarray(
                (
                    live_fraction_z[index, peak_epsilon_index],
                    transition_fraction_z[
                        index,
                        peak_epsilon_index,
                    ],
                    area_z[index],
                    aspect_z[index],
                )
            ),
        )
    mean_live_fraction = live_fraction.mean(axis=0)
    targets = tuple(
        float(value)
        for value in configuration["viewer"]["top_p_live_fractions"]
    )
    path_indices = _threshold_path_indices(
        mean_live_fraction,
        targets,
    )
    epsilon_rows = []
    for epsilon_index, epsilon in enumerate(epsilon_values):
        score = bits_per_code[:, epsilon_index]
        epsilon_rows.append(
            {
                "epsilon": float(epsilon),
                "mean_live_fraction": float(
                    mean_live_fraction[epsilon_index]
                ),
                "mean_bits_per_code": float(score.mean()),
                "median_bits_per_code": float(
                    np.median(score)
                ),
                "q95_bits_per_code": float(
                    np.quantile(score, 0.95)
                ),
                "q99_bits_per_code": float(
                    np.quantile(score, 0.99)
                ),
                "mean_perplexity": float(
                    perplexity[:, epsilon_index].mean()
                ),
                "unigram_mean_bits_per_code": float(
                    unigram_bits_per_code[:, epsilon_index].mean()
                ),
                "correlation_with_live_fraction": _correlation(
                    score,
                    live_fraction[:, epsilon_index],
                ),
                "correlation_with_transition_fraction": _correlation(
                    score,
                    transition_fraction[:, epsilon_index],
                ),
                "correlation_with_log_area": _correlation(
                    score,
                    np.log(area),
                ),
                "correlation_with_aspect_extremity": _correlation(
                    score,
                    np.abs(np.log(aspect)),
                ),
            }
        )
    outliers = []
    for index in selected_indices:
        record = records[index]
        peak_epsilon_index = int(peak_epsilon_indices[index])
        outliers.append(
            {
                "sample_key": int(record["sample_key"]),
                "width": int(record["width"]),
                "height": int(record["height"]),
                "semantic_label": record["semantic_label"],
                "maximum_surprisal_z": float(
                    maximum_surprisal_z[index]
                ),
                "peak_epsilon": float(
                    epsilon_values[peak_epsilon_index]
                ),
                "peak_bits_per_code": float(
                    bits_per_code[index, peak_epsilon_index]
                ),
                "peak_perplexity": float(
                    perplexity[index, peak_epsilon_index]
                ),
                "peak_live_fraction": float(
                    live_fraction[index, peak_epsilon_index]
                ),
                "peak_transition_fraction": float(
                    transition_fraction[index, peak_epsilon_index]
                ),
            }
        )
    outliers_by_epsilon = []
    per_epsilon_count = min(12, len(records))
    for epsilon_index, epsilon in enumerate(epsilon_values):
        ranked = np.argsort(surprisal_z[:, epsilon_index])[
            -per_epsilon_count:
        ][::-1]
        epsilon_outliers = []
        for index in ranked:
            feature_scores = np.asarray(
                (
                    live_fraction_z[index, epsilon_index],
                    transition_fraction_z[index, epsilon_index],
                    area_z[index],
                    aspect_z[index],
                )
            )
            epsilon_outliers.append(
                {
                    "sample_key": int(records[index]["sample_key"]),
                    "surprisal_z": float(
                        surprisal_z[index, epsilon_index]
                    ),
                    "bits_per_code": float(
                        bits_per_code[index, epsilon_index]
                    ),
                    "perplexity": float(
                        perplexity[index, epsilon_index]
                    ),
                    "live_fraction": float(
                        live_fraction[index, epsilon_index]
                    ),
                    "transition_fraction": float(
                        transition_fraction[index, epsilon_index]
                    ),
                    "semantic_label": _semantic_label(
                        feature_names,
                        feature_scores,
                    ),
                }
            )
        outliers_by_epsilon.append(
            {
                "epsilon": float(epsilon),
                "outliers": epsilon_outliers,
            }
        )
    output_directory = output_directory.expanduser().resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    viewer_path = _write_outlier_viewer(
        records,
        selected_indices,
        configuration,
        epsilon_values,
        path_indices,
        output_directory=output_directory,
        device_name=device_name,
    )
    analysis = {
        "format": "dragon_morton_successor_perplexity_analysis_v2",
        "fit_document_count": int(
            report["sample_count"] * 4 // 5
        ),
        "heldout_document_count": len(records),
        "semantic_scope": (
            "perplexity is the held-out geometric mean inverse "
            "probability of ordered four-bit successor-presence codes "
            "under P(mask_t | mask_t-1, depth, epsilon)"
        ),
        "epsilon_units": report["epsilon_units"],
        "epsilon_statistics": epsilon_rows,
        "top_p_epsilon_path": [
            {
                "target_live_fraction": target,
                "epsilon": float(epsilon_values[index]),
                "achieved_mean_live_fraction": float(
                    mean_live_fraction[index]
                ),
            }
            for target, index in path_indices
        ],
        "outliers": outliers,
        "outliers_by_epsilon": outliers_by_epsilon,
        "viewer": str(viewer_path),
    }
    analysis_path = output_directory / "perplexity_analysis.json"
    analysis_path.write_text(json.dumps(analysis, indent=2))
    manifest = {
        "graph_report": str(report_path.expanduser().resolve()),
        "perplexity_analysis": str(analysis_path),
        "outlier_viewer": str(viewer_path),
        "fit_document_count": analysis["fit_document_count"],
        "heldout_document_count": len(records),
    }
    manifest_path = output_directory / "perplexity_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path


def _overlay_metrics(
    prediction: object,
    depth: int,
) -> dict[str, float]:
    probability = prediction.probability[depth]
    observed = prediction.observed[depth]
    finite = probability.isfinite()
    modeled_probability = probability[finite]
    modeled_observed = observed[finite].to(probability.dtype)
    difference = modeled_observed - modeled_probability
    return {
        "observed_live_fraction": float(
            modeled_observed.mean().item()
        ),
        "predicted_live_fraction": float(
            modeled_probability.mean().item()
        ),
        "mean_absolute_mismatch": float(
            difference.abs().mean().item()
        ),
        "root_mean_square_mismatch": float(
            difference.square().mean().sqrt().item()
        ),
        "underprediction": float(
            difference.clamp_min(0).mean().item()
        ),
        "overprediction": float(
            difference.clamp_max(0).abs().mean().item()
        ),
        "modeled_edges": int(finite.sum().item()),
    }


def _write_prediction_viewer(
    assets: dict[str, object],
    epsilon_values: list[float],
    depths: tuple[int, ...],
    destination: Path,
) -> Path:
    sample_keys = tuple(assets)
    sample_options = "".join(
        f'<option value="{sample_key}">sample {sample_key}</option>'
        for sample_key in sample_keys
    )
    epsilon_options = "".join(
        f'<option value="{index}">ε={epsilon_values[index]:g} × RMS</option>'
        for index in sorted(
            {
                int(index)
                for sample in assets.values()
                for index in sample["epsilon"]
            }
        )
    )
    depth_options = "".join(
        f'<option value="{depth}">depth {depth}</option>'
        for depth in depths
    )
    serialized = json.dumps(
        assets,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    first_sample = sample_keys[0]
    first_epsilon = next(iter(assets[first_sample]["epsilon"]))
    first_depth = next(
        iter(assets[first_sample]["epsilon"][first_epsilon])
    )
    first = assets[first_sample]["epsilon"][first_epsilon][
        first_depth
    ]
    document = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Input-specific Morton quadtree prediction</title><style>
:root{{color-scheme:dark;font-family:ui-monospace,SFMono-Regular,monospace}}
body{{margin:0;background:#090b10;color:#e8edf5}}
main{{max-width:1900px;margin:auto;padding:28px}}
p{{max-width:1300px;color:#aeb8c7}}
.controls{{position:sticky;top:0;z-index:4;background:#090b10ee;
padding:12px 0;display:flex;gap:18px;align-items:center;flex-wrap:wrap}}
select,input{{background:#161d28;color:#e8edf5;border:1px solid #40506a;
border-radius:6px;padding:8px}}
.panels{{display:grid;grid-template-columns:repeat(4,minmax(260px,1fr));gap:12px}}
figure{{margin:0;background:#121722;border:1px solid #293241;border-radius:10px;
overflow:hidden}}figure img{{width:100%;height:430px;object-fit:contain;
background:#0c0e13;image-rendering:auto}}
figcaption{{padding:10px 12px;color:#b9c5d6}}
.overlay{{position:relative;height:430px;background:#0c0e13}}
.overlay img{{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}}
.metrics{{margin-top:14px;background:#121722;border:1px solid #293241;
border-radius:10px;padding:14px;white-space:pre-wrap}}
.legend{{display:flex;gap:22px;font-size:12px;color:#b9c5d6;margin:12px 0}}
.swatch{{display:inline-block;width:12px;height:12px;margin-right:5px}}
@media(max-width:1200px){{.panels{{grid-template-columns:repeat(2,1fr)}}}}
@media(max-width:700px){{.panels{{grid-template-columns:1fr}}}}
</style></head><body><main>
<h1>Input-specific Morton quadtree prediction and mismatch</h1>
<p>The source SDF reconstruction is shown beside the coefficient-quadtree
support graph. Graph coordinates are wavelet-coefficient table coordinates,
not raster-pixel coordinates. Prediction is the child-live marginal induced
by P(mask<sub>t</sub> | mask<sub>t−1</sub>, depth, ε). Signed mismatch is
observed minus predicted: magenta marks underprediction of live support and
blue marks overprediction.</p>
<div class="controls">
<label>input <select id="sample">{sample_options}</select></label>
<label>epsilon <select id="epsilon">{epsilon_options}</select></label>
<label>tree section <select id="depth">{depth_options}</select></label>
<label>mismatch opacity <input id="opacity" type="range" min="0" max="1"
step="0.01" value="0.8"></label>
</div>
<div class="legend">
<span><i class="swatch" style="background:#4be1aa"></i>observed live</span>
<span><i class="swatch" style="background:#62d7ff"></i>predicted live</span>
<span><i class="swatch" style="background:#ff5a96"></i>missed live support</span>
<span><i class="swatch" style="background:#508cff"></i>false live prediction</span>
</div>
<div class="panels">
<figure><img id="source" src="{assets[first_sample]["source"]}">
<figcaption>terminal SDF coefficient reconstruction</figcaption></figure>
<figure><img id="observed" src="{first["observed"]}">
<figcaption>observed live successor nodes</figcaption></figure>
<figure><img id="probability" src="{first["probability"]}">
<figcaption>predicted live probability</figcaption></figure>
<figure><div class="overlay"><img id="overlayProbability"
src="{first["probability"]}"><img id="error" src="{first["signed_error"]}"
style="opacity:.8"></div><figcaption>prediction + signed mismatch overlay</figcaption></figure>
</div>
<div class="metrics" id="metrics"></div>
<script>
const assets={serialized};
const sample=document.querySelector("#sample");
const epsilon=document.querySelector("#epsilon");
const depth=document.querySelector("#depth");
const error=document.querySelector("#error");
const update=()=>{{
  const item=assets[sample.value].epsilon[epsilon.value][depth.value];
  document.querySelector("#source").src=assets[sample.value].source;
  document.querySelector("#observed").src=item.observed;
  document.querySelector("#probability").src=item.probability;
  document.querySelector("#overlayProbability").src=item.probability;
  error.src=item.signed_error;
  document.querySelector("#metrics").textContent=
    JSON.stringify(item.metrics,null,2);
}};
sample.addEventListener("change",update);
epsilon.addEventListener("change",update);
depth.addEventListener("change",update);
document.querySelector("#opacity").addEventListener("input",
  event=>error.style.opacity=event.target.value);
update();
</script></main></body></html>"""
    destination.write_text(document)
    return destination


def _overlay(
    configuration_path: Path,
    report_path: Path,
    *,
    sample_keys: tuple[int, ...],
    epsilon_indices: tuple[int, ...],
    depths: tuple[int, ...],
    device_name: str,
    display_side: int,
    output_directory: Path,
) -> Path:
    configuration = _configuration(configuration_path)
    report = json.loads(
        report_path.expanduser().resolve().read_text()
    )
    device = torch.device(device_name)
    source = open_source(
        str(configuration["source"]),
        config=configuration["source_config"],
        device=device,
    )
    epsilon_values = [
        float(value) for value in report["epsilon_values"]
    ]
    unigram_probability, conditional_probability = _model_tensors(
        report,
        device,
    )
    tree_depth = int(report["tree_depth"])
    output_directory = output_directory.expanduser().resolve()
    assets_directory = output_directory / "assets"
    assets_directory.mkdir(parents=True, exist_ok=True)
    assets = {}
    with torch.no_grad():
        for sample_key in sample_keys:
            document = prepare_batch(source, (sample_key,)).document(0)
            source_name = f"sample_{sample_key}_source.png"
            write_png(
                document.bricks,
                document.layout,
                assets_directory / source_name,
            )
            magnitude_graph = _document_magnitude_graph(
                document,
                tree_depth,
            )
            epsilon_assets = {}
            for epsilon_index in epsilon_indices:
                epsilon = torch.tensor(
                    epsilon_values[epsilon_index],
                    dtype=torch.float32,
                    device=device,
                )
                prediction = predict_successor_graph(
                    magnitude_graph,
                    epsilon,
                    unigram_probability[epsilon_index],
                    conditional_probability[epsilon_index],
                )
                depth_assets = {}
                for depth in depths:
                    stem = (
                        f"sample_{sample_key}_epsilon_"
                        f"{epsilon_index:02d}_depth_{depth:02d}"
                    )
                    panels = write_successor_prediction_panels(
                        prediction,
                        depth,
                        assets_directory,
                        stem,
                        display_side=display_side,
                    )
                    depth_assets[str(depth)] = {
                        name: f"assets/{filename}"
                        for name, filename in panels.items()
                    }
                    depth_assets[str(depth)]["metrics"] = (
                        _overlay_metrics(prediction, depth)
                    )
                epsilon_assets[str(epsilon_index)] = depth_assets
            assets[str(sample_key)] = {
                "source": f"assets/{source_name}",
                "epsilon": epsilon_assets,
            }
            print(
                json.dumps(
                    {
                        "sample_key": sample_key,
                        "completed": len(assets),
                        "assigned": len(sample_keys),
                    }
                ),
                flush=True,
            )
    viewer_path = _write_prediction_viewer(
        assets,
        epsilon_values,
        depths,
        output_directory / "index.html",
    )
    report_output = {
        "format": "input_specific_morton_successor_prediction_v1",
        "model_report": str(report_path.expanduser().resolve()),
        "sample_keys": list(sample_keys),
        "epsilon_indices": list(epsilon_indices),
        "epsilon_values": [
            epsilon_values[index] for index in epsilon_indices
        ],
        "depths": list(depths),
        "coordinate_system": (
            "2-D wavelet coefficient-table quadtree; not raster pixels"
        ),
        "prediction": (
            "marginal successor liveness induced by "
            "P(current_mask | previous_mask, depth, epsilon)"
        ),
        "signed_mismatch": "observed liveness minus predicted probability",
        "assets": assets,
        "viewer": str(viewer_path),
    }
    output_path = output_directory / "overlay_report.json"
    output_path.write_text(json.dumps(report_output, indent=2))
    return output_path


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
    score = subparsers.add_parser("score")
    score.add_argument("--config", type=Path, required=True)
    score.add_argument("--report", type=Path, required=True)
    score.add_argument("--device", required=True)
    score.add_argument("--rank", type=int, required=True)
    score.add_argument("--world-size", type=int, required=True)
    score.add_argument("--output", type=Path, required=True)
    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--config", type=Path, required=True)
    analyze.add_argument("--report", type=Path, required=True)
    analyze.add_argument(
        "--score-shards",
        type=Path,
        nargs="+",
        required=True,
    )
    analyze.add_argument("--output-directory", type=Path, required=True)
    analyze.add_argument("--device", required=True)
    overlay = subparsers.add_parser("overlay")
    overlay.add_argument("--config", type=Path, required=True)
    overlay.add_argument("--report", type=Path, required=True)
    overlay.add_argument(
        "--sample-keys",
        type=int,
        nargs="+",
        required=True,
    )
    overlay.add_argument(
        "--epsilon-indices",
        type=int,
        nargs="+",
        required=True,
    )
    overlay.add_argument(
        "--depths",
        type=int,
        nargs="+",
        required=True,
    )
    overlay.add_argument("--device", required=True)
    overlay.add_argument(
        "--display-side",
        type=int,
        required=True,
    )
    overlay.add_argument(
        "--output-directory",
        type=Path,
        required=True,
    )
    arguments = parser.parse_args()
    if arguments.operation == "measure":
        result = _measure(
            arguments.config,
            device_name=arguments.device,
            rank=arguments.rank,
            world_size=arguments.world_size,
            output=arguments.output,
        )
    elif arguments.operation == "merge":
        result = _merge(
            tuple(arguments.shards),
            output_directory=arguments.output_directory,
        )
    elif arguments.operation == "score":
        result = _score(
            arguments.config,
            arguments.report,
            device_name=arguments.device,
            rank=arguments.rank,
            world_size=arguments.world_size,
            output=arguments.output,
        )
    elif arguments.operation == "analyze":
        result = _analyze(
            arguments.config,
            arguments.report,
            tuple(arguments.score_shards),
            output_directory=arguments.output_directory,
            device_name=arguments.device,
        )
    else:
        result = _overlay(
            arguments.config,
            arguments.report,
            sample_keys=tuple(arguments.sample_keys),
            epsilon_indices=tuple(arguments.epsilon_indices),
            depths=tuple(arguments.depths),
            device_name=arguments.device,
            display_side=arguments.display_side,
            output_directory=arguments.output_directory,
        )
    print(result)


if __name__ == "__main__":
    main()
