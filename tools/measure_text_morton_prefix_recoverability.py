#!/usr/bin/env python
"""Measure text semantics in exact Haar/Morton coefficient truncations.

This program never constructs or executes a network. It obtains coefficient
documents and scale/Morton chunks from the authoritative spectral
autoencoding data module, zeros untransmitted coefficient rows, and crosses
the terminal export boundary only for OCR and evidence images.

Two serializations are compared at the same count of transmitted model rows:

* ``dense_prefix`` is the current value-blind scale-major/Morton-minor prefix;
* ``energy_foveated`` is an oracle upper bound which keeps the approximation
  frame and selects the remaining rows by coefficient energy, then emits the
  selected rows in canonical scale/Morton order.

The oracle does not prescribe an encoder. It measures whether an explicit
support-event stream could avoid spending rate on empty spatial coverage.
"""

from argparse import ArgumentParser
from collections.abc import Mapping
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import tiktoken
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.terminal_host import terminal_host_array  # noqa: E402

from codec.morton_successor_graph import (  # noqa: E402
    brick_maximum_magnitude,
    rectangular_successor_magnitude_graph,
    successor_codes,
)
from codec.text_ocr_metrics import (  # noqa: E402
    normalized_text,
    ocr,
    sequence_recovery,
    terminal_image,
)
from src.data import (  # noqa: E402
    CoefficientBatch,
    PreparedSpectralAutoencoding,
    SpectralDecoderGeometry,
    open_spectral_autoencoding_data_module,
    reconstruct_spectral_patches,
)
from src.data.export import (  # noqa: E402
    export_array,
    export_morton_chunk_prefix_arrays,
)
from src.data.morton import plane_order  # noqa: E402


REPORT_FORMAT = "tinystories_haar_morton_prefix_recoverability_v1"


def _merge(
    base: Mapping[str, object],
    override: Mapping[str, object],
) -> dict[str, object]:
    merged = dict(base)
    for name, value in override.items():
        previous = merged.get(name)
        if name == "data" and isinstance(value, Mapping) and "source" in value:
            merged[name] = value
        elif isinstance(previous, Mapping) and isinstance(value, Mapping):
            merged[name] = _merge(previous, value)
        else:
            merged[name] = value
    return merged


def _configuration(path: Path) -> dict[str, object]:
    path = path.expanduser().resolve()
    values = json.loads(path.read_text())
    experiment_path = values.pop("experiment_configuration", None)
    if experiment_path is not None:
        reference = Path(str(experiment_path))
        if not reference.is_absolute():
            reference = ROOT / reference
        values = _merge(_configuration(reference), values)
    model_path = values.pop("model_configuration", None)
    if model_path is not None:
        reference = Path(str(model_path))
        if not reference.is_absolute():
            reference = ROOT / reference
        model = dict(json.loads(reference.read_text())["model"])
        model.update(values.get("model", {}))
        values["model"] = model
    return values


def _scale_boundaries(scale_values: tuple[torch.Tensor, ...]) -> tuple[int, ...]:
    boundaries = []
    total = 0
    for values in scale_values:
        total += int(values.shape[0])
        boundaries.append(total)
    return tuple(boundaries)


def _row_energy(prepared: PreparedSpectralAutoencoding) -> torch.Tensor:
    encoder_tensors, training_context = prepared
    scale_values = encoder_tensors[0]
    scale_validity = cast(
        tuple[torch.Tensor, ...],
        training_context["scale_validity"],
    )
    rows = []
    for values, validity in zip(
        scale_values,
        scale_validity,
    ):
        rows.append(
            values.float().square().mul(validity).sum(dim=-1)
        )
    return torch.cat(tuple(rows))


def _foveated_values(
    prepared: PreparedSpectralAutoencoding,
    budget: int,
) -> tuple[torch.Tensor, ...]:
    values = prepared[0][0]
    total = sum(int(scale.shape[0]) for scale in values)
    live_budget = min(max(int(budget), 0), total)
    energy = _row_energy(prepared)
    approximation_count = int(values[0].shape[0])
    selected = torch.zeros(total, dtype=torch.bool, device=energy.device)
    approximation_live = min(live_budget, approximation_count)
    selected[:approximation_live] = True
    remaining = live_budget - approximation_live
    if remaining:
        detail_order = energy[approximation_count:].argsort(descending=True)
        selected[approximation_count + detail_order[:remaining]] = True
    output = []
    start = 0
    for scale in values:
        stop = start + int(scale.shape[0])
        output.append(scale * selected[start:stop, None])
        start = stop
    return tuple(output)


def _foveated_array(
    prepared: PreparedSpectralAutoencoding,
    budget: int,
) -> np.ndarray:
    geometry = cast(
        SpectralDecoderGeometry,
        prepared[1]["decoder_geometry"],
    )
    reconstruction = reconstruct_spectral_patches(
        _foveated_values(prepared, budget),
        geometry,
    ).document(0)
    return export_array(reconstruction.bricks, reconstruction.layout)


def _ocr_row(
    array: np.ndarray,
    *,
    reference_tokens: list[int],
    source_tokens: list[int],
    tokenizer: object,
    analysis: Mapping[str, object],
) -> tuple[dict[str, object], Image.Image]:
    image = terminal_image(array)
    text = ocr(
        image,
        executable=str(analysis["tesseract_executable"]),
        page_segmentation_mode=int(analysis["page_segmentation_mode"]),
        timeout_seconds=float(analysis["ocr_timeout_seconds"]),
    )
    tokens = tokenizer.encode(text)
    return (
        {
            "ocr_text": text,
            "ocr_bpe_tokens": len(tokens),
            "reference_bpe_recovery": sequence_recovery(
                reference_tokens,
                tokens,
            ),
            "source_bpe_recovery": sequence_recovery(source_tokens, tokens),
        },
        image,
    )


def _dense_arrays(
    prepared: PreparedSpectralAutoencoding,
    budgets: tuple[int, ...],
) -> dict[int, np.ndarray]:
    geometry = cast(
        SpectralDecoderGeometry,
        prepared[1]["decoder_geometry"],
    )
    arrays = export_morton_chunk_prefix_arrays(
        prepared[0][0],
        geometry,
        budgets,
    )
    return {
        budget: array
        for budget, array in zip(budgets, arrays)
    }


def _refinement_budgets(
    rows: dict[int, dict[str, object]],
    thresholds: tuple[float, ...],
) -> tuple[int, ...]:
    measured = sorted(rows)
    additions = set()
    for threshold in thresholds:
        crossing = next(
            (
                budget
                for budget in measured
                if float(rows[budget]["reference_bpe_recovery"]) >= threshold
            ),
            None,
        )
        if crossing is not None:
            prior = max(
                (
                    budget
                    for budget in measured
                    if budget < crossing
                ),
                default=0,
            )
            additions.update(range(prior + 1, crossing))
    return tuple(sorted(additions.difference(rows)))


def _measure_policy(
    task: PreparedSpectralAutoencoding,
    budgets: tuple[int, ...],
    *,
    policy: str,
    reference_tokens: list[int],
    source_tokens: list[int],
    tokenizer: object,
    analysis: Mapping[str, object],
) -> tuple[dict[int, dict[str, object]], dict[int, Image.Image]]:
    rows = {}
    images = {}
    arrays = (
        _dense_arrays(task, budgets)
        if policy == "dense_prefix"
        else {
            budget: _foveated_array(task, budget)
            for budget in budgets
        }
    )
    for budget in budgets:
        row, image = _ocr_row(
            arrays[budget],
            reference_tokens=reference_tokens,
            source_tokens=source_tokens,
            tokenizer=tokenizer,
            analysis=analysis,
        )
        rows[budget] = row
        images[budget] = image
    thresholds = tuple(
        float(value) for value in analysis["recovery_thresholds"]
    )
    refinements = _refinement_budgets(rows, thresholds)
    refined_arrays = (
        _dense_arrays(task, refinements)
        if policy == "dense_prefix" and refinements
        else {
            budget: _foveated_array(task, budget)
            for budget in refinements
        }
    )
    for budget in refinements:
        row, image = _ocr_row(
            refined_arrays[budget],
            reference_tokens=reference_tokens,
            source_tokens=source_tokens,
            tokenizer=tokenizer,
            analysis=analysis,
        )
        rows[budget] = row
        images[budget] = image
    return rows, images


def _earliest(
    rows: dict[int, dict[str, object]],
    threshold: float,
) -> int | None:
    return next(
        (
            budget
            for budget in sorted(rows)
            if float(rows[budget]["reference_bpe_recovery"]) >= threshold
        ),
        None,
    )


def _depth_rows(
    boundaries: tuple[int, ...],
    rows: dict[int, dict[str, object]],
) -> list[dict[str, object]]:
    return [
        {
            "haar_depth": depth,
            "morton_rows": budget,
            **rows[budget],
        }
        for depth, budget in enumerate(boundaries)
    ]


def _graph_model(report: Mapping[str, object]) -> tuple[torch.Tensor, torch.Tensor]:
    unigram = torch.tensor(
        [
            [section["unigram_probability"] for section in model["sections"]]
            for model in report["context_models"]
        ],
        dtype=torch.float64,
    )
    conditional = torch.tensor(
        [
            [
                section["previous_code_probability"]
                for section in model["sections"]
            ]
            for model in report["context_models"]
        ],
        dtype=torch.float64,
    )
    return unigram, conditional


def _offline_support_geometry_diagnostic(
    document: object,
    report: Mapping[str, object],
) -> list[dict[str, object]]:
    epsilon = torch.tensor(report["epsilon_values"], dtype=torch.float32)
    unigram, conditional = _graph_model(report)
    rms = document.bricks.float().square().mean().sqrt()
    graph = rectangular_successor_magnitude_graph(
        brick_maximum_magnitude(document.bricks.float()).div(rms),
        coefficient_height=document.layout.height,
        coefficient_width=document.layout.width,
        tree_depth=int(report["tree_depth"]),
    )
    total_bits = torch.zeros(epsilon.shape[0], dtype=torch.float64)
    total_events = torch.zeros(epsilon.shape[0], dtype=torch.int64)
    live = graph.magnitude[-1][None].gt(epsilon[:, None, None])
    valid_leaf = graph.valid[-1][None]
    for depth, (magnitude, valid) in enumerate(
        zip(graph.magnitude, graph.valid)
    ):
        codes = successor_codes(
            magnitude.unsqueeze(0).gt(epsilon[:, None, None])
        )
        complete = codes[:, valid.all(dim=-1)]
        previous = complete[:, :-1]
        current = complete[:, 1:]
        epsilon_index = torch.arange(epsilon.shape[0])[:, None]
        total_bits.add_(
            -conditional[
                epsilon_index,
                depth,
                previous,
                current,
            ].log2().sum(dim=-1)
        )
        total_events.add_(int(current.shape[1]))
    bits_per_event = total_bits / total_events.clamp_min(1)
    live_fraction = live.logical_and(valid_leaf).sum(dim=(1, 2)).float()
    live_fraction.div_(valid_leaf.sum())
    return [
        {
            "epsilon_relative_to_document_rms": float(epsilon[index]),
            "live_leaf_fraction": float(live_fraction[index]),
            "conditional_bits_per_successor_code": float(bits_per_event[index]),
            "conditional_perplexity": float(torch.exp2(bits_per_event[index])),
            "event_count": int(total_events[index]),
        }
        for index in range(epsilon.shape[0])
    ]


def _fit(image: Image.Image, width: int, height: int) -> Image.Image:
    scale = min(width / image.width, height / image.height)
    fitted = image.resize(
        (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        ),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", (width, height), "#11151b")
    canvas.paste(
        fitted,
        ((width - fitted.width) // 2, (height - fitted.height) // 2),
    )
    return canvas


def _write_evidence(
    destination: Path,
    *,
    reference: Image.Image,
    boundaries: tuple[int, ...],
    requested_vbr_capacities: tuple[tuple[int, int], ...],
    dense_rows: dict[int, dict[str, object]],
    dense_images: dict[int, Image.Image],
    sparse_rows: dict[int, dict[str, object]],
    sparse_images: dict[int, Image.Image],
) -> None:
    width = 360
    image_height = 230
    caption_height = 48
    panels = [("exact coefficient reference", reference)]
    for depth, budget in enumerate(boundaries):
        panels.append(
            (
                f"complete Haar depth {depth} · {budget} rows · "
                f"OCR {dense_rows[budget]['reference_bpe_recovery']:.2f}",
                dense_images[budget],
            )
        )
    for requested, budget in requested_vbr_capacities:
        rate = (
            f"requested {requested}, effective {budget}"
            if requested != budget
            else f"requested/effective {budget}"
        )
        panels.extend(
            (
                (
                    f"dense · {rate} rows · "
                    f"OCR {dense_rows[budget]['reference_bpe_recovery']:.2f}",
                    dense_images[budget],
                ),
                (
                    f"foveated oracle · {rate} rows · "
                    f"OCR {sparse_rows[budget]['reference_bpe_recovery']:.2f}",
                    sparse_images[budget],
                ),
            )
        )
    columns = 3
    rows = math.ceil(len(panels) / columns)
    canvas = Image.new(
        "RGB",
        (columns * width, rows * (image_height + caption_height)),
        "#0a0d12",
    )
    draw = ImageDraw.Draw(canvas)
    for index, (caption, image) in enumerate(panels):
        x = (index % columns) * width
        y = (index // columns) * (image_height + caption_height)
        canvas.paste(_fit(image, width, image_height), (x, y))
        draw.text((x + 8, y + image_height + 8), caption, fill="#eef3fa")
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def _write_support_overlay(
    destination: Path,
    *,
    task: PreparedSpectralAutoencoding,
    reference: Image.Image,
    budgets: tuple[int, ...],
) -> None:
    scale_values = task[0][0]
    target = cast(CoefficientBatch, task[1]["target"])
    cells_per_patch = cast(tuple[int, ...], task[1]["cells_per_patch"])
    finest = scale_values[-1]
    finest_cells = int(cells_per_patch[-1])
    height = target.layouts[0].height // 2
    width = target.layouts[0].width // 2
    order, _ = plane_order(height, width, finest.device)
    energy = finest.float().square().sum(dim=-1)
    columns = len(budgets)
    tile_width = 260
    tile_height = 300
    canvas = Image.new("RGB", (columns * tile_width, tile_height), "#0a0d12")
    draw = ImageDraw.Draw(canvas)
    for column, total_budget in enumerate(budgets):
        detail_budget = max(
            0,
            min(
                int(finest.shape[0]),
                total_budget
                - sum(
                    int(values.shape[0])
                    for values in scale_values[:-1]
                ),
            ),
        )
        selected = torch.zeros(finest.shape[0], dtype=torch.bool)
        selected[energy.argsort(descending=True)[:detail_budget]] = True
        sequence = selected[:, None].expand(-1, finest_cells).reshape(-1)
        sequence = sequence[: height * width]
        plane = torch.zeros(height * width, dtype=torch.uint8)
        plane[order] = sequence.to(torch.uint8).mul(255)
        mask = Image.fromarray(
            terminal_host_array(plane.reshape(height, width)), mode="L"
        )
        mask = mask.resize(reference.size, Image.Resampling.NEAREST)
        overlay = Image.new("RGB", reference.size, "#ff365f")
        composed = Image.blend(reference, overlay, 0.62)
        display = reference.copy()
        display.paste(composed, mask=mask)
        canvas.paste(_fit(display, tile_width, 250), (column * tile_width, 0))
        draw.text(
            (column * tile_width + 8, 260),
            f"{total_budget} rows · {detail_budget} selected fine rows",
            fill="#eef3fa",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def _write_curve(destination: Path, documents: list[dict[str, object]]) -> None:
    policies = ("dense_prefix", "energy_foveated")
    colors = ("#ff6b6b", "#46d9a1")
    figure, axis = plt.subplots(figsize=(10, 5.8), constrained_layout=True)
    for policy, color in zip(policies, colors):
        budgets = sorted(
            set.intersection(
                *(
                    set(int(value) for value in document[policy]["rows"])
                    for document in documents
                )
            )
        )
        means = [
            float(
                np.mean(
                    [
                        document[policy]["rows"][str(budget)][
                            "reference_bpe_recovery"
                        ]
                        for document in documents
                    ]
                )
            )
            for budget in budgets
        ]
        axis.plot(budgets, means, label=policy, color=color, linewidth=2.6)
    boundaries = documents[0]["scale_boundaries"]
    for depth, boundary in enumerate(boundaries):
        axis.axvline(boundary, color="#8793a3", alpha=0.25, linewidth=1)
        axis.text(boundary, 0.02, f"d{depth}", rotation=90, fontsize=8)
    axis.set(
        xlabel="transmitted coefficient-patch rows",
        ylabel="mean OCR BPE recovery against exact reference",
        title="Exact coefficient serialization: dense prefix versus foveated support",
        xlim=(0, max(int(value) for value in boundaries)),
        ylim=(0, 1.02),
    )
    axis.grid(alpha=0.2)
    axis.legend()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def measure(configuration_path: Path) -> Path:
    configuration = _configuration(configuration_path)
    analysis = configuration["prefix_recoverability"]
    output = ROOT / str(analysis["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    model = configuration["model"]
    data_module = open_spectral_autoencoding_data_module(
        model_configuration=model,
        data_configuration=configuration["data"],
        device=torch.device("cpu"),
        model_dtype=torch.float32,
    )
    tokenizer = tiktoken.get_encoding(
        str(configuration["text_rate_evaluation"]["text_tokenizer"])
    )
    thresholds = tuple(
        float(value) for value in analysis["recovery_thresholds"]
    )
    graph_report = json.loads(
        (ROOT / str(analysis["epsilon_graph_report"])).read_text()
    )
    graph_analysis = json.loads(
        (ROOT / str(analysis["epsilon_graph_analysis"])).read_text()
    )
    documents = []
    for document_index, sample_key in enumerate(analysis["sample_keys"]):
        task = data_module.prepare((int(sample_key),))
        target_batch = cast(CoefficientBatch, task[1]["target"])
        target = target_batch.document(0)
        reference = terminal_image(export_array(target.bricks, target.layout))
        reference_text = ocr(
            reference,
            executable=str(analysis["tesseract_executable"]),
            page_segmentation_mode=int(analysis["page_segmentation_mode"]),
            timeout_seconds=float(analysis["ocr_timeout_seconds"]),
        )
        source_text = normalized_text(str(target.source_parameters.text))
        reference_tokens = tokenizer.encode(reference_text)
        source_tokens = tokenizer.encode(source_text)
        boundaries = _scale_boundaries(task[0][0])
        total = boundaries[-1]
        stride = int(analysis["prefix_stride"])
        requested_vbr_capacities = tuple(
            (
                int(value),
                min(total, int(value)),
            )
            for value in analysis["requested_vbr_capacities"]
        )
        evidence_budgets = tuple(
            sorted(
                {
                    effective
                    for _, effective in requested_vbr_capacities
                }
            )
        )
        budgets = tuple(
            sorted(
                set(range(0, total + 1, stride))
                | set(boundaries)
                | set(evidence_budgets)
                | {total}
            )
        )
        dense_rows, dense_images = _measure_policy(
            task,
            budgets,
            policy="dense_prefix",
            reference_tokens=reference_tokens,
            source_tokens=source_tokens,
            tokenizer=tokenizer,
            analysis=analysis,
        )
        sparse_rows, sparse_images = _measure_policy(
            task,
            budgets,
            policy="energy_foveated",
            reference_tokens=reference_tokens,
            source_tokens=source_tokens,
            tokenizer=tokenizer,
            analysis=analysis,
        )
        if document_index < int(analysis["evidence_sample_count"]):
            evidence_path = output / f"view_{document_index:02d}_{sample_key}_prefixes.png"
            _write_evidence(
                evidence_path,
                reference=reference,
                boundaries=boundaries,
                requested_vbr_capacities=requested_vbr_capacities,
                dense_rows=dense_rows,
                dense_images=dense_images,
                sparse_rows=sparse_rows,
                sparse_images=sparse_images,
            )
            _write_support_overlay(
                output / f"view_{document_index:02d}_{sample_key}_foveation.png",
                task=task,
                reference=reference,
                budgets=tuple(
                    budget
                    for budget in (48, 64, 96, 128, 160)
                    if budget <= total
                ),
            )
        policies = {}
        for name, rows in (
            ("dense_prefix", dense_rows),
            ("energy_foveated", sparse_rows),
        ):
            policies[name] = {
                "earliest_rows_by_reference_bpe_recovery": {
                    str(threshold): _earliest(rows, threshold)
                    for threshold in thresholds
                },
                "complete_depths": _depth_rows(boundaries, rows),
                "rows": {
                    str(budget): row
                    for budget, row in sorted(rows.items())
                },
            }
        documents.append(
            {
                "sample_key": int(sample_key),
                "shape": [target.layout.height, target.layout.width],
                "source_bpe_tokens": len(source_tokens),
                "reference_ocr_bpe_tokens": len(reference_tokens),
                "reference_source_bpe_recovery": sequence_recovery(
                    source_tokens,
                    reference_tokens,
                ),
                "actual_rows_per_scale": [
                    int(values.shape[0])
                    for values in task[0][0]
                ],
                "scale_boundaries": list(boundaries),
                "configured_vbr_capacities": [
                    {
                        "requested_rows": requested,
                        "effective_live_rows": effective,
                        "dense_reference_bpe_recovery": dense_rows[effective][
                            "reference_bpe_recovery"
                        ],
                        "foveated_reference_bpe_recovery": sparse_rows[effective][
                            "reference_bpe_recovery"
                        ],
                    }
                    for requested, effective in requested_vbr_capacities
                ],
                "offline_dragon_fit_support_geometry_diagnostic": (
                    _offline_support_geometry_diagnostic(
                        target,
                        graph_report,
                    )
                ),
                **policies,
            }
        )
        print(
            json.dumps(
                {
                    "completed": document_index + 1,
                    "sample_key": int(sample_key),
                    "dense_50": policies["dense_prefix"][
                        "earliest_rows_by_reference_bpe_recovery"
                    ]["0.5"],
                    "foveated_50": policies["energy_foveated"][
                        "earliest_rows_by_reference_bpe_recovery"
                    ]["0.5"],
                }
            ),
            flush=True,
        )
    _write_curve(output / "aggregate_ocr_recovery.png", documents)
    summary = {}
    for name in ("dense_prefix", "energy_foveated"):
        summary[name] = {}
        for threshold in thresholds:
            values = [
                document[name]["earliest_rows_by_reference_bpe_recovery"][
                    str(threshold)
                ]
                for document in documents
            ]
            live = [int(value) for value in values if value is not None]
            summary[name][str(threshold)] = {
                "documents_reaching_threshold": len(live),
                "document_count": len(documents),
                "minimum_rows": min(live) if live else None,
                "median_rows": float(np.median(live)) if live else None,
                "maximum_rows": max(live) if live else None,
            }
    report = {
        "format": REPORT_FORMAT,
        "configuration": str(configuration_path.expanduser().resolve()),
        "method": (
            "Exact model-input Haar coefficients are zeroed by transmitted "
            "row policy and inverted without a network. OCR is measured "
            "against OCR of the exact coefficient reference."
        ),
        "staged_reference_sampling": {
            "staged_sample_count": int(analysis["staged_sample_count"]),
            "legible_sample_count": len(documents),
            "legible_fraction": (
                len(documents) / int(analysis["staged_sample_count"])
            ),
            "eligibility": (
                "source-to-reference OCR BPE recovery >= "
                f"{analysis['reference_source_recovery_threshold']}"
            ),
        },
        "model_serialization": {
            "coefficient_serialization": model["coefficient_serialization"],
            "maximum_tokens_per_scale": model["tokens_per_scale"],
            "cells_per_patch": model["cells_per_patch"],
        },
        "summary": summary,
        "offline_support_geometry_diagnostic_reference": {
            "report": str(analysis["epsilon_graph_report"]),
            "fit_document_count": int(graph_analysis["fit_document_count"]),
            "semantic_scope": graph_analysis["semantic_scope"],
            "codec_role": "none",
            "interpretation": (
                "Offline comparison of text support geometry against an old "
                "dragon-only fit. It is not a codec prior, transferable "
                "policy, initialization, loss target, or training input."
            ),
        },
        "documents": documents,
        "figures": {
            "aggregate_ocr_recovery": "aggregate_ocr_recovery.png",
            "prefix_panels": "view_*_prefixes.png",
            "foveation_overlays": "view_*_foveation.png",
        },
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2))
    return report_path


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--configuration",
        type=Path,
        default=Path("configs/tinystories_haar_morton_prefix_recoverability.json"),
    )
    arguments = parser.parse_args()
    print(measure(arguments.configuration))


if __name__ == "__main__":
    main()
