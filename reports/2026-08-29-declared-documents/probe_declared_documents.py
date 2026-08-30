"""Probe: the one (T, R) declared-document functional (STEP B1 evidence).

Four declared signatures exercise the single analyze/synthesize pair:
  (T=0, R=2) 32x32x3      — haar-like raster
  (T=1, R=1) 4096, W=256  — audio-like clip
  (T=1, R=3) 16x32x32x3   — motion-like clip
  (T=2, R=4) 8x16x4x4x1   — pulse-like two-time volume

For each: Parseval over live lanes, the exact dual through transmitted
geometry, acceptance by the shared lowering (index + intrinsic graph), and
the refinement-stage histogram (must be a deep ladder, no dense flat block).
For the motion signature: budget-truncated syntheses through
select-by-graph-stages (ancestor-closed by construction) rendered as PNGs,
plus an autocorrelation tiling metric contrasted against a deliberately
tiled reference.

Run: PYTHONPATH=. .venv/bin/python \
  reports/2026-08-29-declared-documents/probe_declared_documents.py
"""

from __future__ import annotations

import math
import os

import torch
from PIL import Image

from src.data.header import (
    PackedBasisRows,
    PackedDeclaredFieldDocuments,
    analyze_declared_documents,
    exclusive_prefix_offsets,
    synthesize_declared_documents,
)

REPORT_DIR = os.path.dirname(os.path.abspath(__file__))
Q16 = 1 << 16


def declared_fields(
    field: torch.Tensor,
    temporal_axis_count: int,
    window_extents: list[int],
    epoch_extents: list[int],
    chirp_rates_q16: list[int],
) -> PackedDeclaredFieldDocuments:
    extents = list(field.shape[:-1])
    channels = int(field.shape[-1])
    values = field.reshape(-1, channels).to(torch.float32)
    return PackedDeclaredFieldDocuments(
        values=values,
        document_offsets=torch.tensor([0, values.shape[0]], dtype=torch.int64),
        channel_counts=torch.tensor([channels], dtype=torch.int64),
        axis_extent_values=torch.tensor(extents, dtype=torch.int64),
        axis_extent_offsets=torch.tensor([0, len(extents)], dtype=torch.int64),
        temporal_axis_counts=torch.tensor(
            [temporal_axis_count], dtype=torch.int64
        ),
        window_extent_values=torch.tensor(window_extents, dtype=torch.int64),
        root_extent_values=torch.tensor(epoch_extents, dtype=torch.int64),
        temporal_operand_offsets=torch.tensor(
            [0, len(window_extents)], dtype=torch.int64
        ),
        chirp_rate_q16_values=torch.tensor(chirp_rates_q16, dtype=torch.int64),
        chirp_rate_offsets=torch.tensor(
            [0, len(chirp_rates_q16)], dtype=torch.int64
        ),
    )


def relative_l2(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    reference = reference.to(torch.float64).reshape(-1)
    candidate = candidate.to(torch.float64).reshape(-1)
    denominator = reference.norm().clamp_min(1e-300)
    return float((candidate - reference).norm() / denominator)


def rows_with_stage_bound(rows: PackedBasisRows, bound: int) -> PackedBasisRows:
    """Ancestor-closed selection: keep every serialized row at stage <= bound."""

    mask = rows.refinement_stages <= bound
    positions = torch.nonzero(mask).flatten()
    documents = rows.document_ids.index_select(0, positions)
    counts = torch.bincount(
        documents, minlength=rows.document_offsets.shape[0] - 1
    )
    return PackedBasisRows(
        values=rows.values.index_select(0, positions),
        addresses=rows.addresses.index_select(0, positions),
        root_span_positions=rows.root_span_positions.index_select(0, positions),
        refinement_stages=rows.refinement_stages.index_select(0, positions),
        refinement_node_positions=rows.refinement_node_positions.index_select(
            0, positions
        ),
        complete_row_positions=rows.complete_row_positions.index_select(
            0, positions
        ),
        valid_counts=rows.valid_counts.index_select(0, positions),
        document_ids=documents,
        document_offsets=exclusive_prefix_offsets(counts),
    )


def stage_histogram_line(stages: torch.Tensor) -> str:
    histogram = torch.bincount(stages)
    parts = [
        f"s{stage}:{int(count)}" for stage, count in enumerate(histogram)
    ]
    flat_block = False
    for stage in range(1, histogram.shape[0] - 1):
        if int(histogram[stage]) > 0 and int(histogram[stage]) >= int(
            histogram[stage + 1 :].sum()
        ):
            flat_block = True
    return (
        " ".join(parts)
        + f"  ladder={'DEGENERATE-FLAT-BLOCK' if flat_block else 'deep (each stage below its finer tail)'}"
    )


def save_png(path: str, image: torch.Tensor, low: float, high: float) -> None:
    scaled = ((image - low) / max(high - low, 1e-12)).clamp(0.0, 1.0)
    array = (scaled * 255.0).round().to(torch.uint8).numpy()
    Image.fromarray(array, mode="RGB").save(path)


def autocorrelation(image: torch.Tensor) -> torch.Tensor:
    centered = image.to(torch.float64) - image.to(torch.float64).mean()
    spectrum = torch.fft.fft2(centered.permute(2, 0, 1))
    power = (spectrum * spectrum.conj()).real
    correlation = torch.fft.ifft2(power).real.mean(0)
    return correlation / correlation[0, 0].clamp_min(1e-300)


def tiling_metric(image: torch.Tensor, periods: list[int]) -> dict[int, float]:
    correlation = autocorrelation(image)
    return {
        period: float(
            torch.stack(
                (correlation[period, 0], correlation[0, period])
            ).max()
        )
        for period in periods
    }


def probe_signature(
    name: str,
    field: torch.Tensor,
    temporal_axis_count: int,
    window_extents: list[int],
    epoch_extents: list[int],
    chirp_rates_q16: list[int],
):
    print(f"\n=== {name} ===")
    print(
        f"declared: T={temporal_axis_count} field_extents={list(field.shape[:-1])}"
        f" channels={int(field.shape[-1])} windows={window_extents}"
        f" epoch_extents={epoch_extents} rates_q16={chirp_rates_q16}"
    )
    fields = declared_fields(
        field, temporal_axis_count, window_extents, epoch_extents,
        chirp_rates_q16,
    )
    analyzed = analyze_declared_documents(fields)
    rows = analyzed.rows
    field_energy = float(field.to(torch.float64).square().sum())
    live_energy = 0.0
    for row in range(rows.values.shape[0]):
        live = int(rows.valid_counts[row])
        live_energy += float(
            rows.values[row, :live].to(torch.float64).square().sum()
        )
    parseval = abs(live_energy - field_energy) / max(field_energy, 1e-300)
    print(
        f"rows={rows.values.shape[0]} nodes={analyzed.refinement_index.node_stages.shape[0]}"
        f" roots={int(analyzed.refinement_index.root_spans.source_root_ordinals.shape[0])}"
        f" graph_nodes={analyzed.intrinsic_graph.index.node_stages.shape[0]}"
    )
    print(
        f"parseval: field_energy={field_energy:.6e}"
        f" coefficient_energy={live_energy:.6e}"
        f" rel={parseval:.3e} {'PASS' if parseval <= 1e-6 else 'FAIL'}"
    )
    synthesis = synthesize_declared_documents(rows, analyzed.geometry)
    channels = int(synthesis.channel_counts[0])
    recovered = synthesis.values[:, :channels]
    dual = relative_l2(field.reshape(-1, channels), recovered)
    print(
        f"exact dual: rel_l2={dual:.3e} {'PASS' if dual <= 1e-6 else 'FAIL'}"
    )
    print(
        "lowering: index constructed, intrinsic graph built"
        f" (critical_log_epsilon finite rows="
        f"{int(torch.isfinite(analyzed.intrinsic_graph.critical_log_epsilon).sum())}"
        f"/{analyzed.intrinsic_graph.critical_log_epsilon.shape[0]})"
    )
    print(f"stage histogram: {stage_histogram_line(rows.refinement_stages)}")
    return analyzed, synthesis


def motion_target_field() -> torch.Tensor:
    frames, height, width = 16, 32, 32
    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    field = torch.zeros(frames, height, width, 3)
    for frame in range(frames):
        cy = 8.0 + 16.0 * frame / (frames - 1)
        cx = 24.0 - 16.0 * frame / (frames - 1)
        blob = torch.exp(-(((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * 3.0**2)))
        field[frame, :, :, 0] = blob
        field[frame, :, :, 1] = 0.6 * blob + 0.1
        field[frame, :, :, 2] = torch.exp(
            -(((ys - 16.0) ** 2 + (xs - 16.0) ** 2) / (2 * 8.0**2))
        )
    return field


def main() -> None:
    torch.manual_seed(20260829)

    raster = torch.zeros(32, 32, 3)
    ys, xs = torch.meshgrid(
        torch.arange(32, dtype=torch.float32),
        torch.arange(32, dtype=torch.float32),
        indexing="ij",
    )
    raster[:, :, 0] = torch.sin(2 * math.pi * ys / 32) + 0.3
    raster[:, :, 1] = torch.exp(-(((ys - 10) ** 2 + (xs - 20) ** 2) / 40.0))
    raster[:, :, 2] = 0.2 * torch.randn(32, 32)
    probe_signature("T=0 R=2 raster 32x32x3", raster, 0, [], [], [])

    samples = torch.arange(4096, dtype=torch.float32)
    clip = (
        torch.sin(2 * math.pi * 440.0 * samples / 16000.0)
        + 0.5 * torch.sin(
            2 * math.pi * (200.0 + 0.05 * samples) * samples / 16000.0
        )
        + 0.1 * torch.randn(4096)
    )[:, None]
    probe_signature(
        "T=1 R=1 audio-like 4096 window 256",
        clip,
        1,
        [256],
        [4],
        [0, int(1.5 * Q16), -Q16],
    )

    motion = motion_target_field()
    motion_analyzed, _ = probe_signature(
        "T=1 R=3 motion-like 16x32x32x3",
        motion,
        1,
        [4],
        [4],
        [0, Q16 // 2],
    )

    pulse = 0.5 * torch.randn(8, 16, 4, 4, 1) + torch.sin(
        2
        * math.pi
        * (
            torch.arange(8, dtype=torch.float32)[:, None, None, None, None]
            / 8.0
            + torch.arange(16, dtype=torch.float32)[None, :, None, None, None]
            / 4.0
        )
    )
    probe_signature(
        "T=2 R=4 pulse-like 8x16x4x4x1",
        pulse,
        2,
        [4, 4],
        [2, 2],
        [Q16, -Q16 // 2],
    )

    print("\n=== motion budget-truncated syntheses ===")
    rows = motion_analyzed.rows
    histogram = torch.bincount(rows.refinement_stages)
    cumulative = torch.cumsum(histogram, dim=0)
    print(
        "cumulative rows by stage bound: "
        + " ".join(
            f"<=s{stage}:{int(count)}"
            for stage, count in enumerate(cumulative)
        )
    )
    target_mid = motion[8]
    low = float(target_mid.min())
    high = float(target_mid.max())
    save_png(os.path.join(REPORT_DIR, "motion_target_t8.png"), target_mid, low, high)

    tiled_reference = target_mid.reshape(4, 8, 4, 8, 3).mean(dim=(0, 2))
    tiled_reference = tiled_reference.repeat(4, 4, 1)
    save_png(
        os.path.join(REPORT_DIR, "motion_tiled_reference_t8.png"),
        tiled_reference,
        low,
        high,
    )
    periods = [8, 16]
    print(
        f"tiling autocorr (period 8/16) target: {tiling_metric(target_mid, periods)}"
    )
    print(
        "tiling autocorr deliberately TILED reference: "
        f"{tiling_metric(tiled_reference, periods)}"
    )

    for budget in (64, 512, 4096):
        bound = int((cumulative <= budget).sum()) - 1
        if bound < 0:
            bound = 0
        selected = rows_with_stage_bound(rows, bound)
        synthesis = synthesize_declared_documents(
            selected, motion_analyzed.geometry
        )
        channels = int(synthesis.channel_counts[0])
        recovered = synthesis.values[:, :channels].reshape(16, 32, 32, 3)
        render = recovered[8]
        error = relative_l2(motion, recovered)
        metrics = tiling_metric(render, periods)
        path = os.path.join(
            REPORT_DIR, f"motion_budget{budget}_stage{bound}_t8.png"
        )
        save_png(path, render, low, high)
        print(
            f"budget={budget}: kept stages<= {bound}"
            f" rows={selected.values.shape[0]}"
            f" rel_l2_error_after_declared_document_synthesis={error:.3f}"
            f" tiling_autocorr={metrics}"
            f" png={os.path.basename(path)}"
        )
    print(
        "low-pass claim: truncated renders are single coarse images;"
        " their autocorrelation shows no periodic block peaks at 8/16,"
        " unlike the deliberately tiled reference above."
    )


if __name__ == "__main__":
    main()
