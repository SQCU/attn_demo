"""Measure the `static_tuple_constexpr_launch_merge` fusion atomic.

The Vine lowering of the encoder call graph classified the two-iteration
launch loop in ``prepare_counted_coefficient_projection_operands`` as an
independent-iteration loop over a static tuple with one constexpr flag
(``tools/annotate_fusion_atomics.py``).  This benchmark times the paired
launch against ``prepare_counted_coefficient_projection_operands_merged``
on synthetic operands of the shapes the SIT encoder uses, eagerly and under
CUDA-graph replay, and reports the numeric difference of the packed arenas.

Run on an accelerator workstation:

    python tools/benchmark_prepare_interval_fusion.py --out prepare_interval_fusion.json
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import platform
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dnn.modules.counted_coefficient_operands_triton import (  # noqa: E402
    allocate_counted_coefficient_projection_workspace,
    prepare_counted_coefficient_projection_operands,
    prepare_counted_coefficient_projection_operands_merged,
)


SHAPES = (
    # (row_capacity, occupancy, coarse_width, detail_width, source_width, indexed)
    (4096, 0.8, 48, 96, 96, False),
    (32768, 0.8, 64, 192, 192, False),
    (32768, 0.8, 64, 192, 192, True),
    (262144, 0.8, 64, 192, 192, False),
    (262144, 0.8, 192, 192, 192, True),
    (1048576, 0.5, 64, 192, 192, False),
)


def make_operands(row_capacity, occupancy, coarse_width, detail_width, source_width, indexed, device, generator):
    logical = int(row_capacity * occupancy)
    split = logical // 4
    values = torch.randn(row_capacity, source_width, device=device, generator=generator)
    valid_counts = torch.randint(0, source_width + 1, (row_capacity,), device=device, generator=generator)
    documents = 64
    scales = 8
    document_ids = torch.randint(0, documents, (row_capacity,), device=device, generator=generator)
    scale_ids = torch.randint(0, scales, (row_capacity,), device=device, generator=generator)
    input_scales = torch.rand(documents, scales, device=device, generator=generator) + 0.5
    scale_offsets = torch.tensor([0, split, logical], device=device, dtype=torch.int64)
    logical_row_count = torch.tensor(logical, device=device, dtype=torch.int64)
    if indexed:
        positions = torch.randint(0, row_capacity, (row_capacity,), device=device, generator=generator)
        present = (torch.rand(row_capacity, device=device, generator=generator) > 0.1).to(torch.int64)
    else:
        positions = None
        present = None
    return {
        "values": values,
        "value_source_positions": positions,
        "value_source_present": present,
        "valid_counts": valid_counts,
        "document_ids": document_ids,
        "scale_ids": scale_ids,
        "document_scale_input_scales": input_scales,
        "scale_offsets": scale_offsets,
        "logical_row_count": logical_row_count,
    }, split, logical


def time_eager(function, workspace, operands, iterations):
    for _ in range(10):
        function(workspace, **operands)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        function(workspace, **operands)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iterations


def time_graph(function, workspace, operands, iterations):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            function(workspace, **operands)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        function(workspace, **operands)
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iterations


def wall_launch(function, workspace, operands, iterations):
    """Host time per call (launch cost as seen by the Python caller)."""
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        function(workspace, **operands)
    host = (time.perf_counter() - started) * 1e6 / iterations
    torch.cuda.synchronize()
    return host


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--out", type=Path, default=None)
    arguments = parser.parse_args()
    device = torch.device("cuda")
    generator = torch.Generator(device=device)
    generator.manual_seed(20260817)
    rows = []
    print(f"{torch.cuda.get_device_name(device)}  torch {torch.__version__}")
    print("rows      occ  cw   dw   sw   idx | paired eager  merged eager  x    | paired graph  merged graph  x    | host paired  host merged | max|d| coarse detail count")
    for shape in SHAPES:
        row_capacity, occupancy, coarse_width, detail_width, source_width, indexed = shape
        operands, split, logical = make_operands(*shape, device, generator)
        reference = operands["values"]
        paired_workspace = allocate_counted_coefficient_projection_workspace(
            reference, row_capacity=row_capacity, channel_lane_capacity=row_capacity, coarse_width=coarse_width, detail_width=detail_width, projected_width=8, dtype=torch.float32
        )
        merged_workspace = allocate_counted_coefficient_projection_workspace(
            reference, row_capacity=row_capacity, channel_lane_capacity=row_capacity, coarse_width=coarse_width, detail_width=detail_width, projected_width=8, dtype=torch.float32
        )
        for workspace in (paired_workspace, merged_workspace):
            workspace.coarse_values.zero_()
            workspace.detail_values.zero_()
            workspace.detail_count.zero_()
        prepare_counted_coefficient_projection_operands(paired_workspace, **operands)
        prepare_counted_coefficient_projection_operands_merged(merged_workspace, **operands)
        torch.cuda.synchronize()
        detail_rows = logical - split
        coarse_diff = (paired_workspace.coarse_values[:split] - merged_workspace.coarse_values[:split]).abs().max().item()
        detail_diff = (paired_workspace.detail_values[:detail_rows] - merged_workspace.detail_values[:detail_rows]).abs().max().item()
        count_diff = int((paired_workspace.detail_count - merged_workspace.detail_count).abs().item())
        eager_paired = time_eager(prepare_counted_coefficient_projection_operands, paired_workspace, operands, arguments.iterations)
        eager_merged = time_eager(prepare_counted_coefficient_projection_operands_merged, merged_workspace, operands, arguments.iterations)
        graph_paired = time_graph(prepare_counted_coefficient_projection_operands, paired_workspace, operands, arguments.iterations)
        graph_merged = time_graph(prepare_counted_coefficient_projection_operands_merged, merged_workspace, operands, arguments.iterations)
        host_paired = wall_launch(prepare_counted_coefficient_projection_operands, paired_workspace, operands, arguments.iterations)
        host_merged = wall_launch(prepare_counted_coefficient_projection_operands_merged, merged_workspace, operands, arguments.iterations)
        row = {
            "row_capacity": row_capacity,
            "occupancy": occupancy,
            "coarse_width": coarse_width,
            "detail_width": detail_width,
            "source_width": source_width,
            "indexed": indexed,
            "logical_rows": logical,
            "split": split,
            "eager_us": {"paired": eager_paired, "merged": eager_merged},
            "graph_us": {"paired": graph_paired, "merged": graph_merged},
            "host_us": {"paired": host_paired, "merged": host_merged},
            "max_abs_diff": {"coarse": coarse_diff, "detail": detail_diff, "detail_count": count_diff},
        }
        rows.append(row)
        print(
            f"{row_capacity:8d} {occupancy:4.2f} {coarse_width:4d} {detail_width:4d} {source_width:4d} {int(indexed):3d} | "
            f"{eager_paired:12.1f} {eager_merged:12.1f} {eager_paired / eager_merged:5.2f} | "
            f"{graph_paired:12.1f} {graph_merged:12.1f} {graph_paired / graph_merged:5.2f} | "
            f"{host_paired:11.1f} {host_merged:11.1f} | {coarse_diff:.2e} {detail_diff:.2e} {count_diff}"
        )
    report = {
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "iterations": arguments.iterations,
        "rows": rows,
    }
    if arguments.out is not None:
        arguments.out.write_text(json.dumps(report, indent=1) + "\n")
        print(f"wrote {arguments.out}")


if __name__ == "__main__":
    main()
