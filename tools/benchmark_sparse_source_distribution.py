#!/usr/bin/env python3
"""Measure a configured PDF over public sparse coefficient sources."""

from argparse import ArgumentParser
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import NamedTuple

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import load_configuration
from src.data import open_sparse_multilod_autoencoding_data_module


class SourceSpan(NamedTuple):
    label: str
    configuration: str
    sample_key_start: int
    document_count: int


def _quantile(ordered: list[float], probability: float) -> float:
    index = min(
        len(ordered) - 1,
        math.floor(probability * (len(ordered) - 1)),
    )
    return ordered[index]


def _measure_span(
    model: dict[str, object],
    span: SourceSpan,
    *,
    batch_size: int,
    scale_count: int,
    warmup_batches: int,
    device: torch.device,
    profile_cuda: bool,
) -> dict[str, object]:
    if span.document_count % batch_size:
        raise ValueError("source span must contain complete physical batches")
    module = open_sparse_multilod_autoencoding_data_module(
        model_configuration=model,
        data_configuration={"configuration": span.configuration},
        device=device,
    )
    batch_count = span.document_count // batch_size
    planned_sample_ids = torch.arange(
        span.sample_key_start,
        span.sample_key_start
        + (warmup_batches + batch_count) * batch_size,
        dtype=torch.int64,
    ).reshape(warmup_batches + batch_count, batch_size)
    module.plan_coefficient_programs(planned_sample_ids, scale_count)
    for batch_index in range(warmup_batches):
        staged = module.acquire_coefficient_program(batch_size)
        first = span.sample_key_start + batch_index * batch_size
        torch.arange(first, first + batch_size, out=staged.sample_ids)
        module.stage_coefficient_program(staged, scale_count)
        module.retire_coefficient_program(staged)
        module.release_coefficient_program(
            staged, torch.cuda.current_stream(device)
        )

    latencies = []
    issue_latencies = []
    retirement_latencies = []
    rows = 0
    profiler = (
        torch.profiler.profile(
            activities=(torch.profiler.ProfilerActivity.CUDA,),
            record_shapes=False,
            profile_memory=False,
        )
        if profile_cuda
        else None
    )
    begin = perf_counter()
    if profiler is not None:
        profiler.start()
    try:
        for batch_index in range(batch_count):
            batch_begin = perf_counter()
            staged = module.acquire_coefficient_program(batch_size)
            first = (
                span.sample_key_start
                + (warmup_batches + batch_index) * batch_size
            )
            torch.arange(first, first + batch_size, out=staged.sample_ids)
            issue_begin = perf_counter()
            module.stage_coefficient_program(staged, scale_count)
            retirement_begin = perf_counter()
            coefficients = module.retire_coefficient_program(staged)
            batch_end = perf_counter()
            module.release_coefficient_program(
                staged, torch.cuda.current_stream(device)
            )
            latencies.append(batch_end - batch_begin)
            issue_latencies.append(retirement_begin - issue_begin)
            retirement_latencies.append(batch_end - retirement_begin)
            rows += coefficients.values.shape[0]
    finally:
        if profiler is not None:
            profiler.stop()
    elapsed = perf_counter() - begin
    if profiler is not None:
        print(
            profiler.key_averages().table(
                sort_by="self_cuda_time_total",
                row_limit=40,
            ),
            flush=True,
        )
    ordered = sorted(latencies)
    mean = sum(latencies) / len(latencies)
    variance = sum((value - mean) ** 2 for value in latencies) / len(
        latencies
    )
    return {
        "label": span.label,
        "configuration": span.configuration,
        "sample_key_start": span.sample_key_start,
        "documents": span.document_count,
        "elapsed_seconds": elapsed,
        "documents_per_second": span.document_count / elapsed,
        "published_rows": rows,
        "published_rows_per_second": rows / elapsed,
        "mean_rows_per_document": rows / span.document_count,
        "mean_batch_milliseconds": 1e3 * mean,
        "p50_batch_milliseconds": 1e3 * _quantile(ordered, 0.50),
        "p95_batch_milliseconds": 1e3 * _quantile(ordered, 0.95),
        "p99_batch_milliseconds": 1e3 * _quantile(ordered, 0.99),
        "batch_latency_cv": math.sqrt(variance) / mean,
        "mean_issue_milliseconds": (
            1e3 * sum(issue_latencies) / len(issue_latencies)
        ),
        "mean_retirement_milliseconds": (
            1e3 * sum(retirement_latencies) / len(retirement_latencies)
        ),
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("experiment_configuration", type=Path)
    parser.add_argument(
        "--source",
        action="append",
        nargs=4,
        metavar=("LABEL", "CONFIG", "SAMPLE_START", "DOCUMENTS"),
        required=True,
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--scale-count", type=int, default=4)
    parser.add_argument("--warmup-batches", type=int, default=6)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile-cuda", action="store_true")
    args = parser.parse_args()
    configuration = load_configuration(args.experiment_configuration)
    device = torch.device(args.device)
    spans = tuple(
        SourceSpan(label, path, int(start), int(documents))
        for label, path, start, documents in args.source
    )
    receipts = []
    for span in spans:
        receipt = _measure_span(
            configuration["model"],
            span,
            batch_size=args.batch_size,
            scale_count=args.scale_count,
            warmup_batches=args.warmup_batches,
            device=device,
            profile_cuda=args.profile_cuda,
        )
        receipts.append(receipt)
        print(json.dumps({"source_span": receipt}), flush=True)
        torch.cuda.empty_cache()

    groups = defaultdict(lambda: [0, 0.0, 0])
    for receipt in receipts:
        group = groups[str(receipt["label"])]
        group[0] += int(receipt["documents"])
        group[1] += float(receipt["elapsed_seconds"])
        group[2] += int(receipt["published_rows"])
    group_receipts = {
        label: {
            "documents": values[0],
            "elapsed_seconds": values[1],
            "documents_per_second": values[0] / values[1],
            "published_rows": values[2],
            "published_rows_per_second": values[2] / values[1],
        }
        for label, values in groups.items()
    }
    total_documents = sum(value[0] for value in groups.values())
    total_seconds = sum(value[1] for value in groups.values())
    print(
        json.dumps(
            {
                "source_groups": group_receipts,
                "distribution": {
                    "documents": total_documents,
                    "elapsed_seconds": total_seconds,
                    "documents_per_second": total_documents / total_seconds,
                },
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
