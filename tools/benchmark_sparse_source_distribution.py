#!/usr/bin/env python3
"""Measure a configured PDF over public sparse coefficient sources."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import NamedTuple

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import load_configuration
from src.data import (
    acquire_sparse_coefficient_program,
    open_sparse_multilod_autoencoding_data_module,
    plan_sparse_coefficient_programs,
    release_sparse_coefficient_program,
    retire_sparse_coefficient_program,
    sparse_coefficient_source_statistics,
    stage_sparse_coefficient_program,
)
from src.terminal_host import terminal_host_scalar


class SourceSpan(NamedTuple):
    label: str
    configuration: str
    sample_key_start: int
    document_count: int


def _measure_span(
    model: dict[str, object],
    span: SourceSpan,
    *,
    batch_size: int,
    scale_count: int,
    device: torch.device,
) -> dict[str, object]:
    if span.document_count % batch_size:
        raise ValueError("source span must contain complete physical batches")
    module = open_sparse_multilod_autoencoding_data_module(
        model_configuration=model,
        data_configuration={"configuration": span.configuration},
        device=device,
        policy_document_capacity=batch_size,
    )
    batch_count = span.document_count // batch_size
    planned_sample_ids = torch.arange(
        span.sample_key_start,
        span.sample_key_start + batch_count * batch_size,
        dtype=torch.int64,
    ).reshape(batch_count, batch_size)
    consumer_stream = torch.cuda.current_stream(device)
    published_rows = torch.zeros((), dtype=torch.int64, device=device)
    published_status = torch.zeros((), dtype=torch.int32, device=device)
    final_coefficients = None
    torch.cuda.synchronize(device)
    begin = perf_counter()
    module = plan_sparse_coefficient_programs(
        module, planned_sample_ids, scale_count
    )
    for batch_index in range(batch_count):
        module, staged = acquire_sparse_coefficient_program(module, batch_size)
        staged.sample_ids.copy_(planned_sample_ids[batch_index])
        module, staged = stage_sparse_coefficient_program(
            module, staged, scale_count
        )
        module, coefficients = retire_sparse_coefficient_program(
            module, staged
        )
        final_coefficients = coefficients
        published_rows.add_(coefficients.logical_row_count)
        published_status.bitwise_or_(coefficients.status)
        module = release_sparse_coefficient_program(
            module, staged, consumer_stream
        )
    consumer_stream.synchronize()
    elapsed = perf_counter() - begin
    rows = int(terminal_host_scalar(published_rows))
    status = int(terminal_host_scalar(published_status))
    source_statistics = sparse_coefficient_source_statistics(
        module,
        final_coefficients,
        (
            final_coefficients.scale_document_offsets[:, 1:]
            - final_coefficients.scale_document_offsets[:, :-1]
        ).sum(dim=0),
    )
    receipt = {
        "label": span.label,
        "configuration": span.configuration,
        "sample_key_start": span.sample_key_start,
        "documents": span.document_count,
        "elapsed_seconds": elapsed,
        "documents_per_second": span.document_count / elapsed,
        "published_rows": rows,
        "status": status,
        "published_rows_per_second": rows / elapsed,
        "mean_rows_per_document": rows / span.document_count,
        "complete_horizon_milliseconds": 1e3 * elapsed,
    }
    receipt.update({
        name: int(terminal_host_scalar(value))
        if value.dtype in (torch.int32, torch.int64, torch.uint8)
        else float(terminal_host_scalar(value))
        for name, value in source_statistics.items()
    })
    return receipt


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
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    configuration = load_configuration(args.experiment_configuration)
    device = torch.device(args.device)
    spans = tuple(
        SourceSpan(label, path, int(start), int(documents))
        for label, path, start, documents in args.source
    )
    for span in spans:
        receipt = _measure_span(
            configuration["model"],
            span,
            batch_size=args.batch_size,
            scale_count=args.scale_count,
            device=device,
        )
        print(json.dumps({"complete_source_horizon": receipt}), flush=True)


if __name__ == "__main__":
    main()
