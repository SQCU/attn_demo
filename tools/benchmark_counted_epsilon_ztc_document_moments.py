#!/usr/bin/env python3
"""Compare the counted RVQ document reduction with its tensor definition."""

from __future__ import annotations

from argparse import ArgumentParser
import json

import torch
from src.terminal_host import terminal_host_values

from src.dnn.modules.counted_epsilon_ztc_rvq_workspace import (
    allocate_counted_epsilon_ztc_field_rvq_workspace,
)
from src.dnn.modules.counted_epsilon_ztc_document_moments import (
    counted_epsilon_ztc_document_moments,
)
from src.dnn.modules.counted_epsilon_ztc_rvq_documents import (
    prepare_counted_epsilon_ztc_documents,
)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--row-capacity", type=int, default=6280)
    parser.add_argument("--logical-rows", type=int, default=5996)
    parser.add_argument("--documents", type=int, default=16)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()

    device = torch.device(arguments.device)
    torch.cuda.set_device(device)
    torch.manual_seed(20260810)
    row_counts = torch.full(
        (arguments.documents,),
        arguments.logical_rows // arguments.documents,
        dtype=torch.int64,
        device=device,
    )
    row_counts[: arguments.logical_rows % arguments.documents] += 1
    offsets = torch.cat((
        torch.zeros(1, dtype=torch.int64, device=device),
        row_counts.cumsum(0),
    ))
    logical_rows = torch.tensor(
        arguments.logical_rows, dtype=torch.int64, device=device
    )
    source = torch.randn(
        arguments.row_capacity,
        arguments.width,
        dtype=torch.bfloat16,
        device=device,
    )
    features = torch.randn_like(source)
    workspace = allocate_counted_epsilon_ztc_field_rvq_workspace(
        source,
        row_capacity=arguments.row_capacity,
        document_capacity=arguments.documents,
        latent_dim=arguments.width,
        stage_count=6,
        codebook_size=256,
        position_radix_count=8,
        feature_dtype=torch.bfloat16,
    )
    bounded_offsets, document_ids = prepare_counted_epsilon_ztc_documents(
        workspace, offsets, logical_rows
    )
    result = counted_epsilon_ztc_document_moments(
        source,
        features,
        document_ids,
        logical_rows,
        workspace,
        document_count=arguments.documents,
    )
    reference_ids = torch.repeat_interleave(
        torch.arange(arguments.documents, device=device),
        row_counts,
        output_size=arguments.logical_rows,
    )
    reference = torch.zeros_like(result).index_add_(
        0,
        reference_ids,
        source[: arguments.logical_rows].float()
        * features[: arguments.logical_rows].float(),
    )
    evidence = terminal_host_values(
        torch.stack((
            torch.isfinite(result).to(torch.float32).mean(),
            result.abs().amax(),
            (result - reference).abs().amax(),
            torch.isfinite(reference).to(torch.float32).mean(),
            bounded_offsets[-1].to(torch.float32),
        ))
    )
    print(json.dumps({
        "result_finite_fraction": evidence[0],
        "result_absolute_maximum": evidence[1],
        "reference_absolute_error": evidence[2],
        "reference_finite_fraction": evidence[3],
        "bounded_terminal": evidence[4],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
