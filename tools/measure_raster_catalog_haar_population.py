#!/usr/bin/env python3
"""Measure complete-row Haar population RMS over an immutable raster catalog."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.artifact_publication import write_json_atomic  # noqa: E402
from src.data.dataset_service import (  # noqa: E402
    DatasetDiscoveryConfig,
    dataset_client_metrics,
    dataset_descriptor_from_mapping,
)
from src.data.header import (  # noqa: E402
    analyze_requested_haar_sampled_fields,
    complete_haar_document_support,
    packed_owner_ids,
)
from src.data.raster_catalog_source import (  # noqa: E402
    compile_raster_catalog_schedule,
    materialize_raster_catalog_sampled_fields,
    open_raster_catalog_source,
    RasterCatalogQueryDepth,
    RasterCatalogSourceConfiguration,
)
from src.literal_json import literal_json_loads  # noqa: E402


MEASUREMENT_FORMAT = "attn_demo_raster_haar_population_rms_v1"


def _descriptor(source: Path):
    match literal_json_loads(source.read_bytes()):
        case dict() as values:
            return dataset_descriptor_from_mapping(values)
        case malformed:
            raise TypeError(f"malformed dataset descriptor {malformed!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-descriptor", type=Path, required=True)
    parser.add_argument("--seed-endpoint", required=True)
    parser.add_argument("--catalog-blob", default="raster_catalog.json")
    parser.add_argument("--target-coarsest-dimension", type=int, required=True)
    parser.add_argument("--minimum-levels", type=int, required=True)
    parser.add_argument("--documents-per-pack", type=int, default=1)
    parser.add_argument("--repository-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output = arguments.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"population measurement already exists: {output}")
    descriptor = _descriptor(arguments.dataset_descriptor.expanduser().resolve())
    source = open_raster_catalog_source(RasterCatalogSourceConfiguration(
        descriptor,
        DatasetDiscoveryConfig(
            "239.77.12.1",
            49750,
            0.5,
            120.0,
            2,
            1,
            max(arguments.documents_per_pack, 1),
            (arguments.seed_endpoint,),
        ),
        arguments.catalog_blob,
        RasterCatalogQueryDepth(
            arguments.target_coarsest_dimension,
            arguments.minimum_levels,
        ),
    ))
    identities = torch.arange(len(source.blobs), dtype=torch.int64)
    schedule = compile_raster_catalog_schedule(source, identities)
    maximum_level_count = int(schedule.query_depths.max())
    sum_squares = torch.zeros(maximum_level_count + 1, dtype=torch.float64)
    scalar_counts = torch.zeros(maximum_level_count + 1, dtype=torch.int64)
    pack_size = max(arguments.documents_per_pack, 1)
    for begin in range(0, identities.shape[0], pack_size):
        limit = min(begin + pack_size, identities.shape[0])
        documents = torch.arange(begin, limit, dtype=torch.int64)
        sampled = materialize_raster_catalog_sampled_fields(
            source,
            schedule,
            documents,
            "cpu",
        )
        support = complete_haar_document_support(
            schedule.native_shapes.index_select(0, documents),
            schedule.query_depths.index_select(0, documents),
            "cpu",
        )
        address_documents = packed_owner_ids(support.address_offsets)
        values = analyze_requested_haar_sampled_fields(
            sampled,
            support.addresses,
            address_documents,
            support.level_counts,
        ).to(torch.float64)
        for band in range(maximum_level_count + 1):
            selected = values[support.addresses[:, 0].eq(band)]
            sum_squares[band] += selected.square().sum()
            scalar_counts[band] += selected.numel()
        print(
            f"documents={limit}/{identities.shape[0]} "
            f"complete_rows={support.addresses.shape[0]}",
            flush=True,
        )
    root_mean_squares = torch.sqrt(
        sum_squares / scalar_counts.to(torch.float64)
    )
    entries = tuple(
        {
            "statistical_class_id": 0 if band == 0 else 1,
            "resolution_band_id": band,
            "population_root_mean_square": float(root_mean_squares[band]),
            "scalar_count": int(scalar_counts[band]),
            "sum_squares": float(sum_squares[band]),
        }
        for band in range(maximum_level_count + 1)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output, {
        "format": MEASUREMENT_FORMAT,
        "repository_revision": arguments.repository_revision,
        "dataset_identity": descriptor.identity,
        "dataset_digest": descriptor.digest,
        "catalog_blob": arguments.catalog_blob,
        "source_identity_begin": 0,
        "source_identity_count": identities.shape[0],
        "source_identity_mapping": (
            "source_identity_uint64_remainder_catalog_cardinality_v1"
        ),
        "query_depth": {
            "target_coarsest_dimension": arguments.target_coarsest_dimension,
            "minimum_levels": arguments.minimum_levels,
        },
        "entries": entries,
        "dataset_client_metrics": dataset_client_metrics(source.dataset),
    }, indent=2)
    print(output)


match __name__:
    case "__main__":
        main()
    case _:
        pass
