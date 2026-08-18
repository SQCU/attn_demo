#!/usr/bin/env python3
"""Persist frame-source outputs at the function-1 candidate boundary."""

import argparse
from pathlib import Path

import torch

from codec.sit_configuration_io import load_configuration
from src.data.configuration import load_data_source_configuration
from src.data.frame_manifest import load_frame_manifest_paths
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.sparse_haar_candidate_corpus import (
    SparseHaarCandidateShard,
    write_sparse_haar_candidate_corpus,
)
from src.data.sparse_multilod_autoencoding import open_sparse_multilod_data_module
from src.terminal_host import terminal_host_scalar, terminal_host_tensor


def _population_counts(config: dict[str, object]) -> tuple[int, ...]:
    manifests = config.get("frame_population_manifests")
    paths = (
        tuple(str(path) for path in manifests)
        if manifests is not None
        else (str(config["frames_manifest"]),)
    )
    return tuple(len(load_frame_manifest_paths(path)) for path in paths)


def _document_major_shard(staged, workspace, rows: int):
    geometry = staged.haar_stream.geometry
    documents = staged.document_count
    scales = staged.maximum_scale_count
    document_ids = terminal_host_tensor(
        workspace.candidate_document_ids[:rows]
    )
    scale_ids = terminal_host_tensor(workspace.candidate_scale_ids[:rows])
    ordinals = terminal_host_tensor(workspace.candidate_ordinals[:rows])
    values = terminal_host_tensor(workspace.candidate_values[:rows])
    counts = torch.bincount(
        scale_ids * documents + document_ids,
        minlength=scales * documents,
    ).view(scales, documents)
    flat_counts = counts.reshape(-1)
    flat_bases = torch.cumsum(flat_counts, 0) - flat_counts
    source_groups = torch.arange(scales * documents).view(
        scales, documents
    ).T.reshape(-1)
    lengths = flat_counts.index_select(0, source_groups)
    bases = flat_bases.index_select(0, source_groups)
    groups = torch.repeat_interleave(torch.arange(lengths.numel()), lengths)
    starts = torch.cumsum(lengths, 0) - lengths
    local = torch.arange(rows) - torch.repeat_interleave(starts, lengths)
    source_rows = bases.index_select(0, groups) + local
    document_lengths = counts.T
    document_totals = document_lengths.sum(1)
    document_bases = torch.cumsum(document_totals, 0) - document_totals
    offsets = torch.zeros(documents, scales + 1, dtype=torch.int64)
    offsets[:, 1:] = (
        torch.cumsum(document_lengths, 1) + document_bases[:, None]
    )
    parameter_bytes = terminal_host_tensor(
        geometry.source_parameter_bytes
    ).view(documents, -1)
    return SparseHaarCandidateShard(
        values=values.index_select(0, source_rows),
        scale_ids=scale_ids.index_select(0, source_rows),
        ordinals=ordinals.index_select(0, source_rows),
        document_scale_offsets=offsets,
        image_sizes=terminal_host_tensor(geometry.image_sizes),
        levels=terminal_host_tensor(geometry.levels),
        document_rms=terminal_host_tensor(workspace.document_rms[:documents]),
        source_kind_ids=terminal_host_tensor(geometry.source_kind_ids),
        source_artifact_ids=terminal_host_tensor(geometry.source_artifact_ids),
        source_parameter_bytes=parameter_bytes,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_configuration")
    parser.add_argument("output_directory")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--scale-count", type=int, default=4)
    parser.add_argument("--maximum-documents", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    experiment = load_configuration(Path(args.experiment_configuration))
    model = experiment["model"]
    source_section = load_data_source_configuration(
        experiment["data"]["configuration"]
    )
    config = source_section["config"]
    serialization = ImageCoefficientSerialization.from_mapping(
        model["coefficient_serialization"]
    )
    counts = _population_counts(config)
    remaining = (
        sum(counts) if args.maximum_documents is None else args.maximum_documents
    )
    emitted_counts = []
    shards = []
    device = torch.device(args.device)
    data_module = open_sparse_multilod_data_module(
        config=config,
        device=device,
        serialization=serialization,
        metadata_descriptor_width=int(
            model["metadata_rvq"]["descriptor_width"]
        ),
        scale_normalization_fractional_bits=int(
            model["sparse_multilod"][
                "scale_normalization_fractional_bits"
            ]
        ),
    )
    stride = int(config.get("population_stride", 1 << 62))
    for population, count in enumerate(counts):
        emitted = min(count, max(remaining, 0))
        emitted_counts.append(emitted)
        for start in range(0, emitted, args.batch_size):
            documents = min(args.batch_size, emitted - start)
            staged = data_module.acquire_coefficient_program(documents)
            torch.arange(
                population * stride + start,
                population * stride + start + documents,
                out=staged.sample_ids,
            )
            data_module.stage_coefficient_program(staged, args.scale_count)
            data_module.retire_coefficient_program(staged)
            slot = data_module.source.slots[staged.slot_index]
            rows = int(terminal_host_scalar(slot.workspace.candidate_count))
            shards.append(_document_major_shard(staged, slot.workspace, rows))
            data_module.release_coefficient_program(
                staged, torch.cuda.current_stream(device)
            )
        remaining -= emitted
        if remaining <= 0:
            break
    manifest = write_sparse_haar_candidate_corpus(
        Path(args.output_directory),
        tuple(shards),
        population_counts=tuple(emitted_counts),
        channels=int(model["coefficient_channels"]),
        cells_per_brick=serialization.cells_per_brick,
    )
    print(manifest)


if __name__ == "__main__":
    main()
