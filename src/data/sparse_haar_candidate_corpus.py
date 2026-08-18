"""Memory-mapped transport for persisted outputs of sparse Haar analysis.

This is storage, not another image transform.  Artifacts contain the exact
counted candidate relation produced by function 1 before ground-truth ZTC
publication.  Training gathers that relation into a caller-owned pinned arena,
copies it asynchronously to the source workspace, and invokes the same common
ZTC/rejection functions as procedural image patterns.
"""

import json
from pathlib import Path
from typing import NamedTuple

import torch


SPARSE_HAAR_CANDIDATE_CORPUS_FORMAT = "sparse_haar_candidates_v1"


class SparseHaarCandidateShard(NamedTuple):
    """One document-major candidate shard in ordinary host storage."""

    values: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    document_scale_offsets: torch.Tensor
    image_sizes: torch.Tensor
    levels: torch.Tensor
    document_rms: torch.Tensor
    source_kind_ids: torch.Tensor
    source_artifact_ids: torch.Tensor
    source_parameter_bytes: torch.Tensor


class MappedSparseHaarCandidateCorpus(NamedTuple):
    """One immutable tensor corpus shared by every staging slot."""

    values: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    document_scale_offsets: torch.Tensor
    image_sizes: torch.Tensor
    levels: torch.Tensor
    document_rms: torch.Tensor
    source_kind_ids: torch.Tensor
    source_artifact_ids: torch.Tensor
    source_parameter_bytes: torch.Tensor
    population_offsets: torch.Tensor
    population_counts: torch.Tensor
    document_count: int
    row_count: int
    row_width: int
    scale_count: int
    parameter_width: int
    channels: int
    cells_per_brick: int
    dtype: torch.dtype


_FIELDS = (
    ("values", "dtype", 2),
    ("scale_ids", "int64", 1),
    ("ordinals", "int64", 1),
    ("document_scale_offsets", "int64", 2),
    ("image_sizes", "int64", 2),
    ("levels", "int64", 1),
    ("document_rms", "dtype", 1),
    ("source_kind_ids", "int64", 1),
    ("source_artifact_ids", "int64", 1),
    ("source_parameter_bytes", "uint8", 2),
)


def _dtype(name: str, value_dtype: torch.dtype) -> torch.dtype:
    return value_dtype if name == "dtype" else getattr(torch, name)


def _mapped_tensor(
    path: Path,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    count = 1
    for extent in shape:
        count *= extent
    expected = count * torch.empty((), dtype=dtype).element_size()
    if not path.is_file() or path.stat().st_size != expected:
        raise RuntimeError(f"sparse Haar corpus tensor has wrong size: {path}")
    return torch.from_file(
        str(path), shared=False, size=count, dtype=dtype
    ).view(shape)


def open_sparse_haar_candidate_corpus(
    manifest_path: str | Path,
) -> MappedSparseHaarCandidateCorpus:
    """Map one immutable candidate corpus without copying its row slabs."""

    path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["format"] != SPARSE_HAAR_CANDIDATE_CORPUS_FORMAT:
        raise ValueError("unsupported sparse Haar candidate corpus")
    root = path.parent
    document_count = int(manifest["document_count"])
    row_count = int(manifest["row_count"])
    row_width = int(manifest["row_width"])
    scale_count = int(manifest["scale_count"])
    parameter_width = int(manifest["parameter_width"])
    value_dtype = getattr(torch, str(manifest["dtype"]))
    shapes = {
        "values": (row_count, row_width),
        "scale_ids": (row_count,),
        "ordinals": (row_count,),
        "document_scale_offsets": (document_count, scale_count + 1),
        "image_sizes": (document_count, 2),
        "levels": (document_count,),
        "document_rms": (document_count,),
        "source_kind_ids": (document_count,),
        "source_artifact_ids": (document_count,),
        "source_parameter_bytes": (document_count, parameter_width),
    }
    mapped = {}
    for name, dtype_name, _rank in _FIELDS:
        mapped[name] = _mapped_tensor(
            root / str(manifest["files"][name]),
            shapes[name],
            _dtype(dtype_name, value_dtype),
        )
    population_counts = torch.tensor(
        manifest["population_counts"], dtype=torch.int64
    )
    population_offsets = torch.zeros(
        population_counts.shape[0] + 1, dtype=torch.int64
    )
    torch.cumsum(population_counts, 0, out=population_offsets[1:])
    return MappedSparseHaarCandidateCorpus(
        **mapped,
        population_offsets=population_offsets,
        population_counts=population_counts,
        document_count=document_count,
        row_count=row_count,
        row_width=row_width,
        scale_count=scale_count,
        parameter_width=parameter_width,
        channels=int(manifest["channels"]),
        cells_per_brick=int(manifest["cells_per_brick"]),
        dtype=value_dtype,
    )


def _create_mapped_output(
    path: Path,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    count = 1
    for extent in shape:
        count *= extent
    with path.open("wb") as output:
        output.truncate(count * torch.empty((), dtype=dtype).element_size())
    return torch.from_file(
        str(path), shared=True, size=count, dtype=dtype
    ).view(shape)


def write_sparse_haar_candidate_corpus(
    output_directory: str | Path,
    shards: tuple[SparseHaarCandidateShard, ...],
    *,
    population_counts: tuple[int, ...],
    channels: int,
    cells_per_brick: int,
) -> Path:
    """Persist host shards into one compact mmap relation without NumPy."""

    root = Path(output_directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    document_count = sum(shard.levels.shape[0] for shard in shards)
    row_count = sum(shard.values.shape[0] for shard in shards)
    first = shards[0]
    row_width = first.values.shape[1]
    scale_count = first.document_scale_offsets.shape[1] - 1
    parameter_width = first.source_parameter_bytes.shape[1]
    shapes = {
        "values": (row_count, row_width),
        "scale_ids": (row_count,),
        "ordinals": (row_count,),
        "document_scale_offsets": (document_count, scale_count + 1),
        "image_sizes": (document_count, 2),
        "levels": (document_count,),
        "document_rms": (document_count,),
        "source_kind_ids": (document_count,),
        "source_artifact_ids": (document_count,),
        "source_parameter_bytes": (document_count, parameter_width),
    }
    row_cursor = 0
    document_cursor = 0
    files = {}
    outputs = {}
    for name, dtype_name, _rank in _FIELDS:
        filename = f"{name}.bin"
        files[name] = filename
        outputs[name] = _create_mapped_output(
            root / filename,
            shapes[name],
            _dtype(dtype_name, first.values.dtype),
        )
    for shard in shards:
        rows = shard.values.shape[0]
        documents = shard.levels.shape[0]
        for name in ("values", "scale_ids", "ordinals"):
            outputs[name][row_cursor : row_cursor + rows].copy_(
                getattr(shard, name)
            )
        offsets = shard.document_scale_offsets + row_cursor
        outputs["document_scale_offsets"][
            document_cursor : document_cursor + documents
        ].copy_(offsets)
        for name in (
            "image_sizes",
            "levels",
            "document_rms",
            "source_kind_ids",
            "source_artifact_ids",
            "source_parameter_bytes",
        ):
            outputs[name][
                document_cursor : document_cursor + documents
            ].copy_(getattr(shard, name))
        row_cursor += rows
        document_cursor += documents
    manifest = {
        "format": SPARSE_HAAR_CANDIDATE_CORPUS_FORMAT,
        "document_count": document_count,
        "row_count": row_count,
        "row_width": row_width,
        "scale_count": scale_count,
        "parameter_width": parameter_width,
        "channels": channels,
        "cells_per_brick": cells_per_brick,
        "dtype": str(first.values.dtype).removeprefix("torch."),
        "population_counts": list(population_counts),
        "files": files,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_path


__all__ = [
    "MappedSparseHaarCandidateCorpus",
    "SPARSE_HAAR_CANDIDATE_CORPUS_FORMAT",
    "SparseHaarCandidateShard",
    "open_sparse_haar_candidate_corpus",
    "write_sparse_haar_candidate_corpus",
]
