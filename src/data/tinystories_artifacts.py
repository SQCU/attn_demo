"""Shared immutable-blob boundary for TinyStories source artifacts."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from typing import NamedTuple

import torch

from src.literal_json import literal_json_loads

from .dataset_service import (
    DatasetBlobDescriptor,
    DatasetByteRange,
    DatasetClient,
    read_dataset_blob,
    read_dataset_ranges,
)


class TinyStoriesManifest(NamedTuple):
    blob: DatasetBlobDescriptor
    values: Mapping[str, object]


class TinyStoriesTensorSlab(NamedTuple):
    name: str
    blob: DatasetBlobDescriptor
    dtype: torch.dtype
    shape: tuple[int, ...]


def exact_tinystories_blob(
    dataset: DatasetClient,
    name: str,
) -> DatasetBlobDescriptor:
    match tuple(blob for blob in dataset.descriptor.blobs if blob.name == name):
        case (blob,):
            return blob
        case matches:
            raise ValueError(
                f"TinyStories dataset requires one blob {name!r}, got {matches!r}"
            )


def read_exact_tinystories_manifest(
    dataset: DatasetClient,
    name: str,
    *,
    expected_sha256: str,
    maximum_byte_length: int,
) -> TinyStoriesManifest:
    """Read one fixed historical manifest through the dataset service."""

    blob = exact_tinystories_blob(dataset, name)
    if blob.sha256 != expected_sha256:
        raise ValueError(f"TinyStories manifest {name!r} identity differs")
    payload = read_dataset_blob(
        dataset,
        name,
        maximum_byte_length=maximum_byte_length,
    )
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"TinyStories manifest {name!r} transport identity differs")
    match literal_json_loads(payload):
        case Mapping() as values:
            return TinyStoriesManifest(blob, values)
        case malformed:
            raise TypeError(f"malformed TinyStories manifest {malformed!r}")


def fetch_tinystories_tensor_slabs(
    dataset: DatasetClient,
    slabs: tuple[TinyStoriesTensorSlab, ...],
    *,
    pin_memory: bool,
) -> tuple[torch.Tensor, ...]:
    """Fetch fixed-width declared slabs into their sole owned tensor pack."""

    tensors = tuple(
        torch.empty(slab.shape, dtype=slab.dtype, pin_memory=pin_memory)
        for slab in slabs
    )
    read_dataset_ranges(
        dataset,
        tuple(
            DatasetByteRange(slab.blob.name, 0, slab.blob.byte_length)
            for slab in slabs
        ),
        tuple(tensor.view(torch.uint8).reshape(-1) for tensor in tensors),
    )
    return tensors


__all__ = [
    "exact_tinystories_blob",
    "fetch_tinystories_tensor_slabs",
    "read_exact_tinystories_manifest",
    "TinyStoriesManifest",
    "TinyStoriesTensorSlab",
]
