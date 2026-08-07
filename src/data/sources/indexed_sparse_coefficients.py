"""Uniform sampling from self-describing indexed sparse coefficient trees."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from src.data.image_serialization import ImageCoefficientSerialization
from src.data.sparse_coefficient_store import (
    SparseCoefficientCursor,
    SparseCoefficientStoreHeader,
    open_sparse_coefficient_store,
)


@dataclass(frozen=True, slots=True)
class IndexedSparseCoefficientSource:
    headers: tuple[SparseCoefficientStoreHeader, ...]


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
) -> IndexedSparseCoefficientSource:
    del device
    values = config if isinstance(config, Mapping) else vars(config)
    headers = tuple(
        open_sparse_coefficient_store(Path(path))
        for path in values["manifest_paths"]
    )
    for header in headers:
        if (
            header.layout.transform != serialization.transform
            or header.layout.cells_per_brick != serialization.cells_per_brick
        ):
            raise ValueError(
                "indexed coefficient geometry conflicts with model serialization"
            )
    return IndexedSparseCoefficientSource(headers=headers)


def prepare_cursors(
    source: IndexedSparseCoefficientSource,
    sample_keys: tuple[object, ...],
) -> tuple[SparseCoefficientCursor, ...]:
    return tuple(
        SparseCoefficientCursor(source.headers[int(key) % len(source.headers)])
        for key in sample_keys
    )


__all__ = [
    "IndexedSparseCoefficientSource",
    "open_source",
    "prepare_cursors",
]
