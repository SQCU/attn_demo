"""On-demand TinyStories fields analyzed into sparse multi-LOD Haar events."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from src.data.image_serialization import ImageCoefficientSerialization
from src.data.sparse_multilod import SparseMultiLODDocument
from src.data.sparse_coefficient_store import (
    SparseCoefficientCursor,
    SparseDocumentCursor,
)
from src.data.sparse_raster_haar import (
    analyze_constant_sparse_raster_haar_multilod,
)
from .tinystories_renderer import (
    TinyStoriesRenderSource,
    open_source as open_render_source,
    prepare_region_field,
)


@dataclass(frozen=True, slots=True)
class TinyStoriesSparseMultiLODSource:
    renderer: TinyStoriesRenderSource
    relative_epsilon: float
    physical_cells_per_row: int
    maximum_sample_buffer_pixels: int


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
) -> TinyStoriesSparseMultiLODSource:
    values = config if isinstance(config, Mapping) else vars(config)
    return TinyStoriesSparseMultiLODSource(
        renderer=open_render_source(
            config=config,
            device=device,
            serialization=serialization,
        ),
        relative_epsilon=float(values["relative_epsilon"]),
        physical_cells_per_row=serialization.cells_per_brick,
        maximum_sample_buffer_pixels=int(
            values["maximum_sample_buffer_pixels"]
        ),
    )


def prepare(
    source: TinyStoriesSparseMultiLODSource,
    sample_keys: tuple[object, ...],
) -> tuple[SparseMultiLODDocument, ...]:
    """Rasterize only bounded text regions while emitting sparse coefficients."""

    documents = []
    for sample_key in sample_keys:
        field = prepare_region_field(source.renderer, sample_key)
        rows, columns, values, background = field.sparse_pixels(
            source.maximum_sample_buffer_pixels
        )
        documents.append(
            analyze_constant_sparse_raster_haar_multilod(
                background=background,
                pixel_rows=rows,
                pixel_columns=columns,
                pixel_values=values,
                layout=field.layout,
                relative_epsilon=source.relative_epsilon,
                cells_per_row=source.physical_cells_per_row,
                source_parameters=field.source_parameters,
            )
        )
    return tuple(documents)


def prepare_cursors(
    source: TinyStoriesSparseMultiLODSource,
    sample_keys: tuple[object, ...],
) -> tuple[SparseCoefficientCursor, ...]:
    """Render bounded text regions directly into temporary indexed trees."""

    return tuple(
        SparseDocumentCursor(document)
        for document in prepare(source, sample_keys)
    )


__all__ = [
    "TinyStoriesSparseMultiLODSource",
    "open_source",
    "prepare",
    "prepare_cursors",
]
