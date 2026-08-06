"""On-demand TinyStories fields analyzed into sparse multi-LOD Haar events."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from src.data.image_serialization import ImageCoefficientSerialization
from src.data.sparse_multilod import SparseMultiLODDocument
from src.data.sparse_coefficient_store import SparseCoefficientCursor
from src.data.streaming_sparse_haar import (
    analyze_sparse_haar_multilod,
    analyze_sparse_haar_multilod_to_cursor,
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
    maximum_buffered_coefficient_rows: int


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
        maximum_buffered_coefficient_rows=int(
            values["maximum_buffered_coefficient_rows"]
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

        documents.append(
            analyze_sparse_haar_multilod(
                field.sample_region,
                layout=field.layout,
                relative_epsilon=source.relative_epsilon,
                cells_per_row=source.physical_cells_per_row,
                maximum_sample_buffer_pixels=(
                    source.maximum_sample_buffer_pixels
                ),
                source_parameters=field.source_parameters,
                document_rms=field.rms(
                    source.maximum_sample_buffer_pixels
                ),
                constant_region=field.constant_region,
            )
        )
    return tuple(documents)


def prepare_cursors(
    source: TinyStoriesSparseMultiLODSource,
    sample_keys: tuple[object, ...],
) -> tuple[SparseCoefficientCursor, ...]:
    """Render bounded text regions directly into temporary indexed trees."""

    cursors = []
    for sample_key in sample_keys:
        field = prepare_region_field(source.renderer, sample_key)
        cursors.append(
            analyze_sparse_haar_multilod_to_cursor(
                field.sample_region,
                layout=field.layout,
                relative_epsilon=source.relative_epsilon,
                cells_per_row=source.physical_cells_per_row,
                maximum_sample_buffer_pixels=(
                    source.maximum_sample_buffer_pixels
                ),
                maximum_buffered_rows=(
                    source.maximum_buffered_coefficient_rows
                ),
                source_parameters=field.source_parameters,
                document_rms=field.rms(
                    source.maximum_sample_buffer_pixels
                ),
                constant_region=field.constant_region,
            )
        )
    return tuple(cursors)


__all__ = [
    "TinyStoriesSparseMultiLODSource",
    "open_source",
    "prepare",
    "prepare_cursors",
]
