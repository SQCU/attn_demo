"""On-demand TinyStories fields analyzed into sparse multi-LOD Haar rows."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from src.data.image_serialization import ImageCoefficientSerialization
from src.data.sparse_coefficient_store import (
    SparseCoefficientCursor,
)
from src.data.streaming_sparse_haar import (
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


def prepare_cursors(
    source: TinyStoriesSparseMultiLODSource,
    sample_keys: tuple[object, ...],
) -> tuple[SparseCoefficientCursor, ...]:
    """Stream display-list regions into bounded indexed coefficient pages."""

    cursors = []
    for sample_key in sample_keys:
        field = prepare_region_field(source.renderer, sample_key)

        def sample_region(top: int, left: int, height: int, width: int):
            requested = height * width
            if requested > source.maximum_sample_buffer_pixels:
                raise MemoryError(
                    "TinyStories sparse source request exceeds its explicit "
                    f"tile budget: {requested} > "
                    f"{source.maximum_sample_buffer_pixels} pixels"
                )
            return field.sample_region(top, left, height, width)

        cursors.append(
            analyze_sparse_haar_multilod_to_cursor(
                sample_region,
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
    "prepare_cursors",
]
