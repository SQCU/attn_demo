"""On-demand TinyStories fields analyzed into sparse multi-LOD Haar events."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from src.data.image_serialization import ImageCoefficientSerialization
from src.data.sparse_multilod import SparseMultiLODDocument
from src.data.streaming_sparse_haar import analyze_sparse_haar_multilod

from .tinystories_renderer import (
    TinyStoriesRenderSource,
    open_source as open_render_source,
    render_field,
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
    """Render dense input fields but retain no dense coefficient structure."""

    documents = []
    for sample_key in sample_keys:
        field = render_field(source.renderer, sample_key)
        pixels = field.pixels
        rms = pixels.float().square().mean().sqrt()

        def constant_region(
            top: int,
            left: int,
            size: int,
        ) -> torch.Tensor | None:
            region = pixels[top : top + size, left : left + size]
            value = region[0, 0]
            return value if bool(region.eq(value).all()) else None

        documents.append(
            analyze_sparse_haar_multilod(
                lambda top, left, height, width, values=pixels: values[
                    top : top + height,
                    left : left + width,
                ],
                layout=field.layout,
                relative_epsilon=source.relative_epsilon,
                cells_per_row=source.physical_cells_per_row,
                maximum_sample_buffer_pixels=(
                    source.maximum_sample_buffer_pixels
                ),
                source_parameters=field.source_parameters,
                document_rms=rms,
                constant_region=constant_region,
            )
        )
    return tuple(documents)


__all__ = [
    "TinyStoriesSparseMultiLODSource",
    "open_source",
    "prepare",
]
