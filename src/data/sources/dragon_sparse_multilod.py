"""Continuous dragon fields analyzed into sparse multi-LOD Haar events."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import dragonviews

from src.data.image_serialization import ImageCoefficientSerialization
from src.data.sparse_multilod import SparseMultiLODDocument
from src.data.streaming_sparse_haar import analyze_sparse_haar_multilod

from .dragon import (
    DragonSource,
    _draw_layout,
    _stream_seed,
    open_source as open_dragon_source,
)


@dataclass(frozen=True, slots=True)
class DragonSparseMultiLODSource:
    renderer: DragonSource
    relative_epsilon: float
    physical_cells_per_row: int
    maximum_sample_buffer_pixels: int


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
) -> DragonSparseMultiLODSource:
    values = config if isinstance(config, Mapping) else vars(config)
    return DragonSparseMultiLODSource(
        renderer=open_dragon_source(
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


def _sample_region(
    source: DragonSource,
    parameters: torch.Tensor,
    *,
    image_height: int,
    image_width: int,
    top: int,
    left: int,
    height: int,
    width: int,
) -> torch.Tensor:
    rows = []
    for row in range(top, top + height):
        start = row * image_width + left
        rows.append(
            source.sample_lattice(
                parameters,
                image_height,
                image_width,
                start,
                start + width,
            )
        )
    return torch.stack(tuple(rows))


def prepare(
    source: DragonSparseMultiLODSource,
    sample_keys: tuple[object, ...],
) -> tuple[SparseMultiLODDocument, ...]:
    """Evaluate bounded field regions and retain only sparse Haar events."""

    documents = []
    renderer = source.renderer
    for sample_key in sample_keys:
        sample_index = int(sample_key)
        layout = _draw_layout(renderer, sample_key)
        parameters = dragonviews.draw_params(
            1,
            len(renderer.sheets),
            _stream_seed(renderer.sampling_seed, sample_index, 1),
        ).to(
            device=renderer.device,
            dtype=renderer.dtype,
            non_blocking=renderer.device.type == "cuda",
        )

        def sample_region(
            top: int,
            left: int,
            height: int,
            width: int,
        ) -> torch.Tensor:
            return _sample_region(
                renderer,
                parameters,
                image_height=layout.height,
                image_width=layout.width,
                top=top,
                left=left,
                height=height,
                width=width,
            )

        documents.append(
            analyze_sparse_haar_multilod(
                sample_region,
                layout=layout,
                relative_epsilon=source.relative_epsilon,
                cells_per_row=source.physical_cells_per_row,
                maximum_sample_buffer_pixels=(
                    source.maximum_sample_buffer_pixels
                ),
                source_parameters=parameters[0],
            )
        )
    return tuple(documents)


__all__ = ["DragonSparseMultiLODSource", "open_source", "prepare"]
