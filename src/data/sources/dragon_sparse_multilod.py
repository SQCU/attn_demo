"""Continuous dragon fields analyzed into sparse multi-LOD Haar events."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import dragonviews

from src.data.image_serialization import ImageCoefficientSerialization
from src.data.sparse_multilod import SparseMultiLODDocument
from src.data.sparse_coefficient_store import SparseCoefficientCursor
from src.data.streaming_sparse_haar import (
    analyze_sparse_haar_multilod,
    analyze_sparse_haar_multilod_to_cursor,
)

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
    maximum_buffered_coefficient_rows: int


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
        maximum_buffered_coefficient_rows=int(
            values["maximum_buffered_coefficient_rows"]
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
    rows = torch.arange(
        top,
        top + height,
        dtype=source.dtype,
        device=source.device,
    )
    columns = torch.arange(
        left,
        left + width,
        dtype=source.dtype,
        device=source.device,
    )
    row_grid, column_grid = torch.meshgrid(rows, columns, indexing="ij")
    height_value = torch.scalar_tensor(
        image_height,
        dtype=torch.float32,
        device=source.device,
    )
    width_value = torch.scalar_tensor(
        image_width,
        dtype=torch.float32,
        device=source.device,
    )
    horizontal_scale = (width_value / height_value).sqrt().to(source.dtype)
    vertical_scale = (height_value / width_value).sqrt().to(source.dtype)
    xy = torch.stack(
        (
            (
                -1.0
                + 2.0 * column_grid / (width_value - 1.0).to(source.dtype)
            )
            * horizontal_scale,
            (
                -1.0
                + 2.0 * row_grid / (height_value - 1.0).to(source.dtype)
            )
            * vertical_scale,
        ),
        dim=-1,
    ).reshape(-1, 2)
    return (
        dragonviews.sample_at(
            source.sheets,
            parameters,
            xy.unsqueeze(0),
            source.device,
        )[0]
        .transpose(0, 1)
        .reshape(height, width, source.channels)
        .contiguous()
    )


def _prepare_field(source: DragonSparseMultiLODSource, sample_key: object):
    renderer = source.renderer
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

    return layout, parameters, sample_region


def prepare(
    source: DragonSparseMultiLODSource,
    sample_keys: tuple[object, ...],
) -> tuple[SparseMultiLODDocument, ...]:
    """Evaluate bounded field regions and retain only sparse Haar events."""

    documents = []
    for sample_key in sample_keys:
        layout, parameters, sample_region = _prepare_field(source, sample_key)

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


def prepare_cursors(
    source: DragonSparseMultiLODSource,
    sample_keys: tuple[object, ...],
) -> tuple[SparseCoefficientCursor, ...]:
    """Stream procedural fields to indexed stores without retaining the tree."""

    cursors = []
    for sample_key in sample_keys:
        layout, parameters, sample_region = _prepare_field(source, sample_key)
        cursors.append(
            analyze_sparse_haar_multilod_to_cursor(
                sample_region,
                layout=layout,
                relative_epsilon=source.relative_epsilon,
                cells_per_row=source.physical_cells_per_row,
                maximum_sample_buffer_pixels=(
                    source.maximum_sample_buffer_pixels
                ),
                maximum_buffered_rows=(
                    source.maximum_buffered_coefficient_rows
                ),
                source_parameters=parameters[0],
            )
        )
    return tuple(cursors)


__all__ = [
    "DragonSparseMultiLODSource",
    "open_source",
    "prepare",
    "prepare_cursors",
]
