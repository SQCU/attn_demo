"""Coefficient-native source for the continuous dragon-view field."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math

import torch

import dragonviews
from src.data.cdf97 import analyze_packed_scanlines
from src.data.coefficients import (
    CoefficientBatch,
    CoefficientLayout,
    pack_bricks,
    pack_packed_subbands,
)


@dataclass(frozen=True)
class DragonSource:
    sheets: dragonviews.DragonSheetPool
    channels: int
    levels: int
    cells_per_brick: int
    sampling_seed: int
    minimum_coefficients: int
    maximum_coefficients: int
    minimum_aspect_ratio: float
    maximum_aspect_ratio: float
    dimension_quantum: int
    maximum_sampling_points_per_call: int
    device: torch.device
    dtype: torch.dtype
    sample_points: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor],
        torch.Tensor,
    ]


def open_source(
    *,
    config: object,
    device: torch.device,
) -> DragonSource:
    geometry = _config_value(config, "geometry")
    dtype = getattr(
        torch,
        str(
            config.get("dtype", "float32")
            if isinstance(config, Mapping)
            else getattr(config, "dtype", "float32")
        ),
    )
    sheets = dragonviews.sheet_pool(
        int(_config_value(config, "mesh_pool_size")),
        int(_config_value(config, "mesh_seed")),
        device,
        crinkle_res=int(_config_value(config, "crinkle_resolution")),
        dtype=dtype,
    )

    def sample_points(
        parameters: torch.Tensor,
        xy: torch.Tensor,
        document_ids: torch.Tensor,
    ) -> torch.Tensor:
        return dragonviews.sample_at_packed(
            sheets,
            parameters,
            xy,
            document_ids,
            device,
        )

    return DragonSource(
        sheets=sheets,
        channels=int(_config_value(config, "channels")),
        levels=int(_config_value(config, "levels")),
        cells_per_brick=int(_config_value(config, "cells_per_brick")),
        sampling_seed=int(_config_value(config, "sampling_seed")),
        minimum_coefficients=int(
            _config_value(geometry, "minimum_coefficients")
        ),
        maximum_coefficients=int(
            _config_value(geometry, "maximum_coefficients")
        ),
        minimum_aspect_ratio=float(
            _config_value(geometry, "minimum_aspect_ratio")
        ),
        maximum_aspect_ratio=float(
            _config_value(geometry, "maximum_aspect_ratio")
        ),
        dimension_quantum=int(
            _config_value(geometry, "dimension_quantum")
        ),
        maximum_sampling_points_per_call=int(
            _config_value(config, "maximum_sampling_points_per_call")
        ),
        device=device,
        dtype=dtype,
        sample_points=torch.compile(
            sample_points,
            dynamic=True,
            fullgraph=True,
        ),
    )


def prepare(
    source: DragonSource,
    sample_keys: tuple[object, ...],
) -> CoefficientBatch:
    """Map independent identities to one packed heterogeneous coefficient batch."""

    sample_indices = tuple(int(sample_key) for sample_key in sample_keys)
    layouts = tuple(
        _draw_layout(source, sample_index)
        for sample_index in sample_indices
    )
    parameters = torch.cat(
        tuple(
            dragonviews.draw_params(
                1,
                len(source.sheets),
                _stream_seed(source.sampling_seed, sample_index, 1),
            )
            for sample_index in sample_indices
        )
    ).to(
        device=source.device,
        dtype=source.dtype,
        non_blocking=source.device.type == "cuda",
    )
    shapes = tuple(
        (layout.height, layout.width)
        for layout in layouts
    )

    def sample_points(
        xy: torch.Tensor,
        document_ids: torch.Tensor,
    ) -> torch.Tensor:
        return source.sample_points(
            parameters,
            xy,
            document_ids,
        )

    bands = analyze_packed_scanlines(
        sample_points,
        shapes=shapes,
        levels=source.levels,
        device=source.device,
        maximum_points_per_call=(
            source.maximum_sampling_points_per_call
        ),
        dtype=source.dtype,
    )
    bricks = pack_packed_subbands(bands, layouts)
    return pack_bricks(
        bricks,
        layouts,
        tuple(parameters[index] for index in range(parameters.shape[0])),
    )


def _draw_layout(
    source: DragonSource,
    sample_index: int,
) -> CoefficientLayout:
    shape_generator = torch.Generator().manual_seed(
        _stream_seed(source.sampling_seed, sample_index, 0)
    )
    area_draw, aspect_draw = torch.rand(2, generator=shape_generator).tolist()
    log_area = (
        math.log(source.minimum_coefficients)
        + area_draw
        * math.log(
            source.maximum_coefficients / source.minimum_coefficients
        )
    )
    log_aspect = (
        math.log(source.minimum_aspect_ratio)
        + aspect_draw
        * math.log(
            source.maximum_aspect_ratio / source.minimum_aspect_ratio
        )
    )
    area = math.exp(log_area)
    aspect = math.exp(log_aspect)
    height = _quantize_dimension(
        math.sqrt(area / aspect),
        source.dimension_quantum,
    )
    width = _quantize_dimension(
        math.sqrt(area * aspect),
        source.dimension_quantum,
    )
    return CoefficientLayout(
        height=height,
        width=width,
        channels=source.channels,
        levels=source.levels,
        cells_per_brick=source.cells_per_brick,
    )


def _quantize_dimension(value: float, quantum: int) -> int:
    return max(quantum, int(round(value / quantum)) * quantum)


def _stream_seed(base: int, sample_index: int, stream: int) -> int:
    value = (
        int(base)
        + 0x9E3779B97F4A7C15 * (int(sample_index) + 1)
        + 0xD1B54A32D192ED03 * (int(stream) + 1)
    )
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB
    return (value ^ (value >> 31)) & ((1 << 63) - 1)


def _config_value(config: object, name: str) -> object:
    if isinstance(config, Mapping):
        return config[name]
    return getattr(config, name)
