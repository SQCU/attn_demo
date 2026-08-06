"""Coefficient-native source for the continuous dragon-view field."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from importlib import import_module

import torch

import dragonviews
from src.data.cdf97 import (
    analyze_packed_scanlines as analyze_cdf97_packed_scanlines,
    analyze_single_scanlines as analyze_cdf97_single_scanlines,
)
from src.data.haar import (
    analyze_packed_scanlines as analyze_haar_packed_scanlines,
    analyze_single_scanlines as analyze_haar_single_scanlines,
)
from src.data.coefficients import (
    CoefficientBatch,
    CoefficientDocument,
    CoefficientLayout,
    pack_bricks,
    pack_documents,
    pack_packed_subbands,
)
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.scale_depth_sampling import ScaleDepthSampling
from src.data.source import sample_maximum_scale_count


@dataclass(frozen=True)
class DragonSource:
    sheets: dragonviews.DragonSheetPool
    channels: int
    levels: int
    scale_depth: ScaleDepthSampling | None
    cells_per_brick: int
    sampling_seed: int
    minimum_coefficients: int
    maximum_coefficients: int
    minimum_aspect_ratio: float
    maximum_aspect_ratio: float
    dimension_quantum: int
    maximum_sampling_points_per_call: int
    explicit_shapes: tuple[tuple[int, int], ...]
    device: torch.device
    dtype: torch.dtype
    transform: str
    sample_points: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor],
        torch.Tensor,
    ]
    sample_lattice: Callable[
        [torch.Tensor, int, int, int, int],
        torch.Tensor,
    ]


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization | None = None,
) -> DragonSource:
    geometry = _config_value(config, "geometry")
    dtype = getattr(
        torch,
        str(
            config["dtype"]
            if isinstance(config, Mapping)
            else config.dtype
        ),
    )
    sheets = dragonviews.sheet_pool(
        int(_config_value(config, "mesh_pool_size")),
        int(_config_value(config, "mesh_seed")),
        device,
        crinkle_res=int(_config_value(config, "crinkle_resolution")),
        dtype=dtype,
    )

    packed_renderer_name = str(_config_value(config, "packed_renderer"))
    if packed_renderer_name == "triton_cuda" and device.type != "cuda":
        packed_renderer_name = "torch"
    packed_renderer = {
        "torch": dragonviews.sample_at_packed,
        "triton_cuda": lambda sheets, parameters, xy, document_ids, device: (
            import_module("src.data.dragon_field_triton").sample_at_packed(
                sheets,
                parameters,
                xy,
                document_ids,
            )
        ),
    }[packed_renderer_name]

    def sample_points(
        parameters: torch.Tensor,
        xy: torch.Tensor,
        document_ids: torch.Tensor,
    ) -> torch.Tensor:
        return packed_renderer(
            sheets,
            parameters,
            xy,
            document_ids,
            device,
        )

    config_values = config if isinstance(config, Mapping) else vars(config)
    if device.type == "cpu" and bool(
        config_values.get("compile_cpu_renderer", False)
    ):
        sample_points = torch.compile(
            sample_points,
            fullgraph=True,
            dynamic=True,
        )

    def sample_lattice(
        parameters: torch.Tensor,
        height: int,
        width: int,
        start: int,
        stop: int,
    ) -> torch.Tensor:
        ordinals = torch.arange(
            start,
            stop,
            dtype=torch.int64,
            device=device,
        )
        columns = ordinals.remainder(width).to(dtype)
        rows = torch.div(
            ordinals,
            width,
            rounding_mode="floor",
        ).to(dtype)
        height_value = torch.scalar_tensor(
            height,
            dtype=torch.float32,
            device=device,
        )
        width_value = torch.scalar_tensor(
            width,
            dtype=torch.float32,
            device=device,
        )
        width_denominator = (width_value - 1.0).to(dtype)
        height_denominator = (height_value - 1.0).to(dtype)
        horizontal_scale = (
            width_value / height_value
        ).sqrt().to(dtype)
        vertical_scale = (
            height_value / width_value
        ).sqrt().to(dtype)
        xy = torch.stack(
            (
                (
                    -1.0
                    + 2.0 * columns / width_denominator
                )
                * horizontal_scale,
                (
                    -1.0
                    + 2.0 * rows / height_denominator
                )
                * vertical_scale,
            ),
            dim=-1,
        )
        return (
            dragonviews.sample_at(
                sheets,
                parameters,
                xy.unsqueeze(0),
                device,
            )[0]
            .transpose(0, 1)
            .contiguous()
        )

    transform = (
        str(_config_value(config, "transform"))
        if serialization is None
        else serialization.transform
    )
    levels = (
        int(_config_value(config, "levels"))
        if serialization is None
        else serialization.levels
    )
    cells_per_brick = (
        int(_config_value(config, "cells_per_brick"))
        if serialization is None
        else serialization.cells_per_brick
    )
    scale_depth_configuration = config_values.get("scale_depth")
    scale_depth = (
        None
        if scale_depth_configuration is None
        or (serialization is not None and not serialization.variable_depth)
        else ScaleDepthSampling.from_configuration(
            scale_depth_configuration,
            maximum_levels=levels,
        )
    )
    return DragonSource(
        sheets=sheets,
        channels=int(_config_value(config, "channels")),
        levels=levels,
        scale_depth=scale_depth,
        cells_per_brick=cells_per_brick,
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
        explicit_shapes=tuple(
            (int(shape[0]), int(shape[1]))
            for shape in (
                geometry["shapes"]
                if isinstance(geometry, Mapping)
                else geometry.shapes
            )
        ),
        device=device,
        dtype=dtype,
        transform=transform,
        sample_points=sample_points,
        sample_lattice=sample_lattice,
    )


def prepare(
    source: DragonSource,
    sample_keys: tuple[object, ...],
) -> CoefficientBatch:
    """Map independent identities to one packed heterogeneous coefficient batch."""

    sample_indices = tuple(int(sample_key) for sample_key in sample_keys)
    layouts = tuple(
        _draw_layout(source, sample_key)
        for sample_key in sample_keys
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

    analyze_single = (
        analyze_haar_single_scanlines
        if source.transform == "haar"
        else analyze_cdf97_single_scanlines
    )
    analyze_packed = (
        analyze_haar_packed_scanlines
        if source.transform == "haar"
        else analyze_cdf97_packed_scanlines
    )
    bands = None
    if len({layout.levels for layout in layouts}) == 1:
        common_levels = layouts[0].levels
        bands = (
            analyze_single(
                lambda start, stop: source.sample_lattice(
                    parameters,
                    shapes[0][0],
                    shapes[0][1],
                    start,
                    stop,
                ),
                shape=shapes[0],
                levels=common_levels,
                maximum_points_per_call=(
                    source.maximum_sampling_points_per_call
                ),
            )
            if len(shapes) == 1
            else analyze_packed(
                sample_points,
                shapes=shapes,
                levels=common_levels,
                device=source.device,
                maximum_points_per_call=(
                    source.maximum_sampling_points_per_call
                ),
                dtype=source.dtype,
            )
        )
    if bands is not None:
        bricks = pack_packed_subbands(bands, layouts)
        return pack_bricks(
            bricks,
            layouts,
            tuple(parameters[index] for index in range(parameters.shape[0])),
        )

    documents = []
    for index, layout in enumerate(layouts):
        document_parameters = parameters[index : index + 1]
        document_bands = analyze_single(
            lambda start, stop, p=document_parameters, layout=layout: (
                source.sample_lattice(
                    p,
                    layout.height,
                    layout.width,
                    start,
                    stop,
                )
            ),
            shape=(layout.height, layout.width),
            levels=layout.levels,
            maximum_points_per_call=source.maximum_sampling_points_per_call,
        )
        documents.append(
            CoefficientDocument(
                bricks=pack_packed_subbands(document_bands, (layout,)),
                layout=layout,
                source_parameters=parameters[index],
            )
        )
    return pack_documents(tuple(documents))


def _draw_layout(
    source: DragonSource,
    sample_key: object,
) -> CoefficientLayout:
    sample_index = int(sample_key)
    maximum_scale_count = sample_maximum_scale_count(sample_key)
    if source.explicit_shapes:
        shapes = (
            source.explicit_shapes
            if source.scale_depth is None
            else tuple(
                shape
                for shape in source.explicit_shapes
                if source.scale_depth.shape_is_admitted(
                    *shape,
                    maximum_scale_count=maximum_scale_count,
                )
            )
        )
        if not shapes:
            raise ValueError(
                "the active scale frontier admits none of the configured "
                "dragon shapes"
            )
        height, width = shapes[sample_index % len(shapes)]
        return CoefficientLayout(
            height=height,
            width=width,
            channels=source.channels,
            levels=_levels_for_shape(
                source,
                height,
                width,
                maximum_scale_count=maximum_scale_count,
            ),
            cells_per_brick=source.cells_per_brick,
            transform=source.transform,
        )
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
        levels=_levels_for_shape(
            source,
            height,
            width,
            maximum_scale_count=maximum_scale_count,
        ),
        cells_per_brick=source.cells_per_brick,
        transform=source.transform,
    )


def _levels_for_shape(
    source: DragonSource,
    height: int,
    width: int,
    *,
    maximum_scale_count: int | None,
) -> int:
    return (
        source.levels
        if source.scale_depth is None
        else source.scale_depth.levels_for_shape(
            height,
            width,
            maximum_scale_count=maximum_scale_count,
        )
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
