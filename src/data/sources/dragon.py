"""Coefficient-native source for the continuous dragon-view field."""

from collections.abc import Callable, Mapping
import math
from importlib import import_module
from typing import NamedTuple

import torch

from src.data.sources import dragonviews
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
from src.data.open_image_geometry import OpenDyadicImageGeometry
from src.data.scale_depth_sampling import ScaleDepthSampling


class DragonSource(NamedTuple):
    sheets: dragonviews.DragonSheetPool
    channels: int
    sampling_seed: int
    maximum_sampling_points_per_call: int
    device: torch.device
    dtype: torch.dtype
    transform: str
    draw_layout: Callable[[int], CoefficientLayout]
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
        crinkle_cache_path=(
            config.get("crinkle_cache_path")
            if isinstance(config, Mapping)
            else getattr(config, "crinkle_cache_path", None)
        ),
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

    # Field-level callers (`field_sources` raster sampling) never serialize
    # coefficients, so serialization operands default to inert values; the
    # packed-brick dataset artifact path passes an explicit serialization.
    transform = (
        str(_config_value_or(config, "transform", "haar"))
        if serialization is None
        else serialization.transform
    )
    levels = (
        int(_config_value_or(config, "levels", 0))
        if serialization is None
        else serialization.levels
    )
    cells_per_brick = (
        int(_config_value_or(config, "cells_per_brick", 1))
        if serialization is None
        else serialization.cells_per_brick
    )
    config_values = config if isinstance(config, Mapping) else vars(config)
    scale_depth_configuration = config_values.get("scale_depth")
    scale_depth = (
        None
        if scale_depth_configuration is None
        or (serialization is not None and not serialization.variable_depth)
        else ScaleDepthSampling.from_configuration(
            scale_depth_configuration,
        )
    )
    channels = int(_config_value(config, "channels"))
    sampling_seed = int(_config_value(config, "sampling_seed"))
    geometry_values = geometry if isinstance(geometry, Mapping) else vars(geometry)
    geometry_kind = str(geometry_values["sampling"])
    if geometry_kind == "open_dyadic":
        if scale_depth_configuration is None:
            raise ValueError("open dyadic geometry requires scale_depth")
        open_geometry = OpenDyadicImageGeometry.from_configuration(
            scale_depth=scale_depth_configuration,
            geometry=geometry_values,
            sampling_seed=sampling_seed,
        )

        def draw_layout(source_identity: int) -> CoefficientLayout:
            sampled = open_geometry.sample(
                source_identity,
                maximum_scale_count=None,
            )
            return CoefficientLayout(
                height=sampled.height,
                width=sampled.width,
                channels=channels,
                levels=sampled.levels,
                cells_per_brick=cells_per_brick,
                transform=transform,
            )
    elif geometry_kind == "bounded_log_area_v1":
        if levels is None:
            raise ValueError(
                "bounded dragon geometry requires a fixed serialization depth"
            )
        explicit_shapes = tuple(
            (int(shape[0]), int(shape[1]))
            for shape in geometry_values["shapes"]
        )
        minimum_coefficients = int(geometry_values["minimum_coefficients"])
        maximum_coefficients = int(geometry_values["maximum_coefficients"])
        minimum_aspect_ratio = float(
            geometry_values["minimum_aspect_ratio"]
        )
        maximum_aspect_ratio = float(
            geometry_values["maximum_aspect_ratio"]
        )
        dimension_quantum = int(geometry_values["dimension_quantum"])

        def draw_layout(source_identity: int) -> CoefficientLayout:
            sample_index = int(source_identity)
            maximum_scale_count = None
            if explicit_shapes:
                shapes = (
                    explicit_shapes
                    if scale_depth is None
                    else tuple(
                        shape
                        for shape in explicit_shapes
                        if scale_depth.shape_is_admitted(
                            *shape,
                            maximum_scale_count=maximum_scale_count,
                        )
                    )
                )
                if not shapes:
                    raise ValueError(
                        "the active scale frontier admits none of the "
                        "configured dragon shapes"
                    )
                height, width = shapes[sample_index % len(shapes)]
            else:
                shape_generator = torch.Generator().manual_seed(
                    _stream_seed(sampling_seed, sample_index, 0)
                )
                area_draw, aspect_draw = torch.rand(
                    2,
                    generator=shape_generator,
                ).tolist()
                log_area = (
                    math.log(minimum_coefficients)
                    + area_draw
                    * math.log(
                        maximum_coefficients / minimum_coefficients
                    )
                )
                log_aspect = (
                    math.log(minimum_aspect_ratio)
                    + aspect_draw
                    * math.log(
                        maximum_aspect_ratio / minimum_aspect_ratio
                    )
                )
                area = math.exp(log_area)
                aspect = math.exp(log_aspect)
                height = _quantize_dimension(
                    math.sqrt(area / aspect),
                    dimension_quantum,
                )
                width = _quantize_dimension(
                    math.sqrt(area * aspect),
                    dimension_quantum,
                )
            document_levels = (
                levels
                if scale_depth is None
                else scale_depth.levels_for_shape(
                    height,
                    width,
                    maximum_scale_count=maximum_scale_count,
                )
            )
            return CoefficientLayout(
                height=height,
                width=width,
                channels=channels,
                levels=document_levels,
                cells_per_brick=cells_per_brick,
                transform=transform,
            )
    else:
        raise ValueError(f"unknown dragon geometry sampling mode {geometry_kind}")
    return DragonSource(
        sheets=sheets,
        channels=channels,
        sampling_seed=sampling_seed,
        maximum_sampling_points_per_call=int(
            _config_value(config, "maximum_sampling_points_per_call")
        ),
        device=device,
        dtype=dtype,
        transform=transform,
        draw_layout=draw_layout,
        sample_points=sample_points,
        sample_lattice=sample_lattice,
    )


def prepare(
    source: DragonSource,
    source_identities: tuple[int, ...],
) -> CoefficientBatch:
    """Map independent identities to one packed heterogeneous coefficient batch."""

    sample_indices = tuple(int(value) for value in source_identities)
    layouts = tuple(
        _draw_layout(source, source_identity)
        for source_identity in source_identities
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
    source_identity: int,
) -> CoefficientLayout:
    return source.draw_layout(source_identity)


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


def _config_value_or(config: object, name: str, default: object) -> object:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)
