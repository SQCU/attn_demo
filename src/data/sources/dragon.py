"""Pure-data procedural source for the continuous dragon-view field."""

from collections.abc import Mapping
import math
from importlib import import_module
from typing import NamedTuple

import torch

from src.data.sources import dragonviews
from src.data.header import (
    PackedSubbands,
    analyze_haar_flat_values,
)


class BoundedLogAreaDragonGeometry(NamedTuple):
    """One literal bounded-log-area source sampling case."""

    explicit_shapes: tuple[tuple[int, int], ...]
    minimum_coefficients: int
    maximum_coefficients: int
    minimum_aspect_ratio: float
    maximum_aspect_ratio: float
    dimension_quantum: int


class DragonSource(NamedTuple):
    """Opened source state and immutable sampling operands only."""

    sheets: dragonviews.DragonSheetPool
    channels: int
    sampling_seed: int
    maximum_sampling_points_per_call: int
    device: torch.device
    dtype: torch.dtype
    packed_renderer: str
    geometry: BoundedLogAreaDragonGeometry


class DragonHaarDocumentRecipe(NamedTuple):
    """Value-free identity, domain, and renderer operands for one document."""

    source_identity: int
    shape: tuple[int, int]
    parameters: torch.Tensor


def open_source(
    *,
    config: Mapping[str, object],
    device: torch.device,
) -> DragonSource:
    """Open the one declared dragon sampling case without behavior capture."""

    match config:
        case {
            "mesh_pool_size": int() as mesh_pool_size,
            "mesh_seed": int() as mesh_seed,
            "crinkle_resolution": int() as crinkle_resolution,
            "maximum_sampling_points_per_call": int() as maximum_points,
            "channels": int() as channels,
            "sampling_seed": int() as sampling_seed,
            "dtype": "float32",
            "packed_renderer": ("torch" | "triton_cuda") as packed_renderer,
            "geometry": {
                "sampling": "bounded_log_area_v1",
                "shapes": list() as shape_values,
                "minimum_coefficients": int() as minimum_coefficients,
                "maximum_coefficients": int() as maximum_coefficients,
                "minimum_aspect_ratio": (
                    int() | float()
                ) as minimum_aspect_ratio,
                "maximum_aspect_ratio": (
                    int() | float()
                ) as maximum_aspect_ratio,
                "dimension_quantum": int() as dimension_quantum,
                **geometry_remaining,
            },
            **remaining,
        }:
            match tuple(remaining), tuple(geometry_remaining):
                case (), ():
                    pass
                case unsupported:
                    raise TypeError(
                        f"unsupported dragon source operands {unsupported!r}"
                    )
        case unsupported:
            raise TypeError(f"unsupported dragon source case {unsupported!r}")

    sheets = dragonviews.sheet_pool(
        mesh_pool_size,
        mesh_seed,
        device,
        crinkle_res=crinkle_resolution,
        dtype=torch.float32,
        crinkle_cache_path=None,
    )
    return DragonSource(
        sheets=sheets,
        channels=channels,
        sampling_seed=sampling_seed,
        maximum_sampling_points_per_call=maximum_points,
        device=device,
        dtype=torch.float32,
        packed_renderer=packed_renderer,
        geometry=BoundedLogAreaDragonGeometry(
            explicit_shapes=tuple(
                (int(shape[0]), int(shape[1]))
                for shape in shape_values
            ),
            minimum_coefficients=minimum_coefficients,
            maximum_coefficients=maximum_coefficients,
            minimum_aspect_ratio=float(minimum_aspect_ratio),
            maximum_aspect_ratio=float(maximum_aspect_ratio),
            dimension_quantum=dimension_quantum,
        ),
    )


def dragon_haar_subband_documents(
    source: DragonSource,
    source_identities: tuple[int, ...],
    *,
    levels: int,
) -> tuple[PackedSubbands, ...]:
    """Analyze every identity by the same named single-document Haar path."""

    return tuple(
        analyze_haar_flat_values(
            sample_dragon_document(source, recipe.parameters, recipe.shape),
            shape=recipe.shape,
            levels=levels,
        )
        for recipe in dragon_haar_document_recipes(
            source,
            source_identities,
        )
    )


def dragon_haar_document_recipes(
    source: DragonSource,
    source_identities: tuple[int, ...],
) -> tuple[DragonHaarDocumentRecipe, ...]:
    """Resolve all non-value analysis operands before field evaluation."""

    return tuple(
        DragonHaarDocumentRecipe(
            source_identity=source_identity,
            shape=dragon_document_shape(source, source_identity),
            parameters=dragonviews.draw_params(
                1,
                len(source.sheets),
                _stream_seed(source.sampling_seed, source_identity, 1),
            ).to(
                device=source.device,
                dtype=source.dtype,
                non_blocking=source.device.type == "cuda",
            ),
        )
        for source_identity in source_identities
    )


def dragon_document_shape(
    source: DragonSource,
    source_identity: int,
) -> tuple[int, int]:
    """Draw one document shape from the selected pure-data geometry case."""

    match source.geometry:
        case BoundedLogAreaDragonGeometry(explicit_shapes=()) as geometry:
            shape_generator = torch.Generator().manual_seed(
                _stream_seed(source.sampling_seed, source_identity, 0)
            )
            area_draw, aspect_draw = torch.rand(
                2,
                generator=shape_generator,
            ).tolist()
            log_area = math.log(geometry.minimum_coefficients) + area_draw * math.log(
                geometry.maximum_coefficients / geometry.minimum_coefficients
            )
            log_aspect = math.log(
                geometry.minimum_aspect_ratio
            ) + aspect_draw * math.log(
                geometry.maximum_aspect_ratio / geometry.minimum_aspect_ratio
            )
            area = math.exp(log_area)
            aspect = math.exp(log_aspect)
            return (
                _quantize_dimension(
                    math.sqrt(area / aspect),
                    geometry.dimension_quantum,
                ),
                _quantize_dimension(
                    math.sqrt(area * aspect),
                    geometry.dimension_quantum,
                ),
            )
        case BoundedLogAreaDragonGeometry(explicit_shapes=shapes):
            return shapes[int(source_identity) % len(shapes)]


def sample_dragon_document(
    source: DragonSource,
    parameters: torch.Tensor,
    shape: tuple[int, int],
) -> torch.Tensor:
    """Sample one flat field through the explicitly configured renderer."""

    height, width = shape
    sampled_spans = []
    point_count = height * width
    for start in range(0, point_count, source.maximum_sampling_points_per_call):
        stop = min(point_count, start + source.maximum_sampling_points_per_call)
        ordinals = torch.arange(
            start,
            stop,
            dtype=torch.int64,
            device=source.device,
        )
        columns = ordinals.remainder(width).to(source.dtype)
        rows = torch.div(ordinals, width, rounding_mode="floor").to(source.dtype)
        height_value = torch.scalar_tensor(
            height,
            dtype=source.dtype,
            device=source.device,
        )
        width_value = torch.scalar_tensor(
            width,
            dtype=source.dtype,
            device=source.device,
        )
        xy = torch.stack(
            (
                (-1.0 + 2.0 * columns / (width_value - 1.0))
                * (width_value / height_value).sqrt(),
                (-1.0 + 2.0 * rows / (height_value - 1.0))
                * (height_value / width_value).sqrt(),
            ),
            dim=1,
        )
        sampled_spans.append(
            sample_dragon_points(
                source,
                parameters,
                xy,
                torch.zeros_like(ordinals),
            )
        )
    return torch.cat(sampled_spans)


def sample_dragon_points(
    source: DragonSource,
    parameters: torch.Tensor,
    xy: torch.Tensor,
    document_ids: torch.Tensor,
) -> torch.Tensor:
    """Evaluate packed points through one explicit renderer case."""

    match source.packed_renderer:
        case "torch":
            return dragonviews.sample_at_packed(
                source.sheets,
                parameters,
                xy,
                document_ids,
                source.device,
            )
        case "triton_cuda":
            return import_module(
                "src.data.dragon_field_triton"
            ).sample_at_packed(
                source.sheets,
                parameters,
                xy,
                document_ids,
            )
        case unsupported:
            raise TypeError(f"unsupported dragon renderer {unsupported!r}")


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
