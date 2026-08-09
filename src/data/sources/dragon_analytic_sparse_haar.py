"""Tensor-only Dragon source for the adaptive analytic sparse Haar engine."""

from collections.abc import Mapping
from dataclasses import dataclass
import math

import dragonviews
import torch

from src.data.analytic_sparse_haar import (
    AnalyticDyadicRowBatch,
    AnalyticFieldPointBatch,
    PackedAnalyticFieldGeometry,
    PackedSparseHaarCoefficients,
    analyze_batched_analytic_sparse_haar,
    fixed_gauss_legendre_two_point,
)
from src.data.dragon_field_triton import sample_at_packed_tensors
from src.data.image_serialization import ImageCoefficientSerialization


_HASH_MASK = (1 << 63) - 1
_HASH_MULTIPLIER = 2862933555777941757
_HASH_INCREMENT = 3037000493


@dataclass(frozen=True, slots=True)
class DragonAnalyticSparseHaarSource:
    turns: torch.Tensor
    amplitudes: torch.Tensor
    crinkle: torch.Tensor
    planes: torch.Tensor
    sampling_seed: int
    target_coarsest_dimension: int
    minimum_levels: int
    minimum_aspect_ratio: float
    maximum_aspect_ratio: float
    depth_step_probability: float
    relative_epsilon: float
    channels: int
    cells_per_brick: int
    winding_count: int


@dataclass(frozen=True, slots=True)
class DragonAnalyticBatch:
    source: DragonAnalyticSparseHaarSource
    geometry: PackedAnalyticFieldGeometry
    parameters: torch.Tensor

    def evaluate_points(self, points: AnalyticFieldPointBatch) -> torch.Tensor:
        sizes = self.geometry.image_sizes.index_select(
            0, points.document_ids
        ).to(points.coordinates.dtype)
        aspect = sizes[:, 1] / sizes[:, 0]
        xy = torch.stack((
            (-1.0 + 2.0 * points.coordinates[:, 1]) * aspect.sqrt(),
            (-1.0 + 2.0 * points.coordinates[:, 0]) / aspect.sqrt(),
        ), dim=1)
        return sample_at_packed_tensors(
            self.parameters,
            xy,
            points.document_ids,
            turns=self.source.turns,
            amplitudes=self.source.amplitudes,
            crinkle=self.source.crinkle,
            planes=self.source.planes,
            winding_count=self.source.winding_count,
        )

    def bound_variation(self, rows: AnalyticDyadicRowBatch) -> torch.Tensor:
        colors = self.parameters[:, 12:24].reshape(-1, 4, 3)
        channel_ranges = colors.amax(1) - colors.amin(1)
        maximum_range = channel_ranges.amax(1).index_select(
            0, rows.document_ids
        )
        return maximum_range * rows.spans.to(maximum_range.dtype)

    def measure_rms(
        self,
        geometry: PackedAnalyticFieldGeometry,
    ) -> torch.Tensor:
        del geometry
        return self.parameters[:, 12:24].abs().amax(1)


def _uniform(
    sample_ids: torch.Tensor,
    stream: int,
    *,
    seed: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    values = (
        sample_ids
        ^ ((seed + (stream + 1) * _HASH_INCREMENT) & _HASH_MASK)
    )
    values = (
        values * _HASH_MULTIPLIER + _HASH_INCREMENT
    ).bitwise_and(_HASH_MASK)
    values = values ^ values.bitwise_right_shift(29)
    return values.to(dtype) / float(_HASH_MASK)


def _normal(
    sample_ids: torch.Tensor,
    stream: int,
    *,
    seed: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    first = _uniform(sample_ids, stream, seed=seed, dtype=dtype).clamp_min(
        torch.finfo(dtype).tiny
    )
    second = _uniform(sample_ids, stream + 1, seed=seed, dtype=dtype)
    return (-2.0 * first.log()).sqrt() * torch.cos(2.0 * torch.pi * second)


def _parameters(
    source: DragonAnalyticSparseHaarSource,
    sample_ids: torch.Tensor,
) -> torch.Tensor:
    dtype = source.turns.dtype
    uniforms = torch.stack(tuple(
        _uniform(
            sample_ids, stream, seed=source.sampling_seed, dtype=dtype
        )
        for stream in range(21)
    ), dim=1)
    quaternion = torch.stack(tuple(
        _normal(
            sample_ids, 32 + 2 * stream,
            seed=source.sampling_seed,
            dtype=dtype,
        )
        for stream in range(4)
    ), dim=1)
    graphics = torch.stack(tuple(
        _normal(
            sample_ids, 48 + 2 * stream,
            seed=source.sampling_seed,
            dtype=dtype,
        )
        for stream in range(2)
    ), dim=1)
    return torch.cat((
        torch.floor(uniforms[:, :1] * source.turns.shape[0]),
        quaternion,
        0.5 * uniforms[:, 1:2] - 0.25,
        2.0 * torch.pi * uniforms[:, 2:3],
        torch.exp(0.9 * uniforms[:, 3:5] - 0.45),
        0.5 * uniforms[:, 5:6] - 0.25,
        0.7 * uniforms[:, 6:8] - 0.35,
        uniforms[:, 8:20],
        2.0 * torch.pi * uniforms[:, 20:21],
        graphics,
    ), dim=1)


def _geometry(
    source: DragonAnalyticSparseHaarSource,
    sample_ids: torch.Tensor,
    maximum_scale_count: int,
) -> PackedAnalyticFieldGeometry:
    dtype = source.turns.dtype
    depth_draw = _uniform(
        sample_ids, 64, seed=source.sampling_seed, dtype=dtype
    )
    steps = torch.floor(
        torch.log1p(-depth_draw)
        / math.log(source.depth_step_probability)
    ).to(torch.int64)
    maximum_levels = maximum_scale_count - 1
    levels = torch.maximum(
        torch.full_like(sample_ids, source.minimum_levels),
        torch.full_like(sample_ids, maximum_levels) - steps,
    )
    aspect_draw = _uniform(
        sample_ids, 65, seed=source.sampling_seed, dtype=dtype
    )
    aspect = torch.exp(
        math.log(source.minimum_aspect_ratio)
        + aspect_draw
        * math.log(
            source.maximum_aspect_ratio / source.minimum_aspect_ratio
        )
    )
    coarsest = source.target_coarsest_dimension
    root_heights = torch.where(
        aspect.ge(1.0),
        torch.round(coarsest / aspect).clamp_min(1),
        torch.full_like(aspect, coarsest),
    ).to(torch.int64)
    root_widths = torch.where(
        aspect.ge(1.0),
        torch.full_like(aspect, coarsest),
        torch.round(coarsest * aspect).clamp_min(1),
    ).to(torch.int64)
    sizes = torch.stack((
        root_heights.bitwise_left_shift(levels),
        root_widths.bitwise_left_shift(levels),
    ), dim=1)
    documents = torch.arange(sample_ids.shape[0], device=sample_ids.device)
    support_bounds = torch.stack((
        torch.zeros_like(documents),
        torch.zeros_like(documents),
        sizes[:, 0],
        sizes[:, 1],
    ), dim=1)
    return PackedAnalyticFieldGeometry(
        image_sizes=sizes,
        levels=levels,
        relative_epsilon=torch.full(
            (sample_ids.shape[0],),
            source.relative_epsilon,
            dtype=dtype,
            device=sample_ids.device,
        ),
        support_document_ids=documents,
        support_bounds=support_bounds,
        maximum_scale_count=maximum_scale_count,
        maximum_spatial_bit_count=(
            source.target_coarsest_dimension.bit_length()
            + maximum_levels
        ),
        channels=source.channels,
        cells_per_brick=source.cells_per_brick,
    )


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
) -> DragonAnalyticSparseHaarSource:
    values = config if isinstance(config, Mapping) else vars(config)
    if str(values["packed_renderer"]) != "triton_cuda":
        raise ValueError("analytic Dragon execution requires triton_cuda")
    geometry = values["geometry"]
    scale_depth = values["scale_depth"]
    dtype = getattr(torch, str(values["dtype"]))
    sheets = dragonviews.sheet_pool(
        int(values["mesh_pool_size"]),
        int(values["mesh_seed"]),
        device,
        crinkle_res=int(values["crinkle_resolution"]),
        dtype=dtype,
        crinkle_cache_path=values["crinkle_cache_path"],
    )
    return DragonAnalyticSparseHaarSource(
        turns=sheets.turns,
        amplitudes=sheets.amplitudes,
        crinkle=sheets[0].crinkle_grid,
        planes=sheets.planes,
        sampling_seed=int(values["sampling_seed"]),
        target_coarsest_dimension=int(
            scale_depth["target_coarsest_dimension"]
        ),
        minimum_levels=int(scale_depth["minimum_levels"]),
        minimum_aspect_ratio=float(geometry["minimum_aspect_ratio"]),
        maximum_aspect_ratio=float(geometry["maximum_aspect_ratio"]),
        depth_step_probability=float(geometry["depth_step_probability"]),
        relative_epsilon=float(values["relative_epsilon"]),
        channels=int(values["channels"]),
        cells_per_brick=serialization.cells_per_brick,
        winding_count=sheets.windings,
    )


def prepare_batch(
    source: DragonAnalyticSparseHaarSource,
    sample_ids: torch.Tensor,
    *,
    maximum_scale_count: int,
) -> PackedSparseHaarCoefficients:
    """Execute one tensor-native Dragon batch through the analytic engine."""

    batch = DragonAnalyticBatch(
        source=source,
        geometry=_geometry(source, sample_ids, maximum_scale_count),
        parameters=_parameters(source, sample_ids),
    )
    return analyze_batched_analytic_sparse_haar(
        batch.geometry,
        batch.evaluate_points,
        batch.bound_variation,
        batch.measure_rms,
        fixed_gauss_legendre_two_point(source.turns),
    )


__all__ = [
    "DragonAnalyticBatch",
    "DragonAnalyticSparseHaarSource",
    "open_source",
    "prepare_batch",
]
