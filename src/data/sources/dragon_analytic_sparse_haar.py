"""Tensor-only Dragon source for the adaptive analytic sparse Haar engine."""

from collections.abc import Mapping
from dataclasses import dataclass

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
from src.data.dragon_draw_params_aot import (
    draw_dragon_params,
    draw_open_dyadic_geometry,
    load_dragon_draw_params_artifact,
)
from src.data.dragon_field_triton import sample_at_packed_tensors
from src.data.image_serialization import ImageCoefficientSerialization


DRAGON_SOURCE_KIND_ID = 1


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
        parameters = self.parameters.index_select(0, rows.document_ids)
        sizes = self.geometry.image_sizes.index_select(
            0, rows.document_ids
        ).to(parameters.dtype)
        aspect = sizes[:, 1] / sizes[:, 0]
        horizontal = aspect.sqrt()
        vertical = aspect.rsqrt()
        top, left, bottom, right = rows.bounds.to(parameters.dtype).unbind(1)
        xs = torch.stack((
            (-1.0 + 2.0 * left / sizes[:, 1]) * horizontal,
            (-1.0 + 2.0 * right / sizes[:, 1]) * horizontal,
        ), 1)
        ys = torch.stack((
            (-1.0 + 2.0 * top / sizes[:, 0]) * vertical,
            (-1.0 + 2.0 * bottom / sizes[:, 0]) * vertical,
        ), 1)
        x = xs[:, (0, 1, 0, 1)]
        y = ys[:, (0, 0, 1, 1)]
        angle = parameters[:, 6, None]
        sine, cosine = angle.sin(), angle.cos()
        plane_x = (
            x * cosine * parameters[:, 7, None]
            + y * (-sine * parameters[:, 7, None] + parameters[:, 9, None])
            + parameters[:, 10, None]
        )
        plane_y = (
            x * sine * parameters[:, 8, None]
            + y * cosine * parameters[:, 8, None]
            + parameters[:, 11, None]
        )
        quaternion = parameters[:, 1:5]
        quaternion = quaternion / quaternion.square().sum(1, keepdim=True).sqrt()
        qw, qx, qy, qz = quaternion.unbind(1)
        r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r01 = 2.0 * (qx * qy - qw * qz)
        r02 = 2.0 * (qx * qz + qw * qy)
        r10 = 2.0 * (qx * qy + qw * qz)
        r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r12 = 2.0 * (qy * qz - qw * qx)
        r20 = 2.0 * (qx * qz - qw * qy)
        r21 = 2.0 * (qy * qz + qw * qx)
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
        offset = parameters[:, 5, None]
        px = plane_x * r00[:, None] + plane_y * r01[:, None] + offset * r02[:, None]
        py = plane_x * r10[:, None] + plane_y * r11[:, None] + offset * r12[:, None]
        pz = plane_x * r20[:, None] + plane_y * r21[:, None] + offset * r22[:, None]
        projections = (
            torch.stack((px, py, pz), -1)[:, :, None, :]
            * self.source.planes[None, None, :, :]
        ).sum(-1)
        definitely_background = projections.amin(1).gt(
            0.7946544722917661
        ).any(1)
        colors = parameters[:, 12:24].reshape(-1, 4, 3)
        full_range = (colors.amax(1) - colors.amin(1)).amax(1)
        background_delta = (colors[:, 3] - colors[:, 2]).abs()
        phase_dx = 2.0 * horizontal * parameters[:, 25].abs()
        phase_dy = 2.0 * vertical * parameters[:, 26].abs()
        normalized_dx = (right - left) / sizes[:, 1]
        normalized_dy = (bottom - top) / sizes[:, 0]
        background_range = (
            background_delta
            * 0.5
            * (phase_dx * normalized_dx + phase_dy * normalized_dy)[:, None]
        ).amax(1).minimum(full_range)
        coefficient_range = torch.where(
            definitely_background, background_range, full_range
        )
        return coefficient_range * rows.spans.to(coefficient_range.dtype)

    def measure_rms(
        self,
        geometry: PackedAnalyticFieldGeometry,
    ) -> torch.Tensor:
        # This fixed 16x16 Gauss-midpoint field quadrature is part of the
        # coefficient-source definition.  Its cost is O(documents), never
        # image area, and it measures the rendered field rather than using a
        # color-range upper bound as a different epsilon normalization.
        side = 16
        axis = (
            torch.arange(
                side,
                dtype=self.parameters.dtype,
                device=geometry.image_sizes.device,
            )
            + 0.5
        ) / side
        rows, columns = torch.meshgrid(axis, axis, indexing="ij")
        points = torch.stack((rows.flatten(), columns.flatten()), dim=1)
        documents = torch.arange(
            geometry.image_sizes.shape[0], device=geometry.image_sizes.device
        )
        document_ids = documents[:, None].expand(-1, side * side).reshape(-1)
        values = self.evaluate_points(AnalyticFieldPointBatch(
            document_ids=document_ids,
            coordinates=points[None].expand(
                documents.shape[0], -1, -1
            ).reshape(-1, 2),
        )).reshape(documents.shape[0], side * side, self.source.channels)
        return values.float().square().mean((1, 2)).sqrt()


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
    load_dragon_draw_params_artifact()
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

    pinned_parameters = draw_dragon_params(
        sample_ids,
        sheet_count=source.turns.shape[0],
        sampling_seed=source.sampling_seed,
    )
    pinned_sizes, pinned_levels = draw_open_dyadic_geometry(
        sample_ids,
        sampling_seed=source.sampling_seed,
        maximum_scale_count=maximum_scale_count,
        target_coarsest_dimension=source.target_coarsest_dimension,
        minimum_levels=source.minimum_levels,
        minimum_aspect_ratio=source.minimum_aspect_ratio,
        maximum_aspect_ratio=source.maximum_aspect_ratio,
        depth_step_probability=source.depth_step_probability,
    )
    device = source.turns.device
    parameters = pinned_parameters.to(device, non_blocking=True)
    sizes = pinned_sizes.to(device, non_blocking=True)
    levels = pinned_levels.to(device, non_blocking=True)
    documents = torch.arange(sample_ids.shape[0], device=device)
    parameter_bytes = parameters.contiguous().view(torch.uint8).reshape(-1)
    byte_stride = parameters.shape[1] * parameters.element_size()
    geometry = PackedAnalyticFieldGeometry(
        image_sizes=sizes,
        levels=levels,
        relative_epsilon=torch.full(
            (sample_ids.shape[0],),
            source.relative_epsilon,
            dtype=parameters.dtype,
            device=device,
        ),
        support_document_ids=documents,
        support_bounds=torch.stack((
            torch.zeros_like(documents),
            torch.zeros_like(documents),
            sizes[:, 0],
            sizes[:, 1],
        ), 1),
        source_kind_ids=torch.full_like(documents, DRAGON_SOURCE_KIND_ID),
        source_parameter_bytes=parameter_bytes,
        source_parameter_offsets=(
            torch.arange(documents.shape[0] + 1, device=device) * byte_stride
        ),
        maximum_scale_count=maximum_scale_count,
        maximum_spatial_bit_count=(
            source.target_coarsest_dimension.bit_length()
            + maximum_scale_count - 1
        ),
        channels=source.channels,
        cells_per_brick=source.cells_per_brick,
    )
    batch = DragonAnalyticBatch(source, geometry, parameters)
    return analyze_batched_analytic_sparse_haar(
        geometry,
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
