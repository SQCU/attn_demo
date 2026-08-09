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
)
from src.data.dragon_field_triton import sample_at_packed_tensors
from src.data.image_serialization import ImageCoefficientSerialization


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

    del source, sample_ids, maximum_scale_count
    raise RuntimeError(
        "Dragon analytic preparation requires the exact AOT batched "
        "established-generator artifact"
    )


__all__ = [
    "DragonAnalyticBatch",
    "DragonAnalyticSparseHaarSource",
    "open_source",
    "prepare_batch",
]
