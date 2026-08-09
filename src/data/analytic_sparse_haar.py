"""Flat tensor ABI for adaptive coefficient-native analytic Haar analysis.

Logical image geometry is exact int64 metadata.  Raster regions, coefficient
planes, capacity masks, per-document result tuples, and source-specific
adapters are outside this boundary.  Every tensor field is an ordinary DLPack
producer and model-boundary lowering consists only of tensor views.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class PackedAnalyticFieldGeometry:
    """Packed source geometry and conservative analytic support components.

    ``image_sizes`` is int64 ``[D, 2]`` in ``(height, width)`` order.
    ``levels`` is int64 ``[D]``. ``support_bounds`` is int64 ``[S, 4]`` in
    exact pixel-edge ``(top, left, bottom, right)`` coordinates and is keyed by
    int64 ``support_document_ids[S]``.  No floating coordinate is admitted
    until the final point-evaluator operand.
    """

    image_sizes: torch.Tensor
    levels: torch.Tensor
    relative_epsilon: torch.Tensor
    support_document_ids: torch.Tensor
    support_bounds: torch.Tensor
    maximum_scale_count: int
    maximum_spatial_bit_count: int
    channels: int
    cells_per_brick: int


@dataclass(frozen=True, slots=True)
class FixedTensorProductQuadrature:
    """One fixed unit-interval rule shared by every visited dyadic node."""

    abscissae: torch.Tensor
    weights: torch.Tensor


@dataclass(frozen=True, slots=True)
class AnalyticFieldPointBatch:
    """One packed evaluator operand spanning a complete adaptive frontier."""

    document_ids: torch.Tensor
    coordinates: torch.Tensor


@dataclass(frozen=True, slots=True)
class AnalyticDyadicRowBatch:
    """Exact physical-row regions presented to the variation operation."""

    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    bounds: torch.Tensor
    spans: torch.Tensor


AnalyticFieldEvaluator = Callable[[AnalyticFieldPointBatch], torch.Tensor]
AnalyticVariationBound = Callable[[AnalyticDyadicRowBatch], torch.Tensor]
AnalyticRMSOperation = Callable[[PackedAnalyticFieldGeometry], torch.Tensor]


@dataclass(frozen=True, slots=True)
class SparseHaarScaleView:
    """Validation-free views of one scale in a flat packed publication."""

    values: torch.Tensor
    document_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    document_offsets: torch.Tensor
    document_capacities: torch.Tensor


@dataclass(frozen=True, slots=True)
class PackedSparseHaarCoefficients:
    """One flat scale-major sparse coefficient tensor program.

    Row-leading fields have length K.  ``values`` has fixed physical width
    ``3 * channels * cells_per_brick``; approximation rows occupy its leading
    ``channels * cells_per_brick`` columns.  Remaining fields are O(D*S).
    Rows are ordered scale-major then document-major then Morton-ordinal.
    ``scale_offsets`` and ``scale_document_offsets`` contain global offsets
    into the same K-row storage.
    """

    values: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor
    scale_capacities: torch.Tensor
    document_scale_counts: torch.Tensor
    field_geometry: torch.Tensor
    document_rms: torch.Tensor
    ground_truth_scale_squared_sums: torch.Tensor
    ground_truth_scale_valid_counts: torch.Tensor
    log_relative_epsilon: torch.Tensor
    channels: int
    cells_per_brick: int

    def scale_view(self, scale: int) -> SparseHaarScaleView:
        """Lower one scale by narrowing existing storage, without repacking."""

        start = self.scale_offsets[scale]
        length = self.scale_offsets[scale + 1] - start
        value_width = (
            self.channels * self.cells_per_brick
            if scale == 0
            else 3 * self.channels * self.cells_per_brick
        )
        return SparseHaarScaleView(
            values=self.values.narrow(0, start, length).narrow(
                1, 0, value_width
            ),
            document_ids=self.document_ids.narrow(0, start, length),
            ordinals=self.ordinals.narrow(0, start, length),
            valid_counts=self.valid_counts.narrow(0, start, length),
            significant=self.significant.narrow(0, start, length),
            successor_masks=self.successor_masks.narrow(0, start, length),
            document_offsets=self.scale_document_offsets[scale],
            document_capacities=self.scale_capacities[:, scale],
        )

    def dlpack_tensors(self) -> tuple[torch.Tensor, ...]:
        """Expose the canonical tensor publication without copying or checks."""

        return (
            self.values,
            self.document_ids,
            self.scale_ids,
            self.ordinals,
            self.valid_counts,
            self.significant,
            self.successor_masks,
            self.scale_offsets,
            self.scale_document_offsets,
            self.scale_capacities,
            self.document_scale_counts,
            self.field_geometry,
            self.document_rms,
            self.ground_truth_scale_squared_sums,
            self.ground_truth_scale_valid_counts,
            self.log_relative_epsilon,
        )


def dyadic_scale_spans(
    levels: torch.Tensor,
    scale: int,
) -> torch.Tensor:
    """Return exact pixel-edge side lengths for one coefficient scale."""

    exponent = levels if scale <= 1 else levels - scale + 1
    return torch.ones_like(levels).bitwise_left_shift(exponent)


def dyadic_scale_shapes(
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    scale: int,
) -> torch.Tensor:
    """Return exact ceil-divided coefficient-cell geometry as int64."""

    spans = dyadic_scale_spans(levels, scale)
    return torch.div(
        image_sizes + spans[:, None] - 1,
        spans[:, None],
        rounding_mode="floor",
    )


def dyadic_scale_capacities(
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    scale: int,
    cells_per_brick: int,
) -> torch.Tensor:
    """Return Python-unbounded logical row capacities in int64 tensor form."""

    shapes = dyadic_scale_shapes(image_sizes, levels, scale)
    cell_counts = shapes[:, 0] * shapes[:, 1]
    return torch.div(
        cell_counts + cells_per_brick - 1,
        cells_per_brick,
        rounding_mode="floor",
    )


def fixed_gauss_legendre_two_point(
    reference: torch.Tensor,
) -> FixedTensorProductQuadrature:
    """Construct the fixed two-point Gauss-Legendre rule on ``[0, 1]``."""

    return FixedTensorProductQuadrature(
        abscissae=reference.new_tensor((
            0.21132486540518713,
            0.7886751345948129,
        )),
        weights=reference.new_tensor((0.5, 0.5)),
    )


def analyze_batched_analytic_sparse_haar(
    geometry: PackedAnalyticFieldGeometry,
    evaluate_points: AnalyticFieldEvaluator,
    bound_variation: AnalyticVariationBound,
    measure_rms: AnalyticRMSOperation,
    quadrature: FixedTensorProductQuadrature,
) -> PackedSparseHaarCoefficients:
    """Adaptively analyze one analytic batch into the flat sparse ABI.

    ``measure_rms`` defines the source's analytic normalization without a
    raster traversal. ``bound_variation`` must conservatively upper-bound all
    coefficients in each supplied row and its descendants; looseness changes
    work but never the admitted coefficient set.  The implementation lands in
    the follow-up engine commit after this independently usable ABI checkpoint.
    """

    raise NotImplementedError(
        "adaptive analytic sparse Haar execution follows the ABI checkpoint"
    )


__all__ = [
    "AnalyticDyadicRowBatch",
    "AnalyticFieldEvaluator",
    "AnalyticFieldPointBatch",
    "AnalyticRMSOperation",
    "AnalyticVariationBound",
    "FixedTensorProductQuadrature",
    "PackedAnalyticFieldGeometry",
    "PackedSparseHaarCoefficients",
    "SparseHaarScaleView",
    "analyze_batched_analytic_sparse_haar",
    "dyadic_scale_capacities",
    "dyadic_scale_shapes",
    "dyadic_scale_spans",
    "fixed_gauss_legendre_two_point",
]
