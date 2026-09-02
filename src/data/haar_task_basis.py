"""Source-neutral Haar coefficient documents lowered through the task basis."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, NamedTuple

import torch

from .basis_rows import PackedBasisRowLayout
from .coefficient_population_preconditioning import (
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
)
from .document_lowering import (
    CompleteTaskBasisDocumentLayout,
)
from .sampled_fields import PackedScalarLaneToRGBPresentation


HaarPopulationClassLaw = Literal[
    "approximation_detail_v1",
    "orientation_v1",
]


class HaarTaskBasisConfig(NamedTuple):
    support_rms_law: str
    population_class_law: HaarPopulationClassLaw


class HaarTaskBasisSourcePlan(NamedTuple):
    """One common Haar layout around an opaque source-authored plan."""

    source_authority: object
    complete_layout: CompleteTaskBasisDocumentLayout
    source_identities: torch.Tensor
    source_shapes: torch.Tensor
    rgb_presentation: PackedScalarLaneToRGBPresentation


class HaarTaskBasisValueRequest(NamedTuple):
    """Requested source-authored addresses in caller row order."""

    addresses: torch.Tensor
    document_ids: torch.Tensor


def haar_coefficient_row_boundary(
    rows: PackedBasisRowLayout,
    source_shapes: torch.Tensor,
    population_class_law: HaarPopulationClassLaw,
) -> PackedCoefficientRowBoundary:
    """Declare Haar population coordinates and continuous-domain row scale.

    A discrete orthonormal coefficient on an ``H x W`` query grid is
    ``sqrt(H * W)`` times its coefficient under unit-domain quadrature.
    Uniform 2-D Haar detail dilation contributes a further ``2 ** (1-b)``
    at coarse-to-fine band ``b >= 1``.  Dividing by the returned factor
    therefore preserves the continuous coefficient under uniform query-grid
    refinement and expresses every detail octave in one dilation-covariant
    coordinate.  The approximation band has no detail-dilation factor.
    The required pure-data class law projects either the historically measured
    approximation/detail classes or explicit Haar orientation. This is a
    population coordinate and never selects a model path.
    """

    basis_rounds = rows.addresses[:, 0].to(torch.int64)
    match population_class_law:
        case "approximation_detail_v1":
            statistical_class_ids = basis_rounds.ne(0).to(torch.int64)
        case "orientation_v1":
            statistical_class_ids = rows.addresses[:, 3].to(torch.int64)
    row_shapes = source_shapes.to(
        dtype=torch.float64,
        device=rows.addresses.device,
    ).index_select(0, rows.document_ids)
    quadrature_factors = torch.sqrt(row_shapes[:, 0] * row_shapes[:, 1])
    detail_dilation_exponents = torch.where(
        basis_rounds.gt(1),
        1 - basis_rounds,
        torch.zeros_like(basis_rounds),
    )
    return PackedCoefficientRowBoundary(
        statistical_coordinates=PackedCoefficientRowStatisticalCoordinates(
            statistical_class_ids=statistical_class_ids,
            resolution_band_ids=basis_rounds,
        ),
        scale_covariant_factors=(
            quadrature_factors
            * torch.exp2(detail_dilation_exponents.to(torch.float64))
        ),
    )


def haar_task_basis_config_from_mapping(
    values: Mapping[str, object],
) -> HaarTaskBasisConfig:
    match values:
        case {
            "support_rms_law": (
                "document_coefficient_row_l2_rms_v1" as support_rms_law
            ),
            "population_class_law": (
                "approximation_detail_v1" | "orientation_v1"
            ) as population_class_law,
            **remaining,
        } if not remaining:
            return HaarTaskBasisConfig(support_rms_law, population_class_law)
        case unsupported:
            raise TypeError(
                f"unsupported Haar task-basis configuration {unsupported!r}"
            )


def compile_requested_haar_task_basis_values(
    plan: HaarTaskBasisSourcePlan,
    complete_row_storage_positions: torch.Tensor,
) -> HaarTaskBasisValueRequest:
    """Project stable complete storage positions to one pure source request."""

    rows = plan.complete_layout.prepared.rows
    positions = complete_row_storage_positions.to(
        dtype=torch.int64,
        device=rows.addresses.device,
    )
    return HaarTaskBasisValueRequest(
        addresses=rows.addresses.index_select(0, positions),
        document_ids=rows.document_ids.index_select(0, positions),
    )


__all__ = [
    "HaarTaskBasisConfig",
    "HaarPopulationClassLaw",
    "HaarTaskBasisSourcePlan",
    "HaarTaskBasisValueRequest",
    "compile_requested_haar_task_basis_values",
    "haar_task_basis_config_from_mapping",
    "haar_coefficient_row_boundary",
]
