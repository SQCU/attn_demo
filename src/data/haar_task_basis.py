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
from .haar_coefficient_source import PackedCompactHaarTaskBasisLayout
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
    coefficient_layout: (
        CompleteTaskBasisDocumentLayout | PackedCompactHaarTaskBasisLayout
    )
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

    match plan.coefficient_layout:
        case CompleteTaskBasisDocumentLayout() as complete:
            rows = complete.prepared.rows
            positions = complete_row_storage_positions.to(
                dtype=torch.int64,
                device=rows.addresses.device,
            )
            return HaarTaskBasisValueRequest(
                addresses=rows.addresses.index_select(0, positions),
                document_ids=rows.document_ids.index_select(0, positions),
            )
        case PackedCompactHaarTaskBasisLayout() as compact:
            positions = complete_row_storage_positions.to(
                dtype=torch.int64,
                device=compact.document_row_offsets.device,
            )
            total_rows = compact.document_row_offsets[-1]
            positions_in_range = positions.ge(0) & positions.lt(total_rows)
            documents = torch.searchsorted(
                compact.document_row_offsets[1:], positions, right=True
            )
            documents_in_range = documents.lt(
                compact.document_row_offsets.shape[0] - 1
            )
            safe_documents = documents.clamp_max(
                compact.document_row_offsets.shape[0] - 2
            )
            local_positions = positions - (
                compact.document_row_offsets.index_select(0, safe_documents)
            )
            plane_global_origins = (
                compact.document_row_offsets.index_select(
                    0, compact.plane_document_ids
                ) + compact.plane_complete_row_origins
            )
            planes = torch.searchsorted(
                plane_global_origins, positions, right=True
            ) - 1
            if plane_global_origins.shape[0] == 0:
                raise ValueError(
                    "a compact Haar layout must contain coefficient planes"
                )
            planes_in_range = planes.ge(0) & planes.lt(
                plane_global_origins.shape[0]
            )
            safe_planes = planes.clamp(
                min=0,
                max=plane_global_origins.shape[0] - 1,
            )
            plane_global_limits = torch.cat((
                plane_global_origins[1:],
                total_rows.reshape(1),
            ))
            exact_plane_intervals = (
                positions_in_range
                & documents_in_range
                & planes_in_range
                & positions.ge(
                    plane_global_origins.index_select(0, safe_planes)
                )
                & positions.lt(
                    plane_global_limits.index_select(0, safe_planes)
                )
            )
            if not bool(exact_plane_intervals.all().to(device="cpu")):
                raise ValueError(
                    "requested Haar rows do not map to compact coefficient planes"
                )
            plane_local = local_positions - (
                compact.plane_complete_row_origins.index_select(0, safe_planes)
            )
            widths = compact.plane_widths.index_select(0, safe_planes)
            return HaarTaskBasisValueRequest(
                addresses=torch.stack((
                    compact.plane_basis_rounds.index_select(0, safe_planes),
                    torch.div(plane_local, widths, rounding_mode="floor"),
                    torch.remainder(plane_local, widths),
                    compact.plane_orientations.index_select(0, safe_planes),
                ), dim=1),
                document_ids=safe_documents,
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
