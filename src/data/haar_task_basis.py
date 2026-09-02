"""Source-neutral Haar coefficient documents lowered through the task basis."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from .basis_rows import PackedBasisRowLayout
from .coefficient_population_preconditioning import (
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
)
from .document_lowering import (
    CompleteTaskBasisDocumentLayout,
)


class HaarTaskBasisConfig(NamedTuple):
    support_rms_law: str


class HaarTaskBasisSourcePlan(NamedTuple):
    """One common Haar layout around an opaque source-authored plan."""

    source_authority: object
    complete_layout: CompleteTaskBasisDocumentLayout
    source_identities: torch.Tensor


class HaarTaskBasisValueRequest(NamedTuple):
    """Requested source-authored addresses in caller row order."""

    addresses: torch.Tensor
    document_ids: torch.Tensor


def haar_coefficient_row_boundary(
    rows: PackedBasisRowLayout,
) -> PackedCoefficientRowBoundary:
    """Declare Haar population statistical class and octave."""

    basis_rounds = rows.addresses[:, 0].to(torch.int64)
    refined = basis_rounds.ne(0)
    return PackedCoefficientRowBoundary(
        statistical_coordinates=PackedCoefficientRowStatisticalCoordinates(
            statistical_class_ids=refined.to(torch.int64),
            resolution_band_ids=basis_rounds,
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
            **remaining,
        } if not remaining:
            return HaarTaskBasisConfig(support_rms_law)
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
    "HaarTaskBasisSourcePlan",
    "HaarTaskBasisValueRequest",
    "compile_requested_haar_task_basis_values",
    "haar_task_basis_config_from_mapping",
    "haar_coefficient_row_boundary",
]
