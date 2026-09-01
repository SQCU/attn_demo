"""Atomic Haar coefficient documents lowered through the shared task basis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from .header import (
    CompleteTaskBasisDocumentLayout,
    HaarSynthesisGeometry,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
    PackedBasisRowLayout,
    PreparedTaskBasisAutoencoding,
    TaskBasisCoefficientMetricSummary,
    TaskMetricRelation,
    haar_synthesis_geometry,
    task_basis_coordinate_metric_relation,
)
from .haar_coefficient_source import (
    compile_haar_document_layout,
    prepare_haar_document_layouts,
)
from .sources.dragon import (
    DragonHaarDocumentAuthority,
    DragonSource,
    analyze_requested_dragon_haar_rows,
    dragon_haar_document_authorities,
    open_source as open_dragon_source,
)


class HaarTaskBasisConfig(NamedTuple):
    levels: int
    support_rms_law: str


class HaarTaskBasisSourcePlan(NamedTuple):
    """Coefficient-value-free structure and immutable source identities."""

    documents: tuple[DragonHaarDocumentAuthority, ...]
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
        coordinate_law="basis_round_address_column_0",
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
            "levels": int() as levels,
            "support_rms_law": (
                "document_coefficient_row_l2_rms_v1" as support_rms_law
            ),
            **remaining,
        }:
            match tuple(remaining):
                case ():
                    return HaarTaskBasisConfig(
                        levels=levels,
                        support_rms_law=support_rms_law,
                    )
                case unsupported:
                    raise TypeError(
                        f"unsupported Haar task-basis operands {unsupported!r}"
                    )
        case unsupported:
            raise TypeError(
                f"unsupported Haar task-basis configuration {unsupported!r}"
            )


def haar_task_metric_relation(
    prepared: PreparedTaskBasisAutoencoding,
    summary: TaskBasisCoefficientMetricSummary,
) -> TaskMetricRelation:
    target = prepared.target
    match prepared.source_authority.source_plan:
        case HaarTaskBasisSourcePlan(source_identities=source_identities):
            pass
        case unsupported:
            raise TypeError(
                f"Haar metric has no source evidence {unsupported!r}"
            )
    match haar_synthesis_geometry(target.geometry):
        case HaarSynthesisGeometry():
            pass
        case unsupported:
            raise TypeError(
                f"Haar metric has no synthesis geometry {unsupported!r}"
            )
    return task_basis_coordinate_metric_relation(
        summary,
        source_identities,
        basis_name="orthonormal_haar_2d_v1",
        scalar_axis_name="channel",
        retained_population_tables=(
            "document",
            "coefficient_error_covariance",
            "coefficient_component_histogram",
        ),
    )


def open_haar_task_basis_source(
    *,
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) -> DragonSource:
    match dataset_configuration:
        case {
            "case": "procedural_source_v1",
            "identity": "procedural_dragon_v1",
        }:
            pass
        case values:
            raise TypeError(f"unsupported Haar dataset configuration {values!r}")
    match source_configuration:
        case {
            "case": "dragon_haar_v1",
            "parameters": Mapping() as source_values,
        }:
            source = open_dragon_source(
                config=source_values,
                device=device,
            )
        case values:
            raise TypeError(f"unsupported Haar source configuration {values!r}")
    return source


def plan_haar_task_basis_source(
    source: DragonSource,
    task_basis: HaarTaskBasisConfig,
    model_configuration: Mapping[str, object],
    sample_ids: Sequence[int],
) -> HaarTaskBasisSourcePlan:
    """Compile complete structure before any coefficient analysis."""

    identities = tuple(int(value) for value in sample_ids)
    metadata = model_configuration["metadata_rvq"]
    documents = dragon_haar_document_authorities(
        source,
        identities,
        levels=task_basis.levels,
    )
    compilations = tuple(
        compile_haar_document_layout(
            document.shape,
            task_basis.levels,
            source.authority.channels,
            int(metadata["descriptor_width"]),
            source.execution.device,
        )
        for document in documents
    )
    prepared_layout, complete_layout, _ = (
        prepare_haar_document_layouts(compilations)
    )
    return HaarTaskBasisSourcePlan(
        documents=documents,
        complete_layout=complete_layout,
        source_identities=torch.as_tensor(
            identities,
            dtype=torch.int64,
            device=source.execution.device,
        ),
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


def materialize_requested_haar_task_basis_values(
    source: DragonSource,
    plan: HaarTaskBasisSourcePlan,
    request: HaarTaskBasisValueRequest,
) -> torch.Tensor:
    """Read and analyze only the compiled Haar support union."""

    match request:
        case HaarTaskBasisValueRequest(addresses, document_ids):
            pass
    values = torch.empty(
        addresses.shape[0],
        source.authority.channels,
        dtype=source.execution.dtype,
        device=source.execution.device,
    )
    for document_position, document in enumerate(plan.documents):
        requested_positions = torch.nonzero(
            document_ids.eq(document_position)
        ).flatten()
        match requested_positions.shape[0]:
            case 0:
                continue
            case _:
                requested_values = analyze_requested_dragon_haar_rows(
                    source,
                    document,
                    addresses.index_select(
                        0,
                        requested_positions,
                    ),
                )
                values.index_copy_(
                    0,
                    requested_positions,
                    requested_values,
                )
    return values


__all__ = [
    "HaarTaskBasisConfig",
    "HaarTaskBasisSourcePlan",
    "HaarTaskBasisValueRequest",
    "compile_requested_haar_task_basis_values",
    "haar_task_basis_config_from_mapping",
    "haar_coefficient_row_boundary",
    "haar_task_metric_relation",
    "materialize_requested_haar_task_basis_values",
    "open_haar_task_basis_source",
    "plan_haar_task_basis_source",
]
