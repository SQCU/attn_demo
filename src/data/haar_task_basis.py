"""Atomic Haar coefficient documents lowered through the shared task basis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from .header import (
    AnalyzedTaskBasisSource,
    HaarSynthesisGeometry,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
    PackedBasisRows,
    PreparedTaskBasisAutoencoding,
    TaskMetricRelation,
    haar_synthesis_geometry,
    primary_task_basis_document_metrics,
    task_basis_coordinate_metric_relation,
)
from .haar_coefficient_source import (
    compile_haar_document_layout,
    packed_subbands_haar_relation,
    prepare_haar_document_layouts,
)
from .sources.dragon import (
    dragon_haar_document_recipes,
    dragon_haar_subband_documents,
    open_source as open_dragon_source,
)
class HaarTaskBasisConfig(NamedTuple):
    levels: int
    support_rms_law: str


def haar_coefficient_row_boundary(
    rows: PackedBasisRows,
) -> PackedCoefficientRowBoundary:
    """Declare Haar population statistical class and octave."""

    basis_rounds = rows.layout.addresses[:, 0].to(torch.int64)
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
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    match prepared.source_reference:
        case torch.Tensor() as source_identities:
            pass
        case unsupported:
            raise TypeError(
                f"Haar metric has no source evidence {unsupported!r}"
            )
    match haar_synthesis_geometry(target.geometry):
        case HaarSynthesisGeometry() as source_geometry:
            pass
        case unsupported:
            raise TypeError(
                f"Haar metric has no synthesis geometry {unsupported!r}"
            )
    primary_metrics = primary_task_basis_document_metrics(
        target,
        conditioning_rows,
        conditioning_energy,
        reconstruction,
        prepared.encoder.complete_layout,
    )
    task_union = primary_metrics.task_union
    normalized_coordinates = torch.stack(
        (
            task_union.addresses[:, 0].to(torch.float32)
            / source_geometry.levels.index_select(
                0, task_union.document_ids
            ).clamp_min(1),
            task_union.addresses[:, 1].to(torch.float32)
            / source_geometry.heights.index_select(
                0, task_union.document_ids
            ).clamp_min(1),
            task_union.addresses[:, 2].to(torch.float32)
            / source_geometry.widths.index_select(
                0, task_union.document_ids
            ).clamp_min(1),
            task_union.addresses[:, 3].to(torch.float32) / 3.0,
        ),
        dim=1,
    )
    return task_basis_coordinate_metric_relation(
        primary_metrics,
        prepared.encoder.complete_layout,
        source_identities,
        source_geometry.channel_counts,
        normalized_coordinates,
        ("basis_round", "row", "column", "orientation"),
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
):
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


def analyze_haar_task_basis_source(
    source,
    task_basis: HaarTaskBasisConfig,
    model_configuration: Mapping[str, object],
    sample_ids: Sequence[int],
) -> AnalyzedTaskBasisSource:
    identities = tuple(int(value) for value in sample_ids)
    metadata = model_configuration["metadata_rvq"]
    recipes = dragon_haar_document_recipes(source, identities)
    compilations = tuple(
        compile_haar_document_layout(
            recipe.shape,
            task_basis.levels,
            source.channels,
            int(metadata["descriptor_width"]),
            source.device,
        )
        for recipe in recipes
    )
    prepared_layout, complete_layout, value_swizzles = (
        prepare_haar_document_layouts(compilations)
    )
    return packed_subbands_haar_relation(
        prepared_layout,
        complete_layout,
        value_swizzles,
        dragon_haar_subband_documents(
            source,
            recipes,
            levels=task_basis.levels,
        ),
        identities,
        support_rms_law=task_basis.support_rms_law,
    )


__all__ = [
    "HaarTaskBasisConfig",
    "analyze_haar_task_basis_source",
    "haar_task_basis_config_from_mapping",
    "haar_coefficient_row_boundary",
    "haar_task_metric_relation",
    "open_haar_task_basis_source",
]
