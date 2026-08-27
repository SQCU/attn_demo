"""Atomic Haar coefficient documents lowered through the shared task basis."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
import wavelets

from . import basis_geometry as geometry_schema
from .basis_refinement_graph import (
    intrinsic_refinement_field,
    realized_refinement_field,
)
from .basis_rows import (
    BasisRejectionPolicy,
    PackedBasisRows,
)
from .haar_coefficient_policy import reject_haar_coefficients
from .haar_coefficient_source import coefficient_batch_haar_relation
from .haar_coefficient_types import PackedHaarDocuments
from .image_serialization import ImageCoefficientSerialization
from .model_tensor_packets import BasisEncoderTensorPacket, explicit_basis_layout
from .sources.dragon import (
    open_source as open_dragon_source,
    prepare as prepare_dragon_source,
)
from .source_sampling import exclusive_prefix_offsets
from .task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
    basis_coefficient_document_metrics,
    basis_coefficient_union,
    basis_coordinate_error_covariance,
    basis_scalar_histogram_kl,
    sum_by,
)
from .task_basis_types import PreparedTaskBasisAutoencoding


class HaarTaskBasisConfig(NamedTuple):
    transform: str
    levels: int
    cells_per_brick: int
    ordering: str


def haar_task_basis_config_from_mapping(
    values: Mapping[str, object],
) -> HaarTaskBasisConfig:
    return HaarTaskBasisConfig(
        transform=str(values["transform"]),
        levels=int(values["levels"]),
        cells_per_brick=int(values["cells_per_brick"]),
        ordering=str(values["ordering"]),
    )


_HAAR_SOURCE_POLICY_RECORD = 1
_HAAR_SOURCE_ROOT_ADDRESS_RECORD = 2


def _haar_geometry(
    documents: PackedHaarDocuments,
    policy: BasisRejectionPolicy,
    *,
    descriptor_width: int,
):
    """Lower Haar geometry through the dimension-generic record grammar."""

    complete = documents.complete_rows
    root_spans = documents.intrinsic_graph.index.root_spans
    device = complete.values.device
    document_count = documents.heights.shape[0]
    document_ids = torch.arange(
        document_count,
        dtype=torch.int64,
        device=device,
    )
    temporal_axis_counts = torch.zeros_like(document_ids)
    refinement_stage_counts = (documents.levels - 1).clamp_min(0)
    root_counts = root_spans.document_offsets.diff()
    normalization_log2_q16 = torch.round(
        torch.log2(documents.coefficient_rms) * (1 << 16)
    ).to(torch.int64)
    summary_rows = torch.stack(
        (
            documents.rows.document_offsets.diff(),
            documents.complete_coefficient_counts,
            documents.channel_counts,
            root_counts,
            normalization_log2_q16,
            torch.zeros_like(document_ids),
            torch.zeros_like(document_ids),
        ),
        dim=1,
    )

    axis_counts = torch.full_like(document_ids, 2)
    axis_document_offsets = exclusive_prefix_offsets(axis_counts)
    axis_documents = torch.repeat_interleave(document_ids, axis_counts)
    axis_ordinals = torch.arange(
        axis_documents.shape[0],
        dtype=torch.int64,
        device=device,
    ) - axis_document_offsets.index_select(0, axis_documents)
    axis_extents = torch.stack(
        (documents.heights, documents.widths),
        dim=1,
    ).reshape(-1)
    root_extents = torch.bitwise_left_shift(
        torch.ones_like(refinement_stage_counts),
        refinement_stage_counts,
    ).repeat_interleave(2)
    digit_counts = refinement_stage_counts.repeat_interleave(2)
    axis_rows = torch.stack(
        (
            axis_ordinals,
            axis_extents,
            root_extents,
            torch.zeros_like(axis_ordinals),
            torch.ones_like(axis_ordinals),
            torch.ones_like(axis_ordinals),
            torch.ones_like(axis_ordinals),
            torch.zeros_like(axis_ordinals),
            digit_counts,
        ),
        dim=1,
    )

    event_counts = refinement_stage_counts * 2
    event_document_offsets = exclusive_prefix_offsets(event_counts)
    event_documents = torch.repeat_interleave(document_ids, event_counts)
    local_event_positions = torch.arange(
        event_documents.shape[0],
        dtype=torch.int64,
        device=device,
    ) - event_document_offsets.index_select(0, event_documents)
    event_ordinals = torch.remainder(local_event_positions, 2)
    event_rows = torch.stack(
        (
            torch.div(local_event_positions, 2, rounding_mode="floor"),
            event_ordinals,
            event_ordinals,
            torch.div(local_event_positions, 2, rounding_mode="floor"),
            torch.full_like(event_ordinals, 2),
        ),
        dim=1,
    )

    root_documents = root_spans.document_ids
    root_positions = torch.arange(
        root_documents.shape[0],
        dtype=torch.int64,
        device=device,
    )
    local_root_positions = root_positions - root_spans.document_offsets.index_select(
        0,
        root_documents,
    )
    root_rows = torch.stack(
        (local_root_positions, root_spans.source_root_ordinals),
        dim=1,
    )
    temporal_key_rows = root_positions.new_empty((0, 3))
    temporal_key_document_offsets = root_spans.document_offsets.new_zeros(
        document_count + 1
    )

    stage_zero_rows = torch.nonzero(complete.refinement_stages.eq(0)).flatten()
    root_addresses = complete.addresses.new_zeros((root_positions.shape[0], 4))
    root_addresses.index_copy_(
        0,
        complete.root_span_positions.index_select(0, stage_zero_rows),
        complete.addresses.index_select(0, stage_zero_rows),
    )
    source_counts = root_counts + 1
    source_document_offsets = exclusive_prefix_offsets(source_counts)
    source_rows = root_positions.new_zeros(
        (int(source_document_offsets[-1]), 7)
    )
    policy_positions = source_document_offsets[:-1]
    source_rows[policy_positions, 0] = _HAAR_SOURCE_POLICY_RECORD
    source_rows[policy_positions, 1] = round(
        math.log2(policy.critical_epsilon) * (1 << 16)
    )
    source_rows[policy_positions, 2] = round(
        policy.child_logit_tail_mass * (1 << 16)
    )
    root_source_positions = (
        source_document_offsets.index_select(0, root_documents)
        + 1
        + local_root_positions
    )
    source_rows[root_source_positions, 0] = _HAAR_SOURCE_ROOT_ADDRESS_RECORD
    source_rows[root_source_positions, 1] = local_root_positions
    source_rows[root_source_positions, 2:6] = root_addresses

    return geometry_schema.pack_basis_geometry(
        summary_rows,
        temporal_axis_counts,
        refinement_stage_counts,
        axis_rows,
        axis_document_offsets,
        event_rows,
        event_document_offsets,
        root_rows,
        root_spans.document_offsets,
        temporal_key_rows,
        temporal_key_document_offsets,
        source_rows,
        source_document_offsets,
        descriptor_width=descriptor_width,
    )


def haar_encoder_packet(
    documents: PackedHaarDocuments,
    policy: BasisRejectionPolicy,
    *,
    descriptor_width: int,
) -> BasisEncoderTensorPacket:
    geometry = _haar_geometry(
        documents,
        policy,
        descriptor_width=descriptor_width,
    )
    intrinsic = intrinsic_refinement_field(documents.intrinsic_graph)
    return BasisEncoderTensorPacket(
        rows=documents.rows,
        complete_layout=explicit_basis_layout(
            documents.complete_rows,
            documents.coefficient_rms,
        ),
        metadata_img_values=geometry.values,
        metadata_img_document_row_offsets=geometry.document_row_offsets,
        intrinsic_sparsity=intrinsic,
        realized_sparsity=realized_refinement_field(
            documents.intrinsic_graph,
            documents.realized_graph,
        ),
    )


def haar_task_metric_relation(
    prepared: PreparedTaskBasisAutoencoding,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    union = basis_coefficient_union(
        target.rows,
        reconstruction,
        scalar_capacity=target.channel_capacity,
    )
    document_count = target.heights.shape[0]
    complete_union = basis_coefficient_union(
        target.complete_rows,
        reconstruction,
        scalar_capacity=target.channel_capacity,
    )
    total_error = sum_by(
        complete_union.squared_error,
        complete_union.document_ids,
        document_count,
    )
    rejected = target.complete_coefficient_energy - target.retained_coefficient_energy
    complete_scalars = (
        target.complete_coefficient_counts * target.channel_counts
    ).to(torch.float32)
    document_names, document_columns, _ = basis_coefficient_document_metrics(
        union,
        document_count=document_count,
        complete_coefficient_rows=target.complete_coefficient_counts,
        complete_scalar_counts=complete_scalars,
        policy_rejection_squared_error=rejected,
        total_squared_error=total_error,
    )
    normalized_coordinates = torch.stack(
        (
            union.addresses[:, 0].to(torch.float32)
            / target.levels.index_select(0, union.document_ids).clamp_min(1),
            union.addresses[:, 1].to(torch.float32)
            / target.heights.index_select(0, union.document_ids).clamp_min(1),
            union.addresses[:, 2].to(torch.float32)
            / target.widths.index_select(0, union.document_ids).clamp_min(1),
            union.addresses[:, 3].to(torch.float32) / 3.0,
        ),
        dim=1,
    )
    covariance_names, covariance = basis_coordinate_error_covariance(
        union,
        normalized_coordinates,
        ("basis_round", "row", "column", "orientation"),
        document_count=document_count,
    )
    histogram_documents, histogram_channels, histogram_kl = (
        basis_scalar_histogram_kl(
            union,
            target.coefficient_rms,
            target.channel_counts,
            scalar_capacity=target.channel_capacity,
        )
    )
    return TaskMetricRelation(
        basis_name="orthonormal_haar_2d_v1",
        retained_population_tables=(
            "document",
            "coefficient_error_covariance",
            "coefficient_component_histogram",
        ),
        tables=(
            TaskMetricTable(
                name="document",
                axis_names=("source_identity",),
                axis_coordinates=target.sample_ids[:, None],
                metric_names=document_names,
                metric_columns=document_columns,
            ),
            TaskMetricTable(
                name="coefficient_error_covariance",
                axis_names=("source_identity",),
                axis_coordinates=target.sample_ids[:, None],
                metric_names=covariance_names,
                metric_columns=covariance,
            ),
            TaskMetricTable(
                name="coefficient_component_histogram",
                axis_names=("source_identity", "channel"),
                axis_coordinates=torch.stack(
                    (
                        target.sample_ids.index_select(0, histogram_documents),
                        histogram_channels,
                    ),
                    dim=1,
                ),
                metric_names=("coefficient_histogram_kl",),
                metric_columns=histogram_kl[:, None],
            ),
            TaskMetricTable(
                name="coefficient_union",
                axis_names=(
                    "source_identity",
                    "basis_round",
                    "row_ordinal",
                    "column_ordinal",
                    "orientation",
                ),
                axis_coordinates=torch.cat(
                    (
                        target.sample_ids[union.document_ids, None],
                        union.addresses,
                    ),
                    dim=1,
                ),
                metric_names=(
                    "target_present",
                    "reconstruction_present",
                    "squared_error",
                ),
                metric_columns=torch.stack(
                    (
                        union.target_present.to(torch.float32),
                        union.reconstruction_present.to(torch.float32),
                        union.squared_error,
                    ),
                    dim=1,
                ),
            ),
        ),
    )


def open_haar_task_basis_source(
    *,
    model_configuration: Mapping[str, object],
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) :
    match dataset_configuration:
        case {
            "case": "procedural_source_v1",
            "identity": "procedural_dragon_v1",
        }:
            pass
        case values:
            raise TypeError(f"unsupported Haar dataset configuration {values!r}")
    task_basis = haar_task_basis_config_from_mapping(
        model_configuration["task_basis"]["image_haar"]
    )
    serialization = ImageCoefficientSerialization(
        transform=task_basis.transform,
        levels=task_basis.levels,
        cells_per_brick=task_basis.cells_per_brick,
        ordering=task_basis.ordering,
        variable_depth=False,
    )
    match source_configuration:
        case {
            "case": "dragon_haar_v1",
            "parameters": Mapping() as source_values,
        }:
            source = open_dragon_source(
                config=source_values,
                device=device,
                serialization=serialization,
            )
        case values:
            raise TypeError(f"unsupported Haar source configuration {values!r}")
    return source


def sample_haar_task_basis_source(source, sample_ids: Sequence[int]) -> CoefficientBatch:
    return prepare_dragon_source(
        source,
        tuple(int(value) for value in sample_ids),
    )


def prepare_haar_task_basis_autoencoding(
    source,
    task_basis: HaarTaskBasisConfig,
    model_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    policy: BasisRejectionPolicy,
) -> PreparedTaskBasisAutoencoding:
    identities = tuple(int(value) for value in sample_ids)
    target = reject_haar_coefficients(
        coefficient_batch_haar_relation(
            sample_haar_task_basis_source(source, identities),
            identities,
        ),
        policy,
    )
    metadata = model_configuration["metadata_rvq"]
    return PreparedTaskBasisAutoencoding(
        source_reference=target.complete_rows,
        target=target,
        encoder=haar_encoder_packet(
            target,
            policy,
            descriptor_width=int(metadata["descriptor_width"]),
        ),
        policy=policy,
    )


def haar_task_basis_source_metrics(source) -> Mapping[str, float | int]:
    """This source is local and reports no transport counters.

    Moved here (2026-08-26) from the deleted shared dispatcher
    ``src/data/task_basis_autoencoding.py``; the empty relation is a
    source-owned fact, not a shared-code special case.
    """

    return {}


__all__ = [
    "HaarTaskBasisConfig",
    "PackedHaarDocuments",
    "haar_encoder_packet",
    "haar_task_basis_config_from_mapping",
    "haar_task_basis_source_metrics",
    "haar_task_metric_relation",
    "open_haar_task_basis_source",
    "prepare_haar_task_basis_autoencoding",
    "sample_haar_task_basis_source",
]
