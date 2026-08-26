"""Atomic Haar coefficient documents lowered through the shared task basis."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
import wavelets

from .basis_refinement_graph import (
    intrinsic_refinement_field,
    morton_leaf_coordinates,
    realized_refinement_field,
)
from .basis_rows import (
    BasisRejectionPolicy,
    PackedBasisLayout,
    PackedBasisRows,
)
from .haar_coefficient_policy import reject_haar_coefficients
from .haar_coefficient_source import coefficient_batch_haar_relation
from .haar_coefficient_types import PackedHaarDocuments
from .image_serialization import ImageCoefficientSerialization
from .model_tensor_packets import BasisEncoderTensorPacket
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
    coordinate_order: tuple[str, ...]


def haar_task_basis_config_from_mapping(
    values: Mapping[str, object],
) -> HaarTaskBasisConfig:
    return HaarTaskBasisConfig(
        transform=str(values["transform"]),
        levels=int(values["levels"]),
        cells_per_brick=int(values["cells_per_brick"]),
        ordering=str(values["ordering"]),
        coordinate_order=tuple(str(value) for value in values["coordinate_order"]),
    )


def _integer_width(maximum: int) -> int:
    return max(maximum, 0).bit_length()


def haar_encoder_packet(
    documents: PackedHaarDocuments,
    policy: BasisRejectionPolicy,
    *,
    descriptor_width: int,
) -> BasisEncoderTensorPacket:
    document_count = documents.heights.shape[0]
    geometry = torch.zeros(
        document_count,
        descriptor_width,
        dtype=torch.int64,
        device=documents.rows.values.device,
    )
    geometry[:, 0] = documents.heights
    geometry[:, 1] = documents.widths
    geometry[:, 2] = documents.channel_counts
    geometry[:, 3] = documents.levels
    geometry[:, 4] = documents.rows.document_offsets.diff()
    geometry[:, 6] = documents.complete_coefficient_counts
    geometry[:, 7] = torch.round(
        torch.log2(documents.coefficient_rms) * (1 << 16)
    ).to(torch.int64)
    geometry[:, 8] = torch.tensor(
        tuple(_integer_width(int(value)) for value in documents.levels),
        dtype=torch.int64,
        device=geometry.device,
    )
    geometry[:, 9] = torch.tensor(
        tuple(_integer_width(int(value) - 1) for value in documents.heights),
        dtype=torch.int64,
        device=geometry.device,
    )
    geometry[:, 10] = torch.tensor(
        tuple(_integer_width(int(value) - 1) for value in documents.widths),
        dtype=torch.int64,
        device=geometry.device,
    )
    geometry[:, 11] = 2
    geometry[:, 5] = geometry[:, 8:12].sum(1)
    geometry[:, 14] = round(
        math.log2(policy.critical_epsilon) * (1 << 16)
    )
    geometry[:, 15] = round(policy.child_logit_tail_mass * (1 << 16))
    return BasisEncoderTensorPacket(
        rows=documents.rows,
        metadata_img_values=geometry,
        metadata_img_document_row_offsets=exclusive_prefix_offsets(
            torch.ones(document_count, dtype=torch.int64, device=geometry.device)
        ),
        intrinsic_sparsity=intrinsic_refinement_field(documents.intrinsic_graph),
        realized_sparsity=realized_refinement_field(documents.realized_graph),
    )


def haar_layout_from_codes(
    config: HaarTaskBasisConfig,
    metadata_img,
    codes: torch.Tensor,
    depths: torch.Tensor,
    document_ids: torch.Tensor,
) -> PackedBasisLayout:
    """Lower recovered graph leaves to atomic Haar coordinates."""

    match config.coordinate_order:
        case ("scale", "row", "column", "orientation"):
            coordinate_inverse = morton_leaf_coordinates
        case values:
            raise TypeError(f"unsupported Haar coordinate order {values!r}")
    geometry = metadata_img.values
    coordinates = coordinate_inverse(
        codes,
        geometry[:, 8:12].index_select(0, document_ids),
    )
    valid = torch.zeros_like(document_ids, dtype=torch.bool)
    for document in range(geometry.shape[0]):
        height = int(geometry[document, 0].to("cpu"))
        width = int(geometry[document, 1].to("cpu"))
        level_count = int(geometry[document, 3].to("cpu"))
        slices = wavelets.band_slices(height, width, level_count)
        local = torch.nonzero(document_ids.eq(document)).flatten()
        document_coordinates = coordinates.index_select(0, local)
        document_valid = torch.zeros_like(local, dtype=torch.bool)
        for scale in range(level_count + 1):
            orientations = (0,) if scale == 0 else (1, 2, 3)
            for orientation in orientations:
                band = (
                    slices["approx"]
                    if scale == 0
                    else slices[(("lh", "hl", "hh")[orientation - 1], scale - 1)]
                )
                band_height = band[0].stop - band[0].start
                band_width = band[1].stop - band[1].start
                document_valid |= (
                    document_coordinates[:, 0].eq(scale)
                    & document_coordinates[:, 1].lt(band_height)
                    & document_coordinates[:, 2].lt(band_width)
                    & document_coordinates[:, 3].eq(orientation)
                )
        valid[local] = document_valid
    coordinates = coordinates[valid]
    codes = codes[valid]
    depths = depths[valid]
    document_ids = document_ids[valid]
    document_offsets = exclusive_prefix_offsets(
        torch.bincount(document_ids, minlength=geometry.shape[0])
    )
    return PackedBasisLayout(
        addresses=coordinates,
        morton_codes=codes,
        morton_depths=depths,
        valid_counts=geometry[:, 2].index_select(0, document_ids),
        document_ids=document_ids,
        document_offsets=document_offsets,
        normalization_scales=torch.exp2(
            geometry[:, 7].to(torch.float32) / float(1 << 16)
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
        ("scale", "row", "column", "orientation"),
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
                    "scale_index",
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
    match task_basis.coordinate_order:
        case ("scale", "row", "column", "orientation"):
            target = reject_haar_coefficients(
                coefficient_batch_haar_relation(
                    sample_haar_task_basis_source(source, identities),
                    identities,
                ),
                policy,
            )
        case values:
            raise TypeError(f"unsupported Haar coordinate order {values!r}")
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


__all__ = [
    "HaarTaskBasisConfig",
    "PackedHaarDocuments",
    "haar_encoder_packet",
    "haar_layout_from_codes",
    "haar_task_basis_config_from_mapping",
    "haar_task_metric_relation",
    "open_haar_task_basis_source",
    "prepare_haar_task_basis_autoencoding",
    "sample_haar_task_basis_source",
]
