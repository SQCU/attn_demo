"""Atomic Haar coefficient documents lowered through the shared task basis."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
import wavelets

from .basis_refinement_graph import (
    intrinsic_refinement_field,
    quadtree_path_coordinates,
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
from .morton import plane_order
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
    geometry[:, 5] = (documents.levels - 1).clamp_min(0)
    geometry[:, 8] = torch.bitwise_right_shift(
        documents.heights,
        documents.levels,
    )
    geometry[:, 9] = torch.bitwise_right_shift(
        documents.widths,
        documents.levels,
    )
    geometry[:, 10] = geometry[:, 8] * geometry[:, 9]
    geometry[:, 11] = geometry[:, 10] * 3
    geometry[:, 14] = round(
        math.log2(policy.critical_epsilon) * (1 << 16)
    )
    geometry[:, 15] = round(policy.child_logit_tail_mass * (1 << 16))
    intrinsic = intrinsic_refinement_field(documents.intrinsic_graph)
    return BasisEncoderTensorPacket(
        rows=documents.rows,
        metadata_img_values=geometry,
        metadata_img_document_row_offsets=exclusive_prefix_offsets(
            torch.ones(document_count, dtype=torch.int64, device=geometry.device)
        ),
        basis_coordinates=intrinsic._replace(
            values=torch.zeros_like(intrinsic.values)
        ),
        intrinsic_sparsity=intrinsic,
        realized_sparsity=realized_refinement_field(
            documents.intrinsic_graph,
            documents.realized_graph,
        ),
    )


def haar_layout_from_codes(
    config: HaarTaskBasisConfig,
    metadata_img,
    tree_ids: torch.Tensor,
    codes: torch.Tensor,
    depths: torch.Tensor,
    document_ids: torch.Tensor,
) -> PackedBasisLayout:
    """Lower recovered graph leaves to atomic Haar coordinates."""

    geometry = metadata_img.values
    coordinates = torch.zeros(
        codes.shape[0],
        4,
        dtype=torch.int64,
        device=codes.device,
    )
    valid = torch.zeros_like(codes, dtype=torch.bool)
    for document in range(geometry.shape[0]):
        root_height = int(geometry[document, 8].to("cpu"))
        root_width = int(geometry[document, 9].to("cpu"))
        root_count = root_height * root_width
        level_count = int(geometry[document, 3].to("cpu"))
        local = torch.nonzero(document_ids.eq(document)).flatten()
        local_trees = tree_ids.index_select(0, local)
        local_codes = codes.index_select(0, local)
        local_depths = depths.index_select(0, local)
        approximation = local_trees < root_count
        detail_local = (local_trees - root_count).clamp_min(0)
        root_ranks = torch.where(
            approximation,
            local_trees,
            torch.div(detail_local, 3, rounding_mode="floor"),
        )
        orientation = torch.where(
            approximation,
            torch.zeros_like(local_trees),
            torch.remainder(detail_local, 3) + 1,
        )
        root_order, _ = plane_order(root_height, root_width, geometry.device)
        root_plane = root_order.index_select(
            0,
            root_ranks.clamp(0, max(root_count - 1, 0)),
        )
        root_rows = torch.div(root_plane, root_width, rounding_mode="floor")
        root_columns = torch.remainder(root_plane, root_width)
        local_rows, local_columns = quadtree_path_coordinates(
            local_codes,
            local_depths,
        )
        span = torch.bitwise_left_shift(
            torch.ones_like(local_depths),
            local_depths,
        )
        coordinates[local] = torch.stack(
            (
                torch.where(
                    approximation,
                    torch.zeros_like(local_depths),
                    local_depths + 1,
                ),
                root_rows * span + local_rows,
                root_columns * span + local_columns,
                orientation,
            ),
            dim=1,
        )
        valid[local] = (
            root_ranks < root_count
        ) & torch.where(
            approximation,
            local_depths.eq(0) & local_codes.eq(0),
            local_depths < level_count,
        )
    coordinates = coordinates[valid]
    tree_ids = tree_ids[valid]
    codes = codes[valid]
    depths = depths[valid]
    document_ids = document_ids[valid]
    ordered = []
    for document in range(geometry.shape[0]):
        positions = torch.nonzero(document_ids.eq(document)).flatten()
        local_addresses = coordinates.index_select(0, positions)
        local_trees = tree_ids.index_select(0, positions)
        local_codes = codes.index_select(0, positions)
        root_count = int(geometry[document, 10].to("cpu"))
        approximation = local_trees < root_count
        detail_roots = torch.div(
            (local_trees - root_count).clamp_min(0),
            3,
            rounding_mode="floor",
        )
        orientation = torch.remainder(
            (local_trees - root_count).clamp_min(0),
            3,
        )
        spatial_ordinals = (
            detail_roots * torch.bitwise_left_shift(
                torch.ones_like(depths.index_select(0, positions)),
                2 * depths.index_select(0, positions),
            )
            + local_codes
        )
        within_level = torch.where(
            approximation,
            local_trees,
            spatial_ordinals * 3 + orientation,
        )
        order = torch.argsort(within_level, stable=True)
        order = order.index_select(
            0,
            torch.argsort(
                local_addresses.index_select(0, order)[:, 0],
                stable=True,
            ),
        )
        ordered.append(positions.index_select(0, order))
    order = torch.cat(ordered)
    coordinates = coordinates.index_select(0, order)
    tree_ids = tree_ids.index_select(0, order)
    codes = codes.index_select(0, order)
    depths = depths.index_select(0, order)
    document_ids = document_ids.index_select(0, order)
    document_offsets = exclusive_prefix_offsets(
        torch.bincount(document_ids, minlength=geometry.shape[0])
    )
    return PackedBasisLayout(
        addresses=coordinates,
        tree_ids=tree_ids,
        refinement_codes=codes,
        refinement_depths=depths,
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
