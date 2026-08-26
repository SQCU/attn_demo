"""Atomic Haar coefficient documents lowered through the shared task basis."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
import wavelets

from .basis_refinement_graph import (
    child_logit_tail_selection,
    intrinsic_refinement_field,
    morton_leaf_coordinates,
    morton_prefix_codes,
    realized_refinement_field,
    realized_refinement_graph,
)
from .basis_rows import (
    BasisLayoutFunctionProduct,
    BasisRejectionPolicy,
    PackedBasisLayout,
    PackedBasisRefinementGraph,
    PackedBasisRows,
)
from .coefficients import CoefficientBatch, unpack_subbands
from .image_serialization import ImageCoefficientSerialization
from .model_tensor_packets import BasisEncoderTensorPacket
from .source import open_source, prepare_batch
from .source_sampling import exclusive_prefix_offsets
from .task_metric_relation import (
    TaskMetricFunctional,
    TaskMetricRelation,
    TaskMetricTable,
    basis_coefficient_document_metrics,
    basis_coefficient_union,
    basis_coordinate_error_covariance,
    basis_scalar_histogram_kl,
    sum_by,
)
from .task_basis_types import (
    PreparedTaskBasisAutoencoding,
    TaskBasisSourceFunctionProduct,
)


class HaarTaskBasisConfig(NamedTuple):
    transform: str
    levels: int
    cells_per_brick: int
    ordering: str
    coordinate_order: tuple[str, ...]


class PackedHaarDocuments(NamedTuple):
    rows: PackedBasisRows
    complete_rows: PackedBasisRows
    intrinsic_graph: PackedBasisRefinementGraph
    realized_graph: PackedBasisRefinementGraph
    heights: torch.Tensor
    widths: torch.Tensor
    channel_counts: torch.Tensor
    channel_capacity: int
    levels: torch.Tensor
    complete_coefficient_counts: torch.Tensor
    complete_coefficient_energy: torch.Tensor
    retained_coefficient_energy: torch.Tensor
    coefficient_rms: torch.Tensor
    sample_ids: torch.Tensor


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


def _document_atomic_rows(
    coefficients: CoefficientBatch,
    document: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    source = coefficients.document(document)
    bands = unpack_subbands(source.bricks, source.layout)
    values = []
    addresses = []

    def append_band(tensor: torch.Tensor, scale: int, orientation: int) -> None:
        height, width = tensor.shape[-2:]
        rows = torch.arange(height, dtype=torch.int64, device=tensor.device)
        columns = torch.arange(width, dtype=torch.int64, device=tensor.device)
        yy, xx = torch.meshgrid(rows, columns, indexing="ij")
        count = height * width
        values.append(tensor.movedim(-3, -1).reshape(count, source.layout.channels))
        addresses.append(
            torch.stack(
                (
                    torch.full((count,), scale, dtype=torch.int64, device=tensor.device),
                    yy.reshape(-1),
                    xx.reshape(-1),
                    torch.full(
                        (count,),
                        orientation,
                        dtype=torch.int64,
                        device=tensor.device,
                    ),
                ),
                dim=1,
            )
        )

    append_band(bands.approx, 0, 0)
    for scale, detail in enumerate(bands.details, 1):
        for orientation, tensor in enumerate(detail, 1):
            append_band(tensor, scale, orientation)
    return torch.cat(values), torch.cat(addresses)


def analyze_haar_basis(
    coefficients: CoefficientBatch,
    sample_ids: torch.Tensor,
    policy: BasisRejectionPolicy,
) -> PackedHaarDocuments:
    """Select atomic Haar coordinates with the shared epsilon/tail family."""

    selected_values = []
    selected_addresses = []
    selected_codes = []
    selected_depths = []
    selected_documents = []
    selected_epsilon = []
    intrinsic_codes = []
    intrinsic_depths = []
    intrinsic_documents = []
    intrinsic_epsilon = []
    complete_values = []
    complete_addresses = []
    complete_codes = []
    complete_depths = []
    complete_documents = []
    heights = []
    widths = []
    channels = []
    levels = []
    complete_counts = []
    complete_energy = []
    retained_energy = []
    coefficient_rms = []
    log_threshold = math.log(policy.critical_epsilon)
    log_intrinsic_minimum = math.log(
        policy.intrinsic_critical_epsilon_minimum
    )
    for document in range(coefficients.document_count):
        layout = coefficients.layouts[document]
        values, addresses = _document_atomic_rows(coefficients, document)
        energy = values.to(torch.float32).square().sum()
        rms = torch.sqrt(
            energy / (values.shape[0] * layout.channels)
        ).clamp_min(torch.finfo(torch.float32).tiny)
        widths_for_document = torch.tensor(
            (
                _integer_width(layout.levels),
                _integer_width(layout.height - 1),
                _integer_width(layout.width - 1),
                2,
            ),
            dtype=torch.int64,
            device=values.device,
        )
        repeated_widths = widths_for_document[None, :].expand(
            values.shape[0],
            -1,
        )
        codes, depths = morton_prefix_codes(addresses, repeated_widths)
        complete_order = torch.argsort(codes, stable=True)
        complete_values.append(values[complete_order])
        complete_addresses.append(addresses[complete_order])
        complete_codes.append(codes[complete_order])
        complete_depths.append(depths[complete_order])
        complete_documents.append(
            torch.full_like(codes, document)[complete_order]
        )
        log_epsilon = torch.log(
            values.to(torch.float32).square().sum(1).sqrt() / rms
        )
        document_ids = torch.full_like(codes, document)
        intrinsic = log_epsilon >= log_intrinsic_minimum
        intrinsic_codes.append(codes[intrinsic])
        intrinsic_depths.append(depths[intrinsic])
        intrinsic_documents.append(document_ids[intrinsic])
        intrinsic_epsilon.append(log_epsilon[intrinsic])
        threshold_positions = torch.nonzero(
            log_epsilon >= log_threshold
        ).flatten()
        keep = torch.zeros_like(log_epsilon, dtype=torch.bool)
        keep[threshold_positions] = child_logit_tail_selection(
            document_ids.index_select(0, threshold_positions),
            codes.index_select(0, threshold_positions),
            depths.index_select(0, threshold_positions),
            log_epsilon.index_select(0, threshold_positions),
            policy.child_logit_tail_mass,
        )
        order = torch.argsort(codes[keep], stable=True)
        selected_values.append(values[keep][order])
        selected_addresses.append(addresses[keep][order])
        selected_codes.append(codes[keep][order])
        selected_depths.append(depths[keep][order])
        selected_documents.append(document_ids[keep][order])
        selected_epsilon.append(log_epsilon[keep][order])
        heights.append(layout.height)
        widths.append(layout.width)
        channels.append(layout.channels)
        levels.append(layout.levels)
        complete_counts.append(values.shape[0])
        complete_energy.append(energy)
        retained_energy.append(values[keep].to(torch.float32).square().sum())
        coefficient_rms.append(rms)
    values = torch.cat(selected_values)
    addresses = torch.cat(selected_addresses)
    codes = torch.cat(selected_codes)
    depths = torch.cat(selected_depths)
    document_ids = torch.cat(selected_documents)
    epsilon = torch.cat(selected_epsilon)
    document_count = coefficients.document_count
    device = values.device
    all_complete_values = torch.cat(complete_values)
    all_complete_addresses = torch.cat(complete_addresses)
    all_complete_codes = torch.cat(complete_codes)
    all_complete_depths = torch.cat(complete_depths)
    all_complete_documents = torch.cat(complete_documents)
    channel_counts = torch.tensor(channels, dtype=torch.int64, device=device)
    return PackedHaarDocuments(
        rows=PackedBasisRows(
            values=values,
            addresses=addresses,
            morton_codes=codes,
            morton_depths=depths,
            valid_counts=torch.tensor(
                channels,
                dtype=torch.int64,
                device=device,
            ).index_select(0, document_ids),
            document_ids=document_ids,
            document_offsets=exclusive_prefix_offsets(
                torch.bincount(document_ids, minlength=document_count)
            ),
        ),
        complete_rows=PackedBasisRows(
            values=all_complete_values,
            addresses=all_complete_addresses,
            morton_codes=all_complete_codes,
            morton_depths=all_complete_depths,
            valid_counts=channel_counts.index_select(
                0,
                all_complete_documents,
            ),
            document_ids=all_complete_documents,
            document_offsets=exclusive_prefix_offsets(
                torch.tensor(
                    complete_counts,
                    dtype=torch.int64,
                    device=device,
                )
            ),
        ),
        intrinsic_graph=realized_refinement_graph(
            document_ids=torch.cat(intrinsic_documents),
            leaf_codes=torch.cat(intrinsic_codes),
            leaf_depths=torch.cat(intrinsic_depths),
            leaf_log_epsilon=torch.cat(intrinsic_epsilon),
            document_count=document_count,
        ),
        realized_graph=realized_refinement_graph(
            document_ids=document_ids,
            leaf_codes=codes,
            leaf_depths=depths,
            leaf_log_epsilon=epsilon,
            document_count=document_count,
        ),
        heights=torch.tensor(heights, dtype=torch.int64, device=device),
        widths=torch.tensor(widths, dtype=torch.int64, device=device),
        channel_counts=channel_counts,
        channel_capacity=max(channels),
        levels=torch.tensor(levels, dtype=torch.int64, device=device),
        complete_coefficient_counts=torch.tensor(
            complete_counts,
            dtype=torch.int64,
            device=device,
        ),
        complete_coefficient_energy=torch.stack(complete_energy),
        retained_coefficient_energy=torch.stack(retained_energy),
        coefficient_rms=torch.stack(coefficient_rms),
        sample_ids=sample_ids.to(device=device),
    )


def haar_encoder_packet(
    documents: PackedHaarDocuments,
    policy: BasisRejectionPolicy,
    *,
    descriptor_width: int,
    intrinsic_token_count: int,
    realized_token_count: int,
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
    geometry[:, 12] = intrinsic_token_count
    geometry[:, 13] = realized_token_count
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


def haar_layout_function_product(
    config: HaarTaskBasisConfig,
) -> BasisLayoutFunctionProduct:
    """Recover atomic Haar rows from exact geometry and graph-field tokens."""

    coordinate_inverse = {
        ("scale", "row", "column", "orientation"): morton_leaf_coordinates,
    }[config.coordinate_order]

    def recover(metadata_img, realized_query) -> PackedBasisLayout:
        geometry = metadata_img.values
        codes_by_document = []
        for document in range(geometry.shape[0]):
            leaf_count = int(geometry[document, 4].to("cpu"))
            maximum_depth = int(geometry[document, 5].to("cpu"))
            frontier = torch.zeros(1, dtype=torch.int64, device=geometry.device)
            for depth in range(maximum_depth):
                candidates = (
                    frontier[:, None] * 2
                    + torch.arange(2, dtype=torch.int64, device=geometry.device)[
                        None, :
                    ]
                ).reshape(-1)
                scores = realized_query(
                    candidates,
                    torch.full_like(candidates, depth + 1),
                    torch.full_like(candidates, document),
                )[:, 0]
                retained = min(leaf_count, candidates.shape[0])
                frontier = candidates.index_select(
                    0,
                    torch.topk(scores, retained, sorted=False).indices,
                )
            codes_by_document.append(torch.sort(frontier).values)
        counts = torch.tensor(
            tuple(item.shape[0] for item in codes_by_document),
            dtype=torch.int64,
            device=geometry.device,
        )
        document_ids = torch.repeat_interleave(
            torch.arange(
                geometry.shape[0],
                dtype=torch.int64,
                device=geometry.device,
            ),
            counts,
        )
        codes = torch.cat(codes_by_document)
        depths = geometry[:, 5].index_select(0, document_ids)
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
            selected_document = document_ids.eq(document)
            local = torch.nonzero(selected_document).flatten()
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

    return BasisLayoutFunctionProduct(recover=recover)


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
                axis_names=("sample_id",),
                axis_coordinates=target.sample_ids[:, None],
                metric_names=document_names,
                metric_columns=document_columns,
            ),
            TaskMetricTable(
                name="coefficient_error_covariance",
                axis_names=("sample_id",),
                axis_coordinates=target.sample_ids[:, None],
                metric_names=covariance_names,
                metric_columns=covariance,
            ),
            TaskMetricTable(
                name="coefficient_component_histogram",
                axis_names=("sample_id", "channel"),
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
                    "sample_id",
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


def open_haar_autoencoding_data_module(
    *,
    model_configuration: Mapping[str, object],
    data_configuration: Mapping[str, object],
    device: torch.device,
) -> TaskBasisSourceFunctionProduct:
    data_values = data_configuration
    source_values = data_values["config"]
    task_basis = haar_task_basis_config_from_mapping(
        model_configuration["task_basis"]["image_haar"]
    )
    analysis = {
        ("scale", "row", "column", "orientation"): analyze_haar_basis,
    }[task_basis.coordinate_order]
    serialization = ImageCoefficientSerialization(
        transform=task_basis.transform,
        levels=task_basis.levels,
        cells_per_brick=task_basis.cells_per_brick,
        ordering=task_basis.ordering,
        variable_depth=False,
    )
    source = open_source(
        str(data_values["source"]),
        config=source_values,
        device=device,
        serialization=serialization,
    )
    metadata = model_configuration["metadata_rvq"]
    sparsity = model_configuration["metadata_sparsity_rvq"]

    def sample(sample_ids: Sequence[int]) -> CoefficientBatch:
        return prepare_batch(source, tuple(int(value) for value in sample_ids))

    def prepare(
        sample_ids: Sequence[int],
        policy: BasisRejectionPolicy,
    ) -> PreparedTaskBasisAutoencoding:
        identities = tuple(int(value) for value in sample_ids)
        target = analysis(
            sample(identities),
            torch.tensor(identities, dtype=torch.int64, device=device),
            policy,
        )
        return PreparedTaskBasisAutoencoding(
            source_reference=target.complete_rows,
            target=target,
            encoder=haar_encoder_packet(
                target,
                policy,
                descriptor_width=int(metadata["descriptor_width"]),
                intrinsic_token_count=int(
                    sparsity["intrinsic_field"]["stage_count"]
                ),
                realized_token_count=int(
                    sparsity["realized_graph"]["stage_count"]
                ),
            ),
            policy=policy,
        )

    return TaskBasisSourceFunctionProduct(
        name="orthonormal_haar_2d_v1",
        metric=TaskMetricFunctional(
            name="orthonormal_haar_2d_v1",
            measure=haar_task_metric_relation,
        ),
        sample=sample,
        prepare=prepare,
        source_metrics=lambda: {},
    )


__all__ = [
    "HaarTaskBasisConfig",
    "PackedHaarDocuments",
    "analyze_haar_basis",
    "haar_encoder_packet",
    "haar_layout_function_product",
    "haar_task_basis_config_from_mapping",
    "haar_task_metric_relation",
    "open_haar_autoencoding_data_module",
]
