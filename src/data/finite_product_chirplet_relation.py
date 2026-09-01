"""Invariant task-space measurements for finite-product chirplet sources."""

from __future__ import annotations

import torch

from .finite_product_chirplet_documents import (
    FiniteProductChirpletFunctional,
)
from .header import (
    PackedBasisLayout,
    PackedBasisRows,
    PackedSampledFieldGeometry,
    SelectedTaskBasisDocuments,
    TaskMetricRelation,
    TaskMetricTable,
    accumulate_normalized_group_histogram_counts_,
    allocate_normalized_group_histogram_counts,
    basis_coefficient_metric_covers,
    complete_task_basis_rows,
    exclusive_prefix_offsets,
    finite_product_block_coordinates,
    finalize_normalized_group_histogram_kl,
    packed_owner_ids,
    primary_task_basis_document_metrics,
    task_basis_coordinate_metric_relation,
)


def _document_coordinate_scales(
    rows: PackedBasisRows,
    document_count: int,
) -> torch.Tensor:
    scales = torch.zeros(
        document_count,
        rows.layout.addresses.shape[1],
        dtype=torch.float64,
        device=rows.values.device,
    )
    for begin in range(0, rows.values.shape[0], 65536):
        row_slice = slice(begin, min(begin + 65536, rows.values.shape[0]))
        coordinates = rows.layout.addresses[row_slice].to(torch.float64)
        document_ids = rows.layout.document_ids[row_slice]
        scales = scales.scatter_reduce(
            0,
            document_ids[:, None].expand_as(coordinates),
            coordinates.abs(),
            reduce="amax",
            include_self=True,
        )
    return scales.clamp_min(1.0)


def _temporal_group_relation(
    field_geometry: PackedSampledFieldGeometry,
    block_extents: torch.Tensor,
    temporal_axis_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compile the compact document/time-block relation in C-order."""

    temporal_extents = torch.div(
        field_geometry.domain_extents[:, :temporal_axis_count]
        + block_extents[None, :temporal_axis_count]
        - 1,
        block_extents[None, :temporal_axis_count],
        rounding_mode="floor",
    )
    match temporal_axis_count:
        case 0:
            group_counts = torch.ones(
                field_geometry.domain_extents.shape[0],
                dtype=torch.int64,
                device=block_extents.device,
            )
        case _:
            group_counts = temporal_extents.prod(1)
    group_offsets = exclusive_prefix_offsets(group_counts)
    document_ids = packed_owner_ids(group_offsets)
    local_ordinals = (
        torch.arange(
            document_ids.shape[0],
            dtype=torch.int64,
            device=block_extents.device,
        )
        - group_offsets.index_select(0, document_ids)
    )
    temporal_blocks = torch.empty(
        document_ids.shape[0],
        temporal_axis_count,
        dtype=torch.int64,
        device=block_extents.device,
    )
    remaining = local_ordinals
    selected_extents = temporal_extents.index_select(0, document_ids)
    for axis in reversed(range(temporal_axis_count)):
        temporal_blocks[:, axis] = torch.remainder(
            remaining,
            selected_extents[:, axis],
        )
        remaining = torch.div(
            remaining,
            selected_extents[:, axis],
            rounding_mode="floor",
        )
    return temporal_extents, group_offsets, document_ids, temporal_blocks


def _temporal_groups_for_rows(
    temporal_blocks: torch.Tensor,
    document_ids: torch.Tensor,
    temporal_extents: torch.Tensor,
    group_offsets: torch.Tensor,
) -> torch.Tensor:
    selected_extents = temporal_extents.index_select(0, document_ids)
    local_ordinals = temporal_blocks.new_zeros(temporal_blocks.shape[0])
    for axis in range(temporal_blocks.shape[1]):
        local_ordinals = (
            local_ordinals * selected_extents[:, axis]
            + temporal_blocks[:, axis]
        )
    return group_offsets.index_select(0, document_ids) + local_ordinals


def _finite_product_chirplet_temporal_metric_table(
    field_geometry: PackedSampledFieldGeometry,
    block_extents: torch.Tensor,
    source_identities: torch.Tensor,
    target: PackedBasisRows,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
    *,
    temporal_axis_names: tuple[str, ...],
) -> TaskMetricTable:
    """Measure coefficient quality over every declared temporal coordinate.

    Block ordinals are resolved through the source-declared finite-product
    support relation.  Consequently ``T=1`` and ``T=2`` differ only in the
    number of retained temporal coordinate columns; channel lanes never enter
    this grouping relation.
    """

    temporal_axis_count = len(temporal_axis_names)
    (
        temporal_extents,
        group_offsets,
        group_documents,
        group_temporal_blocks,
    ) = _temporal_group_relation(
        field_geometry,
        block_extents,
        temporal_axis_count,
    )
    group_count = group_documents.shape[0]
    target_rows = torch.zeros(
        group_count,
        dtype=torch.int64,
        device=target.values.device,
    )
    reconstruction_rows = torch.zeros_like(target_rows)
    scalar_counts = torch.zeros_like(target_rows)
    squared_error = torch.zeros(
        group_count,
        dtype=torch.float64,
        device=target.values.device,
    )
    histogram_counts = allocate_normalized_group_histogram_counts(
        target.values,
        group_count,
    )
    lanes = torch.arange(
        target.values.shape[1],
        dtype=torch.int64,
        device=target.values.device,
    )
    for cover in basis_coefficient_metric_covers(
        target,
        reconstruction,
        complete_layout,
        scalar_capacity=target.values.shape[1],
    ):
        temporal_blocks = finite_product_block_coordinates(
            cover.addresses[:, 0],
            cover.document_ids,
            field_geometry.domain_extents,
            block_extents,
        )[:, :temporal_axis_count]
        groups = _temporal_groups_for_rows(
            temporal_blocks,
            cover.document_ids,
            temporal_extents,
            group_offsets,
        )
        target_rows.index_add_(0, groups, torch.ones_like(groups))
        reconstruction_rows.index_add_(
            0,
            groups,
            cover.reconstruction_present.to(torch.int64),
        )
        scalar_counts.index_add_(0, groups, cover.scalar_counts)
        squared_error.index_add_(0, groups, cover.squared_error)
        live = lanes[None] < cover.scalar_counts[:, None]
        accumulate_normalized_group_histogram_counts_(
            histogram_counts,
            cover.target_values[live],
            cover.reconstruction_values[live],
            groups[:, None].expand_as(live)[live],
            cover.population_sigmas[:, None].expand_as(live)[live],
        )
    occupied = target_rows > 0
    target_rows = target_rows[occupied]
    reconstruction_rows = reconstruction_rows[occupied]
    scalar_counts = scalar_counts[occupied]
    squared_error = squared_error[occupied]
    histogram_kl = finalize_normalized_group_histogram_kl(
        histogram_counts
    )[occupied]
    target_rows_float = target_rows.to(torch.float64)
    reconstruction_rows_float = reconstruction_rows.to(torch.float64)
    matched_rows_float = reconstruction_rows_float
    scalar_counts_float = scalar_counts.to(torch.float64)
    group_documents = group_documents[occupied]
    temporal_samples = (
        group_temporal_blocks[occupied]
        * block_extents[None, :temporal_axis_count]
    )
    return TaskMetricTable(
        name="coefficient_time",
        axis_names=("source_identity",) + temporal_axis_names,
        axis_coordinates=torch.cat(
            (
                source_identities.index_select(
                    0,
                    group_documents,
                )[:, None],
                temporal_samples,
            ),
            dim=1,
        ),
        metric_names=(
            "autoencoding_coefficient_mse",
            "support_recall",
            "support_precision",
            "coefficient_histogram_kl",
        ),
        metric_columns=torch.stack(
            (
                squared_error / scalar_counts_float.clamp_min(1.0),
                matched_rows_float / target_rows_float.clamp_min(1.0),
                matched_rows_float
                / reconstruction_rows_float.clamp_min(1.0),
                histogram_kl,
            ),
            dim=1,
        ),
    )


def finite_product_chirplet_task_metric_relation(
    field_geometry: PackedSampledFieldGeometry,
    functional: FiniteProductChirpletFunctional,
    source_identities: torch.Tensor,
    target: SelectedTaskBasisDocuments,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
    *,
    basis_name: str,
    address_names: tuple[str, ...],
    temporal_axis_names: tuple[str, ...],
    retained_population_tables: tuple[str, ...] = (
        "document",
        "coefficient_error_covariance",
        "coefficient_component_histogram",
    ),
) -> TaskMetricRelation:
    """Apply one support/value/rate relation to every finite-product basis.

    Sources own the meaning and names of their explicit address columns.  The
    support algebra, selection/autoencoding decomposition, normalized component
    histogram, and error covariance are otherwise identical for every domain
    rank and every temporal-axis count.
    """

    document_count = source_identities.shape[0]
    active_scalar_counts = (
        field_geometry.runtime_scalar_counts * 2
    )
    complete_rows = complete_task_basis_rows(target.complete)
    primary_metrics = primary_task_basis_document_metrics(
        target,
        conditioning_rows,
        conditioning_energy,
        reconstruction,
        complete_layout,
    )
    coordinate_scales = _document_coordinate_scales(
        complete_rows,
        document_count,
    )
    metric_block_extents = torch.tensor(
        functional.block_extents,
        dtype=torch.int64,
        device=complete_rows.values.device,
    )
    return task_basis_coordinate_metric_relation(
        primary_metrics,
        complete_rows,
        reconstruction,
        complete_layout,
        source_identities,
        active_scalar_counts,
        coordinate_scales,
        address_names,
        basis_name=basis_name,
        scalar_axis_name="scalar_lane",
        retained_population_tables=retained_population_tables,
        additional_tables=(
            _finite_product_chirplet_temporal_metric_table(
                field_geometry,
                metric_block_extents,
                source_identities,
                complete_rows,
                reconstruction,
                complete_layout,
                temporal_axis_names=temporal_axis_names,
            ),
        ),
    )


__all__ = [
    "finite_product_chirplet_task_metric_relation",
]
