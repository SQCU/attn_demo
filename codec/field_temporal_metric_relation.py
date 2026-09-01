"""Packed device measurements over source-declared temporal products."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from codec.task_basis_artifacts import representative_document_indices
from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.header import (
    PackedSampledFields,
    TaskMetricRelation,
    TaskMetricTable,
    accumulate_grouped_coordinate_covariance_,
    allocate_grouped_coordinate_covariance_accumulator,
    finalize_grouped_coordinate_covariance,
    grouped_sum,
    mixed_radix_coordinates,
    normalized_group_histogram_kl,
    packed_owner_ids,
    packed_owner_local_positions,
    task_metric_table,
)


_FIELD_METRIC_REDUCTION_CHUNK_ROWS = 65536


def packed_field_domains_match(
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
) -> bool:
    """Compare the literal ragged domains of two sampled-field relations."""

    return (
        tuple(target.values.shape) == tuple(reconstruction.values.shape)
        and torch.equal(
            target.geometry.document_offsets,
            reconstruction.geometry.document_offsets,
        )
        and torch.equal(
            target.geometry.domain_extents,
            reconstruction.geometry.domain_extents,
        )
        and torch.equal(
            target.geometry.runtime_scalar_counts,
            reconstruction.geometry.runtime_scalar_counts,
        )
    )


def _packed_field_coordinates(
    document_offsets: torch.Tensor,
    domain_extents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the shared mixed-radix lowering to each ragged document."""

    document_ids = packed_owner_ids(document_offsets)
    local_positions = packed_owner_local_positions(document_offsets)
    coordinates = mixed_radix_coordinates(
        local_positions,
        domain_extents.index_select(0, document_ids),
    )
    return document_ids, coordinates


def undefined_packed_field_temporal_metric_relation(
    source_identities: torch.Tensor,
    reference_values: torch.Tensor,
    *,
    functional_name: str,
    temporal_axis_names: tuple[str, ...],
    support_axis_names: tuple[str, ...],
) -> TaskMetricRelation:
    """Retain one source-neutral secondary-field schema without a domain."""

    amplitude_metric = f"error_after_{functional_name}_mse"
    color_metric = f"channel_histogram_kl_after_{functional_name}"
    document_count = source_identities.shape[0]
    covariance_names, _ = finalize_grouped_coordinate_covariance(
        allocate_grouped_coordinate_covariance_accumulator(
            reference_values,
            document_count,
            len(support_axis_names),
        ),
        support_axis_names,
        metric_name_prefix="spatial_error_covariance_",
    )
    undefined = reference_values.new_full(
        (document_count, 1),
        torch.nan,
        dtype=torch.float32,
    )
    match temporal_axis_names:
        case ():
            time_coordinates = source_identities[:, None]
            time_columns = undefined.expand(
                document_count,
                2 + len(covariance_names),
            )
        case _:
            time_coordinates = source_identities.new_empty(
                (0, 1 + len(temporal_axis_names))
            )
            time_columns = undefined.new_empty(
                (0, 2 + len(covariance_names))
            )
    return TaskMetricRelation(
        basis_name=functional_name,
        retained_population_tables=(
            "secondary_document",
            "secondary_channel_histogram_time",
        ),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=source_identities[:, None],
                metric_names=(amplitude_metric,),
                metric_columns=undefined,
            ),
            TaskMetricTable(
                name="secondary_field_time",
                axis_names=("source_identity",) + temporal_axis_names,
                axis_coordinates=time_coordinates,
                metric_names=(amplitude_metric, color_metric)
                + covariance_names,
                metric_columns=time_columns,
            ),
            TaskMetricTable(
                name="secondary_channel_histogram_time",
                axis_names=("source_identity",)
                + temporal_axis_names
                + ("channel",),
                axis_coordinates=source_identities.new_empty(
                    (0, 2 + len(temporal_axis_names))
                ),
                metric_names=(color_metric,),
                metric_columns=undefined.new_empty((0, 1)),
            ),
        ),
    )


def _matched_packed_field_temporal_metric_relation(
    source_identities: torch.Tensor,
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
    *,
    functional_name: str,
    temporal_axis_names: tuple[str, ...],
    temporal_axis_ordinals: tuple[int, ...],
    support_axis_names: tuple[str, ...],
    support_axis_ordinals: tuple[int, ...],
) -> TaskMetricRelation:
    """Measure one ragged field population at its full temporal product."""
    document_count = target.geometry.domain_extents.shape[0]
    scalar_capacity = target.values.shape[1]
    document_ids, coordinates = _packed_field_coordinates(
        target.geometry.document_offsets,
        target.geometry.domain_extents,
    )
    target_values = target.values.to(torch.float32)
    reconstruction_values = reconstruction.values.to(torch.float32)
    scalar_lanes = torch.arange(
        scalar_capacity,
        dtype=torch.int64,
        device=target.values.device,
    )
    row_scalar_counts = target.geometry.runtime_scalar_counts.index_select(
        0,
        document_ids,
    )
    live = scalar_lanes[None, :] < row_scalar_counts[:, None]
    squared_error = (target_values - reconstruction_values).square() * live
    row_squared_error = squared_error.sum(1)

    temporal_ordinals = torch.tensor(
        temporal_axis_ordinals,
        dtype=torch.int64,
        device=target.values.device,
    )
    time_relation = torch.cat(
        (
            document_ids[:, None],
            coordinates.index_select(1, temporal_ordinals),
        ),
        dim=1,
    )
    time_coordinates, time_groups = torch.unique(
        time_relation,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    time_count = time_coordinates.shape[0]
    time_documents = time_coordinates[:, 0]
    time_squared_error = grouped_sum(
        row_squared_error,
        time_groups,
        time_count,
    )
    time_scalar_counts = grouped_sum(
        row_scalar_counts.to(torch.float32),
        time_groups,
        time_count,
    )
    time_mse = time_squared_error / time_scalar_counts.clamp_min(1.0)

    scalar_documents = document_ids[:, None].expand_as(live)[live]
    scalar_lane_rows = scalar_lanes[None, :].expand_as(live)[live]
    normalization_groups = scalar_documents * scalar_capacity + scalar_lane_rows
    normalization_group_count = document_count * scalar_capacity
    normalization_energy = grouped_sum(
        target_values[live].square(),
        normalization_groups,
        normalization_group_count,
    )
    normalization_counts = grouped_sum(
        torch.ones_like(target_values[live]),
        normalization_groups,
        normalization_group_count,
    )
    normalization = torch.sqrt(
        normalization_energy / normalization_counts.clamp_min(1.0)
    ).clamp_min(torch.finfo(torch.float32).tiny)
    histogram_groups = (
        time_groups[:, None] * scalar_capacity + scalar_lanes[None, :]
    ).expand_as(live)[live]
    histogram_kl = normalized_group_histogram_kl(
        target_values[live],
        reconstruction_values[live],
        histogram_groups,
        normalization.index_select(0, normalization_groups),
        group_count=time_count * scalar_capacity,
    ).reshape(time_count, scalar_capacity)
    time_lane_live = (
        scalar_lanes[None, :]
        < target.geometry.runtime_scalar_counts.index_select(
            0,
            time_documents,
        )[:, None]
    )
    mean_histogram_kl = (
        (histogram_kl * time_lane_live).sum(1)
        / time_lane_live.sum(1).clamp_min(1)
    )

    support_ordinals = torch.tensor(
        support_axis_ordinals,
        dtype=torch.int64,
        device=target.values.device,
    )
    support_coordinates = coordinates.index_select(1, support_ordinals)
    support_extents = target.geometry.domain_extents.index_select(
        0,
        document_ids,
    ).index_select(1, support_ordinals)
    normalized_support = support_coordinates.to(torch.float64) / (
        support_extents - 1
    ).clamp_min(1).to(torch.float64)
    covariance_accumulator = allocate_grouped_coordinate_covariance_accumulator(
        row_squared_error,
        time_count,
        len(support_axis_names),
    )
    for begin in range(
        0,
        row_squared_error.shape[0],
        _FIELD_METRIC_REDUCTION_CHUNK_ROWS,
    ):
        row_slice = slice(
            begin,
            min(
                begin + _FIELD_METRIC_REDUCTION_CHUNK_ROWS,
                row_squared_error.shape[0],
            ),
        )
        accumulate_grouped_coordinate_covariance_(
            covariance_accumulator,
            row_squared_error[row_slice],
            time_groups[row_slice],
            normalized_support[row_slice],
        )
    covariance_names, covariance = finalize_grouped_coordinate_covariance(
        covariance_accumulator,
        support_axis_names,
        metric_name_prefix="spatial_error_covariance_",
    )

    document_squared_error = grouped_sum(
        row_squared_error,
        document_ids,
        document_count,
    )
    document_scalar_counts = grouped_sum(
        row_scalar_counts.to(torch.float32),
        document_ids,
        document_count,
    )
    amplitude_metric = f"error_after_{functional_name}_mse"
    color_metric = f"channel_histogram_kl_after_{functional_name}"
    time_axis_coordinates = torch.cat(
        (
            source_identities.index_select(0, time_documents)[:, None],
            time_coordinates[:, 1:],
        ),
        dim=1,
    )
    active_time_positions, active_lanes = torch.nonzero(
        time_lane_live,
        as_tuple=True,
    )
    active_time_coordinates = time_coordinates.index_select(
        0,
        active_time_positions,
    )
    channel_axis_coordinates = torch.cat(
        (
            source_identities.index_select(
                0,
                active_time_coordinates[:, 0],
            )[:, None],
            active_time_coordinates[:, 1:],
            active_lanes[:, None],
        ),
        dim=1,
    )
    return TaskMetricRelation(
        basis_name=functional_name,
        retained_population_tables=(
            "secondary_document",
            "secondary_channel_histogram_time",
        ),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=source_identities[:, None],
                metric_names=(amplitude_metric,),
                metric_columns=(
                    document_squared_error
                    / document_scalar_counts.clamp_min(1.0)
                )[:, None],
            ),
            TaskMetricTable(
                name="secondary_field_time",
                axis_names=("source_identity",) + temporal_axis_names,
                axis_coordinates=time_axis_coordinates,
                metric_names=(amplitude_metric, color_metric) + covariance_names,
                metric_columns=torch.cat(
                    (
                        time_mse[:, None],
                        mean_histogram_kl[:, None],
                        covariance,
                    ),
                    dim=1,
                ),
            ),
            TaskMetricTable(
                name="secondary_channel_histogram_time",
                axis_names=("source_identity",)
                + temporal_axis_names
                + ("channel",),
                axis_coordinates=channel_axis_coordinates,
                metric_names=(color_metric,),
                metric_columns=histogram_kl[
                    active_time_positions,
                    active_lanes,
                ][:, None],
            ),
        ),
    )


def _packed_field_temporal_metric_result(
    source_identities: torch.Tensor,
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
    *,
    functional_name: str,
    temporal_axis_names: tuple[str, ...],
    temporal_axis_ordinals: tuple[int, ...],
    support_axis_names: tuple[str, ...],
    support_axis_ordinals: tuple[int, ...],
) -> tuple[TaskMetricRelation, PackedSampledFields | None]:
    """Measure and retain compatibility from one literal domain comparison."""

    match packed_field_domains_match(target, reconstruction):
        case False:
            return (
                undefined_packed_field_temporal_metric_relation(
                    source_identities,
                    target.values,
                    functional_name=functional_name,
                    temporal_axis_names=temporal_axis_names,
                    support_axis_names=support_axis_names,
                ),
                None,
            )
        case True:
            return (
                _matched_packed_field_temporal_metric_relation(
                    source_identities,
                    target,
                    reconstruction,
                    functional_name=functional_name,
                    temporal_axis_names=temporal_axis_names,
                    temporal_axis_ordinals=temporal_axis_ordinals,
                    support_axis_names=support_axis_names,
                    support_axis_ordinals=support_axis_ordinals,
                ),
                reconstruction,
            )


def packed_field_temporal_metric_relation(
    source_identities: torch.Tensor,
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
    *,
    functional_name: str,
    temporal_axis_names: tuple[str, ...],
    temporal_axis_ordinals: tuple[int, ...],
    support_axis_names: tuple[str, ...],
    support_axis_ordinals: tuple[int, ...],
) -> TaskMetricRelation:
    """Measure one ragged field population at its full temporal product."""

    return _packed_field_temporal_metric_result(
        source_identities,
        target,
        reconstruction,
        functional_name=functional_name,
        temporal_axis_names=temporal_axis_names,
        temporal_axis_ordinals=temporal_axis_ordinals,
        support_axis_names=support_axis_names,
        support_axis_ordinals=support_axis_ordinals,
    )[0]


def packed_field_task_basis_interpretation(
    source_identities: torch.Tensor,
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
    *,
    functional_name: str,
    temporal_axis_names: tuple[str, ...],
    temporal_axis_ordinals: tuple[int, ...],
    support_axis_names: tuple[str, ...],
    support_axis_ordinals: tuple[int, ...],
) -> TaskBasisInterpretation:
    """Build the one secondary-field interpretation from a synthesized pair."""

    relation, retained_reconstruction = _packed_field_temporal_metric_result(
        source_identities,
        target,
        reconstruction,
        functional_name=functional_name,
        temporal_axis_names=temporal_axis_names,
        temporal_axis_ordinals=temporal_axis_ordinals,
        support_axis_names=support_axis_names,
        support_axis_ordinals=support_axis_ordinals,
    )
    return TaskBasisInterpretation(
        relation=relation,
        target=target,
        reconstruction=retained_reconstruction,
    )


def _selected_packed_field_documents(
    fields: PackedSampledFields,
    selected_documents: Sequence[int],
) -> tuple[torch.Tensor, ...]:
    """Extract selected fields through the one packed-document projection."""

    selected_fields = []
    for document in selected_documents:
        begin = int(fields.geometry.document_offsets[document])
        end = int(fields.geometry.document_offsets[document + 1])
        extents = tuple(
            int(value) for value in fields.geometry.domain_extents[document]
        )
        scalar_count = int(
            fields.geometry.runtime_scalar_counts[document]
        )
        selected_fields.append(
            fields.values[begin:end, :scalar_count].reshape(
                *extents,
                scalar_count,
            )
        )
    return tuple(selected_fields)


def selected_representative_packed_field_pairs(
    relation: TaskMetricRelation,
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
    representative_source_identities: tuple[int, ...],
) -> tuple[
    torch.Tensor,
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
]:
    """Resolve and extract representative packed fields once."""

    selected = representative_document_indices(
        task_metric_table(relation, "document"),
        representative_source_identities,
    )
    selected_documents = tuple(int(value) for value in selected)
    return (
        selected,
        _selected_packed_field_documents(target, selected_documents),
        _selected_packed_field_documents(
            reconstruction,
            selected_documents,
        ),
    )


__all__ = [
    "packed_field_domains_match",
    "packed_field_task_basis_interpretation",
    "packed_field_temporal_metric_relation",
    "selected_representative_packed_field_pairs",
    "undefined_packed_field_temporal_metric_relation",
]
