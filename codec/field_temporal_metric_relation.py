"""Packed device measurements over source-declared temporal products."""

from __future__ import annotations

import torch

from src.data.task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
    normalized_group_histogram_kl,
    sum_by,
)


def _packed_domain_coordinates(
    document_offsets: torch.Tensor,
    domain_extents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover mixed-radix coordinates for one ragged device relation."""

    document_count = domain_extents.shape[0]
    document_ids = torch.repeat_interleave(
        torch.arange(
            document_count,
            dtype=torch.int64,
            device=document_offsets.device,
        ),
        document_offsets.diff(),
    )
    row_count = document_ids.shape[0]
    local_ordinals = (
        torch.arange(
            row_count,
            dtype=torch.int64,
            device=document_offsets.device,
        )
        - document_offsets.index_select(0, document_ids)
    )
    row_extents = domain_extents.index_select(0, document_ids)
    reverse_products = torch.flip(
        torch.cumprod(torch.flip(row_extents, dims=(1,)), dim=1),
        dims=(1,),
    )
    strides = torch.cat(
        (
            reverse_products[:, 1:],
            torch.ones(
                row_count,
                1,
                dtype=torch.int64,
                device=document_offsets.device,
            ),
        ),
        dim=1,
    )
    coordinates = torch.remainder(
        torch.div(
            local_ordinals[:, None],
            strides,
            rounding_mode="floor",
        ),
        row_extents,
    )
    return document_ids, coordinates


def packed_field_temporal_metric_relation(
    source_identities: torch.Tensor,
    document_offsets: torch.Tensor,
    domain_extents: torch.Tensor,
    runtime_scalar_counts: torch.Tensor,
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    *,
    functional_name: str,
    temporal_axis_names: tuple[str, ...],
    temporal_axis_ordinals: tuple[int, ...],
    support_axis_names: tuple[str, ...],
    support_axis_ordinals: tuple[int, ...],
) -> TaskMetricRelation:
    """Measure one ragged field population at its full temporal product."""

    document_count = domain_extents.shape[0]
    scalar_capacity = target.shape[1]
    document_ids, coordinates = _packed_domain_coordinates(
        document_offsets,
        domain_extents,
    )
    target_values = target.to(torch.float32)
    reconstruction_values = reconstruction.to(torch.float32)
    scalar_lanes = torch.arange(
        scalar_capacity,
        dtype=torch.int64,
        device=target.device,
    )
    row_scalar_counts = runtime_scalar_counts.index_select(0, document_ids)
    live = scalar_lanes[None, :] < row_scalar_counts[:, None]
    squared_error = (target_values - reconstruction_values).square() * live
    row_squared_error = squared_error.sum(1)

    temporal_ordinals = torch.tensor(
        temporal_axis_ordinals,
        dtype=torch.int64,
        device=target.device,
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
    time_squared_error = sum_by(
        row_squared_error,
        time_groups,
        time_count,
    )
    time_scalar_counts = sum_by(
        row_scalar_counts.to(torch.float32),
        time_groups,
        time_count,
    )
    time_mse = time_squared_error / time_scalar_counts.clamp_min(1.0)

    scalar_documents = document_ids[:, None].expand_as(live)[live]
    scalar_lane_rows = scalar_lanes[None, :].expand_as(live)[live]
    normalization_groups = scalar_documents * scalar_capacity + scalar_lane_rows
    normalization_group_count = document_count * scalar_capacity
    normalization_energy = sum_by(
        target_values[live].square(),
        normalization_groups,
        normalization_group_count,
    )
    normalization_counts = sum_by(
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
        < runtime_scalar_counts.index_select(0, time_documents)[:, None]
    )
    mean_histogram_kl = (
        (histogram_kl * time_lane_live).sum(1)
        / time_lane_live.sum(1).clamp_min(1)
    )

    match support_axis_names:
        case ():
            # The empty support product carries no error-covariance columns.
            covariance_pairs: tuple[tuple[int, int], ...] = ()
            covariance = row_squared_error.new_zeros(time_count, 0)
        case _:
            support_ordinals = torch.tensor(
                support_axis_ordinals,
                dtype=torch.int64,
                device=target.device,
            )
            support_coordinates = coordinates.index_select(1, support_ordinals)
            support_extents = domain_extents.index_select(
                0,
                document_ids,
            ).index_select(1, support_ordinals)
            normalized_support = support_coordinates.to(torch.float32) / (
                support_extents - 1
            ).clamp_min(1).to(torch.float32)
            weight_sum = time_squared_error.clamp_min(
                torch.finfo(torch.float32).tiny
            )
            support_means = torch.stack(
                tuple(
                    sum_by(
                        row_squared_error * normalized_support[:, axis],
                        time_groups,
                        time_count,
                    )
                    / weight_sum
                    for axis in range(len(support_axis_names))
                ),
                dim=1,
            )
            centered_support = normalized_support - support_means.index_select(
                0,
                time_groups,
            )
            covariance_pairs = tuple(
                (left, right)
                for left in range(len(support_axis_names))
                for right in range(left, len(support_axis_names))
            )
            covariance = torch.stack(
                tuple(
                    sum_by(
                        row_squared_error
                        * centered_support[:, left]
                        * centered_support[:, right],
                        time_groups,
                        time_count,
                    )
                    / weight_sum
                    for left, right in covariance_pairs
                ),
                dim=1,
            )

    document_squared_error = sum_by(
        row_squared_error,
        document_ids,
        document_count,
    )
    document_scalar_counts = sum_by(
        row_scalar_counts.to(torch.float32),
        document_ids,
        document_count,
    )
    amplitude_metric = f"error_after_{functional_name}_mse"
    color_metric = f"channel_histogram_kl_after_{functional_name}"
    covariance_names = tuple(
        f"spatial_error_covariance_{support_axis_names[left]}_"
        f"{support_axis_names[right]}"
        for left, right in covariance_pairs
    )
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
            "secondary_field_time",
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


__all__ = ["packed_field_temporal_metric_relation"]
