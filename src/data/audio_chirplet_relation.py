"""Invariant coefficient-space measurement for audio chirplet documents."""

from typing import NamedTuple

import torch

from .audio_chirplet_types import (
    CHIRP_RATE_ADDRESS_COLUMN,
    SIGNED_FREQUENCY_ADDRESS_COLUMN,
    WINDOW_FAMILY_ADDRESS_COLUMN,
    WINDOW_ORDINAL_ADDRESS_COLUMN,
)
from .audio_media import PackedAudioClips
from .header import (
    PackedBasisLayout,
    PackedBasisRows,
    RecoveredAudioChirpletFunctional,
    SelectedTaskBasisDocuments,
    TaskMetricRelation,
    TaskMetricTable,
    accumulate_normalized_group_histogram_counts_,
    accumulate_grouped_coordinate_covariance_,
    allocate_grouped_coordinate_covariance_accumulator,
    allocate_normalized_group_histogram_counts,
    basis_coefficient_metric_covers,
    basis_scalar_histogram_kl,
    complete_task_basis_rows,
    exclusive_prefix_offsets,
    finalize_normalized_group_histogram_kl,
    finalize_grouped_coordinate_covariance,
    packed_owner_ids,
    primary_task_basis_document_metrics,
    source_order_values,
)


_AUDIO_METRIC_REDUCTION_CHUNK_ROWS = 65536
_AUDIO_PRESENTATION_BINS_PER_SECOND = 24


class _CompactAudioTimeBins(NamedTuple):
    minimum_by_document: torch.Tensor
    group_offsets: torch.Tensor
    document_ids: torch.Tensor
    time_bins: torch.Tensor


def _positions_by_packed_ordinal(
    document_offsets: torch.Tensor,
    ordinals: torch.Tensor,
) -> torch.Tensor:
    documents = packed_owner_ids(document_offsets)
    positions = torch.arange(
        ordinals.shape[0],
        dtype=torch.int64,
        device=ordinals.device,
    )
    return source_order_values(
        positions,
        document_offsets.index_select(0, documents) + ordinals,
    )


def _presentation_time_samples(
    functional: RecoveredAudioChirpletFunctional,
    window_positions_by_ordinal: torch.Tensor,
    document_ids: torch.Tensor,
    addresses: torch.Tensor,
) -> torch.Tensor:
    window_families = addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN]
    window_ordinal_positions = (
        functional.window_document_offsets.index_select(0, document_ids)
        + window_families
    )
    window_positions = window_positions_by_ordinal.index_select(
        0,
        window_ordinal_positions,
    )
    window_lengths = functional.window_lengths.index_select(0, window_positions)
    hop_lengths = functional.hop_lengths.index_select(0, window_positions)
    window_starts = functional.first_window_start_samples.index_select(
        0,
        window_positions,
    )
    return (
        window_starts
        + addresses[:, WINDOW_ORDINAL_ADDRESS_COLUMN] * hop_lengths
        + torch.div(window_lengths, 2, rounding_mode="floor")
    )


def _presentation_time_bins(
    functional: RecoveredAudioChirpletFunctional,
    window_positions_by_ordinal: torch.Tensor,
    document_ids: torch.Tensor,
    addresses: torch.Tensor,
) -> torch.Tensor:
    return torch.div(
        _presentation_time_samples(
            functional,
            window_positions_by_ordinal,
            document_ids,
            addresses,
        )
        * _AUDIO_PRESENTATION_BINS_PER_SECOND,
        functional.sample_rates.index_select(0, document_ids),
        rounding_mode="floor",
    )


def _compact_audio_time_bins(
    functional: RecoveredAudioChirpletFunctional,
    window_positions_by_ordinal: torch.Tensor,
    target: PackedBasisRows,
) -> _CompactAudioTimeBins:
    """Discover the compact per-document bin ranges in bounded row covers."""

    document_count = functional.sample_counts.shape[0]
    integer_range = torch.iinfo(torch.int64)
    minimum_by_document = torch.full(
        (document_count,),
        integer_range.max,
        dtype=torch.int64,
        device=target.values.device,
    )
    maximum_by_document = torch.full(
        (document_count,),
        integer_range.min,
        dtype=torch.int64,
        device=target.values.device,
    )
    for begin in range(
        0,
        target.values.shape[0],
        _AUDIO_METRIC_REDUCTION_CHUNK_ROWS,
    ):
        length = min(
            _AUDIO_METRIC_REDUCTION_CHUNK_ROWS,
            target.values.shape[0] - begin,
        )
        row_slice = slice(begin, begin + length)
        document_ids = target.layout.document_ids[row_slice]
        time_bins = _presentation_time_bins(
            functional,
            window_positions_by_ordinal,
            document_ids,
            target.layout.addresses[row_slice],
        )
        minimum_by_document = minimum_by_document.scatter_reduce(
            0,
            document_ids,
            time_bins,
            reduce="amin",
            include_self=True,
        )
        maximum_by_document = maximum_by_document.scatter_reduce(
            0,
            document_ids,
            time_bins,
            reduce="amax",
            include_self=True,
        )
    occupied = minimum_by_document <= maximum_by_document
    minimum_by_document = torch.where(
        occupied,
        minimum_by_document,
        torch.zeros_like(minimum_by_document),
    )
    maximum_by_document = torch.where(
        occupied,
        maximum_by_document,
        minimum_by_document,
    )
    group_counts = (
        maximum_by_document
        - minimum_by_document
        + occupied.to(torch.int64)
    )
    group_offsets = exclusive_prefix_offsets(group_counts)
    document_ids = packed_owner_ids(group_offsets)
    group_positions = torch.arange(
        document_ids.shape[0],
        dtype=torch.int64,
        device=target.values.device,
    )
    time_bins = (
        minimum_by_document.index_select(0, document_ids)
        + group_positions
        - group_offsets.index_select(0, document_ids)
    )
    return _CompactAudioTimeBins(
        minimum_by_document=minimum_by_document,
        group_offsets=group_offsets,
        document_ids=document_ids,
        time_bins=time_bins,
    )


def _time_bin_groups(
    compact: _CompactAudioTimeBins,
    document_ids: torch.Tensor,
    time_bins: torch.Tensor,
) -> torch.Tensor:
    return (
        compact.group_offsets.index_select(0, document_ids)
        + time_bins
        - compact.minimum_by_document.index_select(0, document_ids)
    )


def _frame_relation(
    functional: RecoveredAudioChirpletFunctional,
    window_positions_by_ordinal: torch.Tensor,
    target: PackedBasisRows,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    compact = _compact_audio_time_bins(
        functional,
        window_positions_by_ordinal,
        target,
    )
    group_count = compact.document_ids.shape[0]
    target_rows = torch.zeros(
        group_count,
        dtype=torch.int64,
        device=target.values.device,
    )
    reconstruction_rows = torch.zeros_like(target_rows)
    matched = torch.zeros_like(target_rows)
    scalar_count = torch.zeros_like(target_rows)
    error = torch.zeros(
        group_count,
        dtype=torch.float64,
        device=target.values.device,
    )
    histogram_counts = allocate_normalized_group_histogram_counts(
        target.values,
        group_count,
    )
    scalar_lanes = torch.arange(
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
        document_ids = cover.document_ids
        time_bins = _presentation_time_bins(
            functional,
            window_positions_by_ordinal,
            document_ids,
            cover.addresses,
        )
        groups = _time_bin_groups(compact, document_ids, time_bins)
        target_rows.index_add_(0, groups, torch.ones_like(groups))
        reconstruction_rows.index_add_(
            0,
            groups,
            cover.reconstruction_present.to(torch.int64),
        )
        matched.index_add_(
            0,
            groups,
            cover.reconstruction_present.to(torch.int64),
        )
        scalar_count.index_add_(0, groups, cover.scalar_counts)
        error.index_add_(0, groups, cover.squared_error)

        live = scalar_lanes[None, :] < cover.scalar_counts[:, None]
        scalar_groups = groups[:, None].expand_as(live)[live]
        accumulate_normalized_group_histogram_counts_(
            histogram_counts,
            cover.target_values[live],
            cover.reconstruction_values[live],
            scalar_groups,
            cover.population_sigmas[:, None].expand_as(live)[live],
        )
    occupied = (target_rows + reconstruction_rows) > 0
    coordinates = torch.stack(
        (
            compact.document_ids[occupied],
            compact.time_bins[occupied],
        ),
        dim=1,
    )
    target_rows = target_rows[occupied]
    reconstruction_rows = reconstruction_rows[occupied]
    matched = matched[occupied]
    scalar_count = scalar_count[occupied]
    error = error[occupied]
    histogram_kl = finalize_normalized_group_histogram_kl(
        histogram_counts
    )[occupied]
    target_rows_float = target_rows.to(torch.float64)
    reconstruction_rows_float = reconstruction_rows.to(torch.float64)
    matched_float = matched.to(torch.float64)
    scalar_count_float = scalar_count.to(torch.float64)
    return coordinates, torch.stack(
        (
            error / scalar_count_float.clamp_min(1.0),
            histogram_kl,
            error,
            matched_float / target_rows_float.clamp_min(1.0),
            matched_float / reconstruction_rows_float.clamp_min(1.0),
            target_rows_float,
            reconstruction_rows_float,
        ),
        dim=1,
    )


def _component_histogram_relation(
    functional: RecoveredAudioChirpletFunctional,
    scalar_capacity: int,
    target: PackedBasisRows,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    document_ids, scalar_lanes, divergence = basis_scalar_histogram_kl(
        target,
        reconstruction,
        complete_layout,
        functional.channel_counts * 2,
        scalar_capacity=scalar_capacity,
    )
    return (
        document_ids,
        torch.div(scalar_lanes, 2, rounding_mode="floor"),
        torch.remainder(scalar_lanes, 2),
        divergence,
    )


def _normalized_error_coordinates(
    functional: RecoveredAudioChirpletFunctional,
    window_positions_by_ordinal: torch.Tensor,
    rate_positions_by_ordinal: torch.Tensor,
    document_ids: torch.Tensor,
    addresses: torch.Tensor,
) -> torch.Tensor:
    window_family = addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN]
    window_ordinal_positions = (
        functional.window_document_offsets.index_select(0, document_ids)
        + window_family
    )
    window_positions = window_positions_by_ordinal.index_select(
        0,
        window_ordinal_positions,
    )
    window_lengths = functional.window_lengths.index_select(
        0,
        window_positions,
    ).to(torch.float64)
    rate_ordinal_positions = (
        functional.chirp_rate_document_offsets.index_select(0, document_ids)
        + addresses[:, CHIRP_RATE_ADDRESS_COLUMN]
    )
    rate_positions = rate_positions_by_ordinal.index_select(
        0,
        rate_ordinal_positions,
    )
    window_family_counts = functional.window_document_offsets.diff()
    coordinates = torch.stack(
        (
            window_family.to(torch.float64)
            / (window_family_counts.index_select(0, document_ids) - 1).clamp_min(
                1
            ),
            _presentation_time_samples(
                functional,
                window_positions_by_ordinal,
                document_ids,
                addresses,
            ).to(torch.float64)
            / functional.sample_counts.index_select(
                0,
                document_ids,
            ).clamp_min(1),
            addresses[:, SIGNED_FREQUENCY_ADDRESS_COLUMN].to(torch.float64)
            / (0.5 * window_lengths),
            functional.chirp_rates_q16.to(torch.float64).index_select(
                0,
                rate_positions,
            )
            / functional.chirp_rates_q16.abs().amax().clamp_min(1),
        ),
        dim=1,
    )
    return coordinates


def measure_audio_chirplet_relation(
    source: PackedAudioClips,
    functional: RecoveredAudioChirpletFunctional,
    target: SelectedTaskBasisDocuments,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
) -> TaskMetricRelation:
    """Measure support, values, and rate in the declared chirplet frame."""

    scalar_capacity = target.complete.values.shape[1]
    primary = primary_task_basis_document_metrics(
        target,
        conditioning_rows,
        conditioning_energy,
        reconstruction,
        complete_layout,
    )
    complete_rows = complete_task_basis_rows(target.complete)
    window_positions_by_ordinal = _positions_by_packed_ordinal(
        functional.window_document_offsets,
        functional.window_family_ordinals,
    )
    rate_positions_by_ordinal = _positions_by_packed_ordinal(
        functional.chirp_rate_document_offsets,
        functional.chirp_rate_ordinals,
    )
    frame_coordinates, frame_columns = _frame_relation(
        functional,
        window_positions_by_ordinal,
        complete_rows,
        reconstruction,
        complete_layout,
    )
    component_documents, channels, complex_parts, histogram_kl = (
        _component_histogram_relation(
            functional,
            scalar_capacity,
            complete_rows,
            reconstruction,
            complete_layout,
        )
    )
    coordinate_names = (
        "window_family",
        "time",
        "signed_frequency",
        "chirp_rate",
    )
    covariance_accumulator = allocate_grouped_coordinate_covariance_accumulator(
        complete_rows.values,
        functional.sample_counts.shape[0],
        len(coordinate_names),
    )
    for cover in basis_coefficient_metric_covers(
        complete_rows,
        reconstruction,
        complete_layout,
        scalar_capacity=scalar_capacity,
    ):
        normalized_coordinates = _normalized_error_coordinates(
            functional,
            window_positions_by_ordinal,
            rate_positions_by_ordinal,
            cover.document_ids,
            cover.addresses,
        )
        accumulate_grouped_coordinate_covariance_(
            covariance_accumulator,
            cover.squared_error,
            cover.document_ids,
            normalized_coordinates,
        )
    covariance_names, covariance = finalize_grouped_coordinate_covariance(
        covariance_accumulator,
        coordinate_names,
        metric_name_prefix="coefficient_error_covariance_",
    )
    duration_seconds = functional.sample_counts / functional.sample_rates
    audio_document_columns = torch.stack(
        (
            primary.autoencoding_squared_error
            / conditioning_energy.clamp_min(
                torch.finfo(torch.float32).tiny
            ),
            primary.retained_coefficient_rows / duration_seconds,
            primary.retained_scalar_counts / duration_seconds,
        ),
        dim=1,
    )
    document_names = primary.metric_names + (
        "conditioning_reconstruction_relative_squared_error",
        "conditioning_coefficient_rows_per_second",
        "conditioning_coefficient_scalars_per_second",
    )
    document_columns = torch.cat(
        (primary.metric_columns, audio_document_columns),
        dim=1,
    )
    frame_sample_ids = source.sample_ids[frame_coordinates[:, 0]]
    component_sample_ids = source.sample_ids[component_documents]
    return TaskMetricRelation(
        basis_name="source_assigned_complex_audio_chirplet_frame_v2",
        retained_population_tables=(
            "document",
            "coefficient_time",
            "coefficient_component_histogram",
        ),
        tables=(
            TaskMetricTable(
                name="document",
                axis_names=(
                    "source_identity",
                    "duration_index",
                    "artifact_id",
                    "media_start_sample",
                ),
                axis_coordinates=torch.stack(
                    (
                        source.sample_ids,
                        source.duration_indices,
                        source.artifact_ids,
                        source.media_start_samples,
                    ),
                    dim=1,
                ),
                metric_names=document_names,
                metric_columns=document_columns,
            ),
            TaskMetricTable(
                name="coefficient_time",
                axis_names=("source_identity", "time_bin_24hz"),
                axis_coordinates=torch.cat(
                    (frame_sample_ids[:, None], frame_coordinates[:, 1:]),
                    dim=1,
                ),
                metric_names=(
                    "autoencoding_coefficient_mse",
                    "coefficient_histogram_kl",
                    "coefficient_error_energy",
                    "support_recall",
                    "support_precision",
                    "target_rows",
                    "reconstruction_rows",
                ),
                metric_columns=frame_columns,
            ),
            TaskMetricTable(
                name="coefficient_component_histogram",
                axis_names=("source_identity", "channel", "complex_part"),
                axis_coordinates=torch.stack(
                    (
                        component_sample_ids,
                        channels,
                        complex_parts,
                    ),
                    dim=1,
                ),
                metric_names=("coefficient_histogram_kl",),
                metric_columns=histogram_kl[:, None],
            ),
            TaskMetricTable(
                name="coefficient_error_covariance",
                axis_names=("source_identity",),
                axis_coordinates=source.sample_ids[:, None],
                metric_names=covariance_names,
                metric_columns=covariance,
            ),
        ),
    )


__all__ = [
    "measure_audio_chirplet_relation",
]
