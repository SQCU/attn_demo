"""Invariant coefficient-space measurement for audio chirplet documents."""

from typing import NamedTuple

import torch

from .audio_chirplet_types import (
    CHIRP_RATE_ADDRESS_COLUMN,
    SIGNED_FREQUENCY_ADDRESS_COLUMN,
    WINDOW_FAMILY_ADDRESS_COLUMN,
    WINDOW_ORDINAL_ADDRESS_COLUMN,
)
from .audio_chirplet_rate_authority import AudioChirpletRateAuthoritySelection
from .audio_chirplet_synthesis import RecoveredAudioChirpletFunctional
from .basis_rows import (
    PackedBasisLayout,
)
from .product_refinement import source_order_values
from .source_sampling import exclusive_prefix_offsets, packed_owner_ids
from .task_metric_relation import (
    BasisCoefficientMetricCover,
    GroupedCoefficientCoverMetricAccumulator,
    GroupedCoefficientCoverMetricSummary,
    TaskMetricRelation,
    TaskMetricTable,
    TaskBasisCoefficientMetricSummary,
    accumulate_grouped_coefficient_cover_metric_,
    allocate_grouped_coefficient_cover_metric_accumulator,
    finalize_grouped_coefficient_cover_metric_accumulator,
    merge_grouped_coefficient_cover_metric_accumulator_,
)


_AUDIO_METRIC_REDUCTION_CHUNK_ROWS = 65536
_AUDIO_PRESENTATION_BINS_PER_SECOND = 24


class _CompactAudioTimeBins(NamedTuple):
    minimum_by_document: torch.Tensor
    group_offsets: torch.Tensor
    document_ids: torch.Tensor
    time_bins: torch.Tensor


class AudioChirpletTimeMetricAccumulator(NamedTuple):
    """Compact mergeable coefficient-time state for decoder row spans."""

    window_positions_by_ordinal: torch.Tensor
    compact: _CompactAudioTimeBins
    metric: GroupedCoefficientCoverMetricAccumulator


class AudioChirpletTimeMetricSummary(NamedTuple):
    """Conditional value metrics over decoder-present coefficient rows."""

    coordinates: torch.Tensor
    metric: GroupedCoefficientCoverMetricSummary


def audio_chirplet_positions_by_packed_ordinal(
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
    complete_layout: PackedBasisLayout,
) -> _CompactAudioTimeBins:
    """Discover the compact per-document bin ranges in bounded row covers."""

    rows = complete_layout.rows
    document_count = functional.sample_counts.shape[0]
    integer_range = torch.iinfo(torch.int64)
    minimum_by_document = torch.full(
        (document_count,),
        integer_range.max,
        dtype=torch.int64,
        device=rows.addresses.device,
    )
    maximum_by_document = torch.full(
        (document_count,),
        integer_range.min,
        dtype=torch.int64,
        device=rows.addresses.device,
    )
    for begin in range(
        0,
        rows.addresses.shape[0],
        _AUDIO_METRIC_REDUCTION_CHUNK_ROWS,
    ):
        length = min(
            _AUDIO_METRIC_REDUCTION_CHUNK_ROWS,
            rows.addresses.shape[0] - begin,
        )
        row_slice = slice(begin, begin + length)
        document_ids = rows.document_ids[row_slice]
        time_bins = _presentation_time_bins(
            functional,
            window_positions_by_ordinal,
            document_ids,
            rows.addresses[row_slice],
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
        device=rows.addresses.device,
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


def allocate_audio_chirplet_time_metric_accumulator(
    functional: RecoveredAudioChirpletFunctional,
    complete_layout: PackedBasisLayout,
) -> AudioChirpletTimeMetricAccumulator:
    """Allocate one compact time-bin reduction before decoder span folding."""

    window_positions_by_ordinal = audio_chirplet_positions_by_packed_ordinal(
        functional.window_document_offsets,
        functional.window_family_ordinals,
    )
    compact = _compact_audio_time_bins(
        functional,
        window_positions_by_ordinal,
        complete_layout,
    )
    group_count = compact.document_ids.shape[0]
    return AudioChirpletTimeMetricAccumulator(
        window_positions_by_ordinal=window_positions_by_ordinal,
        compact=compact,
        metric=allocate_grouped_coefficient_cover_metric_accumulator(
            complete_layout.rows.addresses,
            group_count,
        ),
    )


def accumulate_audio_chirplet_time_metric_cover_(
    accumulator: AudioChirpletTimeMetricAccumulator,
    functional: RecoveredAudioChirpletFunctional,
    cover: BasisCoefficientMetricCover,
) -> None:
    """Fold one shared bounded coefficient cover into audio time metrics."""

    rows = cover.layout.rows
    document_ids = rows.document_ids
    groups = _time_bin_groups(
        accumulator.compact,
        document_ids,
        _presentation_time_bins(
            functional,
            accumulator.window_positions_by_ordinal,
            document_ids,
            rows.addresses,
        ),
    )
    accumulate_grouped_coefficient_cover_metric_(
        accumulator.metric,
        cover,
        groups,
    )


def merge_audio_chirplet_time_metric_accumulator_(
    destination: AudioChirpletTimeMetricAccumulator,
    source: AudioChirpletTimeMetricAccumulator,
) -> None:
    """Merge disjoint cover states without reconstructing their row inputs."""

    merge_grouped_coefficient_cover_metric_accumulator_(
        destination.metric,
        source.metric,
    )


def finalize_audio_chirplet_time_metric_accumulator(
    accumulator: AudioChirpletTimeMetricAccumulator,
) -> AudioChirpletTimeMetricSummary:
    """Finalize decoder-present value metrics after all row covers."""

    metric = finalize_grouped_coefficient_cover_metric_accumulator(
        accumulator.metric
    )
    compact = accumulator.compact
    group_positions = metric.group_positions
    coordinates = torch.stack(
        (
            compact.document_ids.index_select(0, group_positions),
            compact.time_bins.index_select(0, group_positions),
        ),
        dim=1,
    )
    return AudioChirpletTimeMetricSummary(
        coordinates=coordinates,
        metric=metric,
    )


def normalized_audio_chirplet_metric_coordinates(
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
    source: AudioChirpletRateAuthoritySelection,
    functional: RecoveredAudioChirpletFunctional,
    conditioning_energy: torch.Tensor,
    summary: TaskBasisCoefficientMetricSummary,
    time_summary: AudioChirpletTimeMetricSummary,
) -> TaskMetricRelation:
    """Measure support, values, and rate in the declared chirplet frame."""

    frame_coordinates = time_summary.coordinates
    frame_columns = torch.stack(time_summary.metric[1:], dim=1)
    schedule = source.source_schedule
    population = source.population.media
    primary = summary.primary
    component_documents = summary.histogram_document_ids
    channels = torch.div(
        summary.histogram_scalar_lanes,
        2,
        rounding_mode="floor",
    )
    complex_parts = torch.remainder(summary.histogram_scalar_lanes, 2)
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
    sample_ids = schedule.sample_ids.to(device=frame_coordinates.device)
    frame_sample_ids = sample_ids[frame_coordinates[:, 0]]
    component_sample_ids = sample_ids[component_documents]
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
                        sample_ids,
                        schedule.duration_indices.to(device=sample_ids.device),
                        population.artifact_ids.index_select(
                            0,
                            schedule.media_indices,
                        ).to(device=sample_ids.device),
                        schedule.media_start_samples.to(device=sample_ids.device),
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
                    "decoder_present_coefficient_mse",
                    "decoder_present_coefficient_histogram_kl",
                    "decoder_present_coefficient_error_energy",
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
                metric_columns=summary.histogram_kl[:, None],
            ),
            TaskMetricTable(
                name="coefficient_error_covariance",
                axis_names=("source_identity",),
                axis_coordinates=sample_ids[:, None],
                metric_names=summary.covariance_metric_names,
                metric_columns=summary.covariance,
            ),
        ),
    )


__all__ = [
    "AudioChirpletTimeMetricAccumulator",
    "AudioChirpletTimeMetricSummary",
    "accumulate_audio_chirplet_time_metric_cover_",
    "audio_chirplet_positions_by_packed_ordinal",
    "allocate_audio_chirplet_time_metric_accumulator",
    "finalize_audio_chirplet_time_metric_accumulator",
    "measure_audio_chirplet_relation",
    "merge_audio_chirplet_time_metric_accumulator_",
    "normalized_audio_chirplet_metric_coordinates",
]
