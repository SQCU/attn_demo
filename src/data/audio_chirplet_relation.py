"""Invariant coefficient-space measurement for audio chirplet documents."""

from typing import NamedTuple

import torch

from .audio_chirplet_types import (
    AudioChirpletAnalysisEvidence,
    CHIRP_RATE_ADDRESS_COLUMN,
    SIGNED_FREQUENCY_ADDRESS_COLUMN,
    WINDOW_FAMILY_ADDRESS_COLUMN,
    WINDOW_ORDINAL_ADDRESS_COLUMN,
)
from .header import (
    BasisCoefficientUnion,
    PackedBasisLayout,
    PackedBasisRows,
    SelectedTaskBasisDocuments,
    TaskMetricRelation,
    TaskMetricTable,
    accumulate_normalized_group_histogram_counts_,
    allocate_normalized_group_histogram_counts,
    basis_complete_row_storage_positions,
    basis_coefficient_document_metrics,
    basis_coefficient_union,
    basis_coefficient_union_population_sigmas,
    basis_scalar_histogram_kl,
    coefficient_population_sigmas,
    finalize_normalized_group_histogram_kl,
    sum_by,
)


_AUDIO_METRIC_REDUCTION_CHUNK_ROWS = 65536
_AUDIO_PRESENTATION_BINS_PER_SECOND = 24


class _AudioPresentationOperands(NamedTuple):
    window_lengths: torch.Tensor
    hop_lengths: torch.Tensor
    window_start_samples: torch.Tensor
    chirp_rates_hz_per_second: torch.Tensor


class _CompactAudioTimeBins(NamedTuple):
    minimum_by_document: torch.Tensor
    group_offsets: torch.Tensor
    document_ids: torch.Tensor
    time_bins: torch.Tensor


class _WeightedCoordinateMoments(NamedTuple):
    weight: torch.Tensor
    mean: torch.Tensor
    centered_products: torch.Tensor


def _document_columns(
    source: AudioChirpletAnalysisEvidence,
    target: SelectedTaskBasisDocuments,
    task_union: BasisCoefficientUnion,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    conditioning_error: torch.Tensor,
    complete_layout: PackedBasisLayout,
) -> tuple[tuple[str, ...], torch.Tensor]:
    document_count = source.sample_counts.shape[0]
    total_error = sum_by(
        task_union.squared_error,
        task_union.document_ids,
        document_count,
    )
    task_population_sigmas = basis_coefficient_union_population_sigmas(
        task_union,
        complete_layout,
    )
    population_normalized_total_error = sum_by(
        task_union.squared_error / task_population_sigmas.square(),
        task_union.document_ids,
        document_count,
    )
    retained_rows = torch.bincount(
        conditioning_rows.document_ids,
        minlength=document_count,
    )
    retained_scalars = sum_by(
        conditioning_rows.valid_counts,
        conditioning_rows.document_ids,
        document_count,
    )
    complete_scalar_count = (
        target.complete.coefficient_counts * source.channel_counts * 2
    )
    rejected_error = (
        target.complete.coefficient_energy - conditioning_energy
    )
    names, columns, autoencoding_error = basis_coefficient_document_metrics(
        task_union,
        document_count=document_count,
        complete_coefficient_rows=target.complete.coefficient_counts,
        complete_scalar_counts=complete_scalar_count,
        retained_coefficient_rows=retained_rows,
        retained_scalar_counts=retained_scalars,
        conditioning_reconstruction_squared_error=conditioning_error,
        selection_rejection_squared_error=rejected_error,
        total_squared_error=total_error,
        population_normalized_total_squared_error=(
            population_normalized_total_error
        ),
    )
    duration_seconds = source.sample_counts / source.sample_rate
    extra = torch.stack(
        (
            autoencoding_error
            / conditioning_energy.clamp_min(
                torch.finfo(torch.float32).tiny
            ),
            retained_rows / duration_seconds,
            retained_scalars / duration_seconds,
        ),
        dim=1,
    )
    return (
        names
        + (
            "conditioning_reconstruction_relative_squared_error",
            "conditioning_coefficient_rows_per_second",
            "conditioning_coefficient_scalars_per_second",
        ),
        torch.cat((columns, extra), dim=1),
    )


def _audio_presentation_operands(
    target: AudioChirpletAnalysisEvidence,
    device: torch.device,
) -> _AudioPresentationOperands:
    return _AudioPresentationOperands(
        window_lengths=torch.tensor(
            target.window_lengths,
            dtype=torch.int64,
            device=device,
        ),
        hop_lengths=torch.tensor(
            target.hop_lengths,
            dtype=torch.int64,
            device=device,
        ),
        window_start_samples=torch.tensor(
            target.window_start_samples,
            dtype=torch.int64,
            device=device,
        ),
        chirp_rates_hz_per_second=torch.tensor(
            target.chirp_rates_hz_per_second,
            dtype=torch.float64,
            device=device,
        ),
    )


def _presentation_time_samples(
    operands: _AudioPresentationOperands,
    addresses: torch.Tensor,
) -> torch.Tensor:
    window_families = addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN]
    window_lengths = operands.window_lengths.index_select(0, window_families)
    hop_lengths = operands.hop_lengths.index_select(0, window_families)
    window_starts = operands.window_start_samples.index_select(
        0,
        window_families,
    )
    return (
        window_starts
        + addresses[:, WINDOW_ORDINAL_ADDRESS_COLUMN] * hop_lengths
        + torch.div(window_lengths, 2, rounding_mode="floor")
    )


def _presentation_time_bins(
    target: AudioChirpletAnalysisEvidence,
    operands: _AudioPresentationOperands,
    addresses: torch.Tensor,
) -> torch.Tensor:
    return torch.div(
        _presentation_time_samples(operands, addresses)
        * _AUDIO_PRESENTATION_BINS_PER_SECOND,
        target.sample_rate,
        rounding_mode="floor",
    )


def _compact_audio_time_bins(
    target: AudioChirpletAnalysisEvidence,
    union: BasisCoefficientUnion,
    operands: _AudioPresentationOperands,
) -> _CompactAudioTimeBins:
    """Discover the compact per-document bin ranges in bounded row covers."""

    document_count = target.sample_counts.shape[0]
    integer_range = torch.iinfo(torch.int64)
    minimum_by_document = torch.full(
        (document_count,),
        integer_range.max,
        dtype=torch.int64,
        device=union.addresses.device,
    )
    maximum_by_document = torch.full(
        (document_count,),
        integer_range.min,
        dtype=torch.int64,
        device=union.addresses.device,
    )
    for begin in range(
        0,
        union.addresses.shape[0],
        _AUDIO_METRIC_REDUCTION_CHUNK_ROWS,
    ):
        length = min(
            _AUDIO_METRIC_REDUCTION_CHUNK_ROWS,
            union.addresses.shape[0] - begin,
        )
        row_slice = slice(begin, begin + length)
        document_ids = union.document_ids[row_slice]
        time_bins = _presentation_time_bins(
            target,
            operands,
            union.addresses[row_slice],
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
    group_offsets = torch.cat(
        (group_counts.new_zeros(1), group_counts.cumsum(0))
    )
    document_ids = torch.repeat_interleave(
        torch.arange(
            document_count,
            dtype=torch.int64,
            device=union.addresses.device,
        ),
        group_counts,
    )
    group_positions = torch.arange(
        document_ids.shape[0],
        dtype=torch.int64,
        device=union.addresses.device,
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
    target: AudioChirpletAnalysisEvidence,
    union: BasisCoefficientUnion,
    complete_layout: PackedBasisLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    operands = _audio_presentation_operands(
        target,
        union.addresses.device,
    )
    compact = _compact_audio_time_bins(target, union, operands)
    group_count = compact.document_ids.shape[0]
    target_rows = torch.zeros(
        group_count,
        dtype=torch.int64,
        device=union.addresses.device,
    )
    reconstruction_rows = torch.zeros_like(target_rows)
    matched = torch.zeros_like(target_rows)
    scalar_count = torch.zeros_like(target_rows)
    error = torch.zeros(
        group_count,
        dtype=union.squared_error.dtype,
        device=union.squared_error.device,
    )
    histogram_counts = allocate_normalized_group_histogram_counts(
        union.target_values,
        group_count,
    )
    scalar_lanes = torch.arange(
        union.target_values.shape[1],
        dtype=torch.int64,
        device=union.target_values.device,
    )
    for begin in range(
        0,
        union.addresses.shape[0],
        _AUDIO_METRIC_REDUCTION_CHUNK_ROWS,
    ):
        length = min(
            _AUDIO_METRIC_REDUCTION_CHUNK_ROWS,
            union.addresses.shape[0] - begin,
        )
        row_slice = slice(begin, begin + length)
        document_ids = union.document_ids[row_slice]
        time_bins = _presentation_time_bins(
            target,
            operands,
            union.addresses[row_slice],
        )
        groups = _time_bin_groups(compact, document_ids, time_bins)
        target_present = union.target_present[row_slice].to(torch.int64)
        reconstruction_present = union.reconstruction_present[row_slice].to(
            torch.int64
        )
        target_rows.index_add_(0, groups, target_present)
        reconstruction_rows.index_add_(0, groups, reconstruction_present)
        matched.index_add_(
            0,
            groups,
            (
                union.target_present[row_slice]
                & union.reconstruction_present[row_slice]
            ).to(torch.int64),
        )
        scalar_count.index_add_(0, groups, union.scalar_counts[row_slice])
        error.index_add_(0, groups, union.squared_error[row_slice])

        live = (
            scalar_lanes[None, :]
            < union.scalar_counts[row_slice, None]
        )
        scalar_groups = groups[:, None].expand_as(live)[live]
        storage_positions = basis_complete_row_storage_positions(
            complete_layout,
            union.document_ids[row_slice],
            union.complete_row_positions[row_slice],
        )
        sigma_positions = (
            complete_layout.population_sigma_positions.index_select(
                0,
                storage_positions,
            )
        )
        normalization = coefficient_population_sigmas(
            complete_layout.population_sigma,
            sigma_positions,
            union.target_values[row_slice],
        )[:, None]
        accumulate_normalized_group_histogram_counts_(
            histogram_counts,
            union.target_values[row_slice][live],
            union.reconstruction_values[row_slice][live],
            scalar_groups,
            normalization.expand_as(live)[live],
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
    target: AudioChirpletAnalysisEvidence,
    scalar_capacity: int,
    union: BasisCoefficientUnion,
    complete_layout: PackedBasisLayout,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    document_ids, scalar_lanes, divergence = basis_scalar_histogram_kl(
        union,
        complete_layout,
        target.channel_counts * 2,
        scalar_capacity=scalar_capacity,
    )
    return (
        document_ids,
        torch.div(scalar_lanes, 2, rounding_mode="floor"),
        torch.remainder(scalar_lanes, 2),
        divergence,
    )


def _coordinate_error_covariance(
    target: AudioChirpletAnalysisEvidence,
    union: BasisCoefficientUnion,
) -> tuple[tuple[str, ...], torch.Tensor]:
    coordinate_names = (
        "window_family",
        "time",
        "signed_frequency",
        "chirp_rate",
    )
    coordinate_pairs = tuple(
        (left, right)
        for left in range(len(coordinate_names))
        for right in range(left, len(coordinate_names))
    )
    document_count = target.sample_counts.shape[0]
    coordinate_count = len(coordinate_names)
    operands = _audio_presentation_operands(
        target,
        union.addresses.device,
    )
    moments = _WeightedCoordinateMoments(
        weight=torch.zeros(
            document_count,
            dtype=torch.float64,
            device=union.squared_error.device,
        ),
        mean=torch.zeros(
            document_count,
            coordinate_count,
            dtype=torch.float64,
            device=union.squared_error.device,
        ),
        centered_products=torch.zeros(
            document_count,
            len(coordinate_pairs),
            dtype=torch.float64,
            device=union.squared_error.device,
        ),
    )
    for begin in range(
        0,
        union.addresses.shape[0],
        _AUDIO_METRIC_REDUCTION_CHUNK_ROWS,
    ):
        length = min(
            _AUDIO_METRIC_REDUCTION_CHUNK_ROWS,
            union.addresses.shape[0] - begin,
        )
        row_slice = slice(begin, begin + length)
        addresses = union.addresses[row_slice]
        document_ids = union.document_ids[row_slice]
        window_family = addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN]
        window_lengths = operands.window_lengths.index_select(
            0,
            window_family,
        ).to(torch.float64)
        coordinates = torch.stack(
            (
                window_family.to(torch.float64)
                / max(len(target.window_lengths) - 1, 1),
                _presentation_time_samples(operands, addresses).to(
                    torch.float64
                )
                / target.sample_counts.index_select(
                    0,
                    document_ids,
                ).clamp_min(1),
                addresses[:, SIGNED_FREQUENCY_ADDRESS_COLUMN].to(
                    torch.float64
                )
                / (0.5 * window_lengths),
                operands.chirp_rates_hz_per_second.index_select(
                    0,
                    addresses[:, CHIRP_RATE_ADDRESS_COLUMN],
                )
                / operands.chirp_rates_hz_per_second.abs().amax().clamp_min(
                    1.0
                ),
            ),
            dim=1,
        )
        weight = union.squared_error[row_slice].to(torch.float64)
        chunk_weight = torch.zeros_like(moments.weight).index_add(
            0,
            document_ids,
            weight,
        )
        chunk_mean = torch.zeros_like(moments.mean).index_add(
            0,
            document_ids,
            weight[:, None] * coordinates,
        ) / chunk_weight.clamp_min(torch.finfo(torch.float64).tiny)[:, None]
        centered = coordinates - chunk_mean.index_select(0, document_ids)
        chunk_centered_products = torch.stack(
            tuple(
                torch.zeros_like(chunk_weight).index_add(
                    0,
                    document_ids,
                    weight * centered[:, left] * centered[:, right],
                )
                for left, right in coordinate_pairs
            ),
            dim=1,
        )
        total_weight = moments.weight + chunk_weight
        delta = chunk_mean - moments.mean
        chunk_share = chunk_weight / total_weight.clamp_min(
            torch.finfo(torch.float64).tiny
        )
        merge_weight = (
            moments.weight
            * chunk_weight
            / total_weight.clamp_min(torch.finfo(torch.float64).tiny)
        )
        delta_products = torch.stack(
            tuple(
                delta[:, left] * delta[:, right]
                for left, right in coordinate_pairs
            ),
            dim=1,
        )
        moments = _WeightedCoordinateMoments(
            weight=total_weight,
            mean=moments.mean + delta * chunk_share[:, None],
            centered_products=(
                moments.centered_products
                + chunk_centered_products
                + merge_weight[:, None] * delta_products
            ),
        )
    return (
        tuple(
            f"coefficient_error_covariance_{coordinate_names[left]}_"
            f"{coordinate_names[right]}"
            for left, right in coordinate_pairs
        ),
        moments.centered_products
        / moments.weight.clamp_min(torch.finfo(torch.float32).tiny)[:, None],
    )


def measure_audio_chirplet_relation(
    source: AudioChirpletAnalysisEvidence,
    target: SelectedTaskBasisDocuments,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
) -> TaskMetricRelation:
    """Measure support, values, and rate in the declared chirplet frame."""

    scalar_capacity = target.complete.rows.values.shape[1]
    conditioning_union = basis_coefficient_union(
        conditioning_rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    conditioning_error = sum_by(
        conditioning_union.squared_error,
        conditioning_union.document_ids,
        source.sample_counts.shape[0],
    )
    del conditioning_union
    task_union = basis_coefficient_union(
        target.complete.rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    frame_coordinates, frame_columns = _frame_relation(
        source,
        task_union,
        complete_layout,
    )
    component_documents, channels, complex_parts, histogram_kl = (
        _component_histogram_relation(
            source,
            scalar_capacity,
            task_union,
            complete_layout,
        )
    )
    covariance_names, covariance = _coordinate_error_covariance(
        source,
        task_union,
    )
    document_names, document_columns = _document_columns(
        source,
        target,
        task_union,
        conditioning_rows,
        conditioning_energy,
        conditioning_error,
        complete_layout,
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
