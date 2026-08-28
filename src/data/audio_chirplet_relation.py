"""Invariant coefficient-space measurement for audio chirplet documents."""

from typing import NamedTuple

import torch

from .audio_chirplet_types import (
    CHIRP_RATE_ADDRESS_COLUMN,
    SIGNED_FREQUENCY_ADDRESS_COLUMN,
    WINDOW_FAMILY_ADDRESS_COLUMN,
    WINDOW_ORDINAL_ADDRESS_COLUMN,
    PackedAudioChirpletDocuments,
)
from .basis_rows import PackedBasisLayout, PackedBasisRows
from .task_metric_relation import (
    BasisCoefficientUnion,
    basis_coefficient_document_metrics,
    basis_coefficient_union,
    basis_coefficient_union_population_sigmas,
    basis_coordinate_error_covariance,
    basis_scalar_histogram_kl,
    normalized_group_histogram_kl,
    sum_by,
)


class AudioChirpletMeasurementRelation(NamedTuple):
    sample_ids: torch.Tensor
    document_metric_names: tuple[str, ...]
    document_metric_columns: torch.Tensor
    frame_document_ids: torch.Tensor
    frame_coordinates: torch.Tensor
    frame_metric_names: tuple[str, ...]
    frame_metric_columns: torch.Tensor
    component_document_ids: torch.Tensor
    component_channels: torch.Tensor
    component_complex_parts: torch.Tensor
    component_histogram_kl: torch.Tensor
    coordinate_covariance_names: tuple[str, ...]
    coordinate_error_covariance: torch.Tensor
    union_document_ids: torch.Tensor
    union_root_span_positions: torch.Tensor
    union_addresses: torch.Tensor
    union_target_present: torch.Tensor
    union_reconstruction_present: torch.Tensor
    union_squared_error: torch.Tensor


def audio_chirplet_coefficient_union(
    target: PackedAudioChirpletDocuments,
    conditioning_rows: PackedBasisRows,
    reconstruction: PackedBasisRows,
) -> BasisCoefficientUnion:
    return basis_coefficient_union(
        conditioning_rows,
        reconstruction,
        scalar_capacity=target.channel_capacity * 2,
    )


def _document_columns(
    target: PackedAudioChirpletDocuments,
    task_union: BasisCoefficientUnion,
    conditioning_union: BasisCoefficientUnion,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    complete_layout: PackedBasisLayout,
) -> tuple[tuple[str, ...], torch.Tensor]:
    document_count = target.sample_counts.shape[0]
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
    conditioning_error = sum_by(
        conditioning_union.squared_error,
        conditioning_union.document_ids,
        document_count,
    )
    retained_rows = torch.bincount(
        conditioning_rows.document_ids,
        minlength=document_count,
    )
    retained_scalars = sum_by(
        conditioning_rows.valid_counts.to(torch.float32),
        conditioning_rows.document_ids,
        document_count,
    )
    complete_scalar_count = (
        target.complete_coefficient_counts * target.channel_counts * 2
    ).to(torch.float32)
    rejected_error = (
        target.complete_coefficient_energy - conditioning_energy
    )
    names, columns, autoencoding_error = basis_coefficient_document_metrics(
        task_union,
        document_count=document_count,
        complete_coefficient_rows=target.complete_coefficient_counts,
        complete_scalar_counts=complete_scalar_count,
        retained_coefficient_rows=retained_rows,
        retained_scalar_counts=retained_scalars,
        conditioning_reconstruction_squared_error=conditioning_error,
        policy_rejection_squared_error=rejected_error,
        total_squared_error=total_error,
        population_normalized_total_squared_error=(
            population_normalized_total_error
        ),
    )
    duration_seconds = target.sample_counts / target.sample_rate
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


def _presentation_time_samples(
    target: PackedAudioChirpletDocuments,
    addresses: torch.Tensor,
) -> torch.Tensor:
    window_families = addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN]
    window_lengths = torch.tensor(
        target.window_lengths,
        dtype=torch.int64,
        device=addresses.device,
    ).index_select(0, window_families)
    hop_lengths = torch.tensor(
        target.hop_lengths,
        dtype=torch.int64,
        device=addresses.device,
    ).index_select(0, window_families)
    window_starts = torch.tensor(
        target.window_start_samples,
        dtype=torch.int64,
        device=addresses.device,
    ).index_select(0, window_families)
    return (
        window_starts
        + addresses[:, WINDOW_ORDINAL_ADDRESS_COLUMN] * hop_lengths
        + torch.div(window_lengths, 2, rounding_mode="floor")
    )


def _frame_relation(
    target: PackedAudioChirpletDocuments,
    union: BasisCoefficientUnion,
    complete_layout: PackedBasisLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    time_bins = torch.div(
        _presentation_time_samples(target, union.addresses) * 24,
        target.sample_rate,
        rounding_mode="floor",
    )
    relation = torch.stack((union.document_ids, time_bins), dim=1)
    coordinates, groups = torch.unique(
        relation,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    count = coordinates.shape[0]
    target_present = union.target_present.to(torch.float32)
    reconstruction_present = union.reconstruction_present.to(torch.float32)
    target_rows = sum_by(target_present, groups, count)
    reconstruction_rows = sum_by(reconstruction_present, groups, count)
    matched = sum_by(
        (union.target_present & union.reconstruction_present).to(torch.float32),
        groups,
        count,
    )
    scalar_count = sum_by(union.scalar_counts.to(torch.float32), groups, count)
    error = sum_by(union.squared_error, groups, count)
    scalar_capacity = target.channel_capacity * 2
    lanes = torch.arange(scalar_capacity, device=union.target_values.device)
    live = lanes[None, :] < union.scalar_counts[:, None]
    scalar_groups = groups[:, None].expand_as(live)[live]
    row_sigmas = basis_coefficient_union_population_sigmas(
        union,
        complete_layout,
    )
    histogram_kl = normalized_group_histogram_kl(
        union.target_values[:, :scalar_capacity][live],
        union.reconstruction_values[:, :scalar_capacity][live],
        scalar_groups,
        row_sigmas[:, None].expand_as(live)[live],
        group_count=count,
    )
    return coordinates, torch.stack(
        (
            error / scalar_count.clamp_min(1.0),
            histogram_kl,
            error,
            matched / target_rows.clamp_min(1.0),
            matched / reconstruction_rows.clamp_min(1.0),
            target_rows,
            reconstruction_rows,
        ),
        dim=1,
    )


def _component_histogram_relation(
    target: PackedAudioChirpletDocuments,
    union: BasisCoefficientUnion,
    complete_layout: PackedBasisLayout,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    scalar_capacity = target.channel_capacity * 2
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
    target: PackedAudioChirpletDocuments,
    union: BasisCoefficientUnion,
) -> tuple[tuple[str, ...], torch.Tensor]:
    window_family = union.addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN]
    window_lengths = torch.tensor(
        target.window_lengths,
        dtype=torch.float32,
        device=union.addresses.device,
    ).index_select(0, window_family)
    chirp_rates = torch.tensor(
        target.chirp_rates_hz_per_second,
        dtype=torch.float32,
        device=union.addresses.device,
    )
    coordinates = torch.stack(
        (
            window_family.to(torch.float32)
            / max(len(target.window_lengths) - 1, 1),
            _presentation_time_samples(target, union.addresses).to(torch.float32)
            / target.sample_counts.index_select(0, union.document_ids).clamp_min(1),
            union.addresses[:, SIGNED_FREQUENCY_ADDRESS_COLUMN].to(torch.float32)
            / (0.5 * window_lengths),
            chirp_rates.index_select(
                0,
                union.addresses[:, CHIRP_RATE_ADDRESS_COLUMN],
            )
            / chirp_rates.abs().amax().clamp_min(1.0),
        ),
        dim=1,
    )
    return basis_coordinate_error_covariance(
        union,
        coordinates,
        ("window_family", "time", "signed_frequency", "chirp_rate"),
        document_count=target.sample_counts.shape[0],
    )


def measure_audio_chirplet_relation(
    target: PackedAudioChirpletDocuments,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
) -> AudioChirpletMeasurementRelation:
    """Measure support, values, and rate in the declared chirplet frame."""

    conditioning_union = audio_chirplet_coefficient_union(
        target,
        conditioning_rows,
        reconstruction,
    )
    task_union = audio_chirplet_coefficient_union(
        target,
        target.complete_rows,
        reconstruction,
    )
    frame_coordinates, frame_columns = _frame_relation(
        target,
        task_union,
        complete_layout,
    )
    component_documents, channels, complex_parts, histogram_kl = (
        _component_histogram_relation(target, task_union, complete_layout)
    )
    covariance_names, covariance = _coordinate_error_covariance(
        target,
        task_union,
    )
    document_names, document_columns = _document_columns(
        target,
        task_union,
        conditioning_union,
        conditioning_rows,
        conditioning_energy,
        complete_layout,
    )
    return AudioChirpletMeasurementRelation(
        sample_ids=target.sample_ids,
        document_metric_names=document_names,
        document_metric_columns=document_columns,
        frame_document_ids=frame_coordinates[:, 0],
        frame_coordinates=frame_coordinates[:, 1:],
        frame_metric_names=(
            "autoencoding_coefficient_mse",
            "coefficient_histogram_kl",
            "coefficient_error_energy",
            "support_recall",
            "support_precision",
            "target_rows",
            "reconstruction_rows",
        ),
        frame_metric_columns=frame_columns,
        component_document_ids=component_documents,
        component_channels=channels,
        component_complex_parts=complex_parts,
        component_histogram_kl=histogram_kl,
        coordinate_covariance_names=covariance_names,
        coordinate_error_covariance=covariance,
        union_document_ids=task_union.document_ids,
        union_root_span_positions=task_union.root_span_positions,
        union_addresses=task_union.addresses,
        union_target_present=task_union.target_present,
        union_reconstruction_present=task_union.reconstruction_present,
        union_squared_error=task_union.squared_error,
    )


__all__ = [
    "AudioChirpletMeasurementRelation",
    "audio_chirplet_coefficient_union",
    "measure_audio_chirplet_relation",
]
