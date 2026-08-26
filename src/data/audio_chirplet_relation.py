"""Invariant coefficient-space measurement for audio chirplet documents."""

from typing import NamedTuple

import torch

from .audio_chirplet_types import PackedAudioChirpletDocuments
from .basis_rows import PackedBasisRows
from .task_metric_relation import (
    BasisCoefficientUnion,
    basis_coefficient_document_metrics,
    basis_coefficient_union,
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
    union_addresses: torch.Tensor
    union_target_present: torch.Tensor
    union_reconstruction_present: torch.Tensor
    union_squared_error: torch.Tensor


def audio_chirplet_coefficient_union(
    target: PackedAudioChirpletDocuments,
    reconstruction: PackedBasisRows,
) -> BasisCoefficientUnion:
    scalar_capacity = target.channel_capacity * 2
    return basis_coefficient_union(
        target.rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )


def _document_columns(
    target: PackedAudioChirpletDocuments,
    union: BasisCoefficientUnion,
    complete_reference_values: torch.Tensor,
) -> tuple[tuple[str, ...], torch.Tensor]:
    document_count = target.sample_counts.shape[0]
    complete_scalar_count = (
        target.complete_coefficient_counts
        * target.channel_counts
        * 2
    ).to(torch.float32)
    rejected_error = (
        target.complete_coefficient_energy - target.retained_coefficient_energy
    )
    scalar_lanes = torch.arange(
        union.target_values.shape[1],
        device=union.target_values.device,
    )[None, :]
    live = scalar_lanes < union.scalar_counts[:, None]
    reconstruction_values = torch.where(
        live,
        union.reconstruction_values,
        torch.zeros_like(union.reconstruction_values),
    )
    complete_reference_values = torch.where(
        live,
        complete_reference_values,
        torch.zeros_like(complete_reference_values),
    )
    total_error = target.complete_coefficient_energy + sum_by(
        (
            reconstruction_values.square()
            - 2.0 * complete_reference_values * reconstruction_values
        ).sum(1),
        union.document_ids,
        document_count,
    )
    names, columns, autoencoding_error = basis_coefficient_document_metrics(
        union,
        document_count=document_count,
        complete_coefficient_rows=target.complete_coefficient_counts,
        complete_scalar_counts=complete_scalar_count,
        policy_rejection_squared_error=rejected_error,
        total_squared_error=total_error,
    )
    duration_seconds = target.sample_counts / target.sample_rate
    target_rows = sum_by(
        union.target_present.to(torch.float32),
        union.document_ids,
        document_count,
    )
    selected_scalar_count = sum_by(
        union.scalar_counts.to(torch.float32),
        union.document_ids,
        document_count,
    )
    extra = torch.stack(
        (
            autoencoding_error
            / target.retained_coefficient_energy.clamp_min(
                torch.finfo(torch.float32).tiny
            ),
            target_rows / duration_seconds,
            selected_scalar_count / duration_seconds,
        ),
        dim=1,
    )
    return (
        names
        + (
            "autoencoding_relative_squared_error",
            "retained_coefficient_rows_per_second",
            "retained_coefficient_scalars_per_second",
        ),
        torch.cat((columns, extra), dim=1),
    )


def _frame_relation(
    target: PackedAudioChirpletDocuments,
    union: BasisCoefficientUnion,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale = union.addresses[:, 0]
    hop_lengths = torch.tensor(
        target.hop_lengths,
        dtype=torch.int64,
        device=union.addresses.device,
    )
    time_bins = torch.div(
        union.addresses[:, 1] * hop_lengths[scale] * 24,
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
    scalar_count = sum_by(
        union.scalar_counts.to(torch.float32),
        groups,
        count,
    )
    error = sum_by(union.squared_error, groups, count)
    scalar_capacity = target.channel_capacity * 2
    lanes = torch.arange(scalar_capacity, device=union.target_values.device)
    live = lanes[None, :] < union.scalar_counts[:, None]
    scalar_groups = groups[:, None].expand_as(live)[live]
    scalar_documents = union.document_ids[:, None].expand_as(live)[live]
    normalization = target.coefficient_rms.index_select(0, scalar_documents)
    histogram_kl = normalized_group_histogram_kl(
        union.target_values[:, :scalar_capacity][live],
        union.reconstruction_values[:, :scalar_capacity][live],
        scalar_groups,
        normalization,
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    channel_capacity = target.channel_capacity
    scalar_capacity = channel_capacity * 2
    document_ids, scalar_lanes, divergence = basis_scalar_histogram_kl(
        union,
        target.coefficient_rms,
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
    scale = union.addresses[:, 0]
    window_lengths = torch.tensor(
        target.window_lengths,
        dtype=torch.float32,
        device=union.addresses.device,
    )
    hop_lengths = torch.tensor(
        target.hop_lengths,
        dtype=torch.float32,
        device=union.addresses.device,
    )
    chirp_rates = torch.tensor(
        target.chirp_rates_hz_per_second,
        dtype=torch.float32,
        device=union.addresses.device,
    )
    coordinates = torch.stack(
        (
            scale.to(torch.float32) / max(len(target.window_lengths) - 1, 1),
            (
                union.addresses[:, 1].to(torch.float32) * hop_lengths[scale]
                + 0.5 * window_lengths[scale]
            )
            / target.sample_counts[union.document_ids].to(torch.float32),
            union.addresses[:, 2].to(torch.float32)
            / (0.5 * window_lengths[scale]),
            chirp_rates[union.addresses[:, 3]]
            / chirp_rates.abs().amax().clamp_min(1.0),
        ),
        dim=1,
    )
    return basis_coordinate_error_covariance(
        union,
        coordinates,
        ("scale", "time", "frequency", "chirp_rate"),
        document_count=target.sample_counts.shape[0],
    )


def measure_audio_chirplet_relation(
    target: PackedAudioChirpletDocuments,
    reconstruction: PackedBasisRows,
    complete_reference_values: torch.Tensor,
) -> AudioChirpletMeasurementRelation:
    """Measure support and values in the declared chirplet coordinate frame."""

    union = audio_chirplet_coefficient_union(target, reconstruction)
    frame_coordinates, frame_columns = _frame_relation(target, union)
    component_documents, channels, complex_parts, histogram_kl = (
        _component_histogram_relation(target, union)
    )
    covariance_names, covariance = _coordinate_error_covariance(target, union)
    document_names, document_columns = _document_columns(
        target,
        union,
        complete_reference_values,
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
        union_document_ids=union.document_ids,
        union_addresses=union.addresses,
        union_target_present=union.target_present,
        union_reconstruction_present=union.reconstruction_present,
        union_squared_error=union.squared_error,
    )


__all__ = [
    "AudioChirpletMeasurementRelation",
    "audio_chirplet_coefficient_union",
    "measure_audio_chirplet_relation",
]
