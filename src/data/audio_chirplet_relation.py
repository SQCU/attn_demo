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
    return basis_coefficient_union(
        target.rows,
        reconstruction,
        scalar_capacity=target.channel_capacity,
    )


def _document_columns(
    target: PackedAudioChirpletDocuments,
    union: BasisCoefficientUnion,
    reconstruction: PackedBasisRows,
) -> tuple[tuple[str, ...], torch.Tensor]:
    document_count = target.sample_counts.shape[0]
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
    complete_scalar_count = (
        target.complete_coefficient_counts * target.channel_counts
    ).to(torch.float32)
    rejected_error = (
        target.complete_coefficient_energy - target.retained_coefficient_energy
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


def _presentation_time_samples(
    target: PackedAudioChirpletDocuments,
    addresses: torch.Tensor,
) -> torch.Tensor:
    depth = addresses[:, 1]
    detail_depth = (depth - 1).clamp_min(0)
    approximation_count = target.root_span_samples >> target.refinement_depth
    cell_counts = approximation_count * torch.bitwise_left_shift(
        torch.ones_like(detail_depth),
        detail_depth,
    )
    cell_width = torch.div(
        target.root_span_samples,
        cell_counts,
        rounding_mode="floor",
    )
    return (
        addresses[:, 0] * target.root_span_samples
        + addresses[:, 2] * cell_width
        + torch.div(cell_width, 2, rounding_mode="floor")
    )


def _frame_relation(
    target: PackedAudioChirpletDocuments,
    union: BasisCoefficientUnion,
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
    lanes = torch.arange(target.channel_capacity, device=union.target_values.device)
    live = lanes[None, :] < union.scalar_counts[:, None]
    scalar_groups = groups[:, None].expand_as(live)[live]
    scalar_documents = union.document_ids[:, None].expand_as(live)[live]
    histogram_kl = normalized_group_histogram_kl(
        union.target_values[:, : target.channel_capacity][live],
        union.reconstruction_values[:, : target.channel_capacity][live],
        scalar_groups,
        target.coefficient_rms.index_select(0, scalar_documents),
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


def _coordinate_error_covariance(
    target: PackedAudioChirpletDocuments,
    union: BasisCoefficientUnion,
) -> tuple[tuple[str, ...], torch.Tensor]:
    coordinates = torch.stack(
        (
            union.addresses[:, 0].to(torch.float32)
            / target.span_counts.index_select(0, union.document_ids).clamp_min(1),
            union.addresses[:, 1].to(torch.float32)
            / max(target.refinement_depth, 1),
            _presentation_time_samples(target, union.addresses).to(torch.float32)
            / target.sample_counts.index_select(0, union.document_ids).clamp_min(1),
            union.addresses[:, 3].to(torch.float32)
            / max(target.gauge_bin_count, 1),
        ),
        dim=1,
    )
    return basis_coordinate_error_covariance(
        union,
        coordinates,
        ("span", "refinement_depth", "time", "gauge"),
        document_count=target.sample_counts.shape[0],
    )


def measure_audio_chirplet_relation(
    target: PackedAudioChirpletDocuments,
    reconstruction: PackedBasisRows,
) -> AudioChirpletMeasurementRelation:
    """Measure support and values in the declared lifting coordinate frame."""

    union = audio_chirplet_coefficient_union(target, reconstruction)
    frame_coordinates, frame_columns = _frame_relation(target, union)
    component_documents, component_channels, histogram_kl = (
        basis_scalar_histogram_kl(
            union,
            target.coefficient_rms,
            target.channel_counts,
            scalar_capacity=target.channel_capacity,
        )
    )
    covariance_names, covariance = _coordinate_error_covariance(target, union)
    document_names, document_columns = _document_columns(
        target,
        union,
        reconstruction,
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
        component_channels=component_channels,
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
