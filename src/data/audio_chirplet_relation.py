"""Invariant coefficient-space measurement for audio chirplet documents."""

from typing import NamedTuple

import torch

from .audio_chirplet_types import PackedAudioChirpletDocuments
from .basis_rows import PackedBasisRows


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


class AudioChirpletCoefficientUnion(NamedTuple):
    document_ids: torch.Tensor
    addresses: torch.Tensor
    target_values: torch.Tensor
    reconstruction_values: torch.Tensor
    scalar_counts: torch.Tensor
    target_present: torch.Tensor
    reconstruction_present: torch.Tensor
    squared_error: torch.Tensor


def _sum_by(values: torch.Tensor, groups: torch.Tensor, count: int) -> torch.Tensor:
    return values.new_zeros(count).index_add(0, groups, values)


def audio_chirplet_coefficient_union(
    target: PackedAudioChirpletDocuments,
    reconstruction: PackedBasisRows,
) -> AudioChirpletCoefficientUnion:
    scalar_capacity = target.channel_capacity * 2
    target_rows = target.rows
    relation = torch.cat(
        (
            torch.cat(
                (target_rows.document_ids[:, None], target_rows.addresses),
                dim=1,
            ),
            torch.cat(
                (reconstruction.document_ids[:, None], reconstruction.addresses),
                dim=1,
            ),
        )
    )
    coordinates, inverse = torch.unique(
        relation,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    union_count = coordinates.shape[0]
    target_positions = inverse[: target_rows.values.shape[0]]
    reconstruction_positions = inverse[target_rows.values.shape[0] :]
    target_values = target_rows.values.new_zeros(
        union_count,
        scalar_capacity,
    )
    target_values.index_copy_(
        0,
        target_positions,
        target_rows.values[:, :scalar_capacity],
    )
    reconstruction_values = reconstruction.values.new_zeros(
        union_count,
        scalar_capacity,
    )
    reconstruction_values.index_copy_(
        0,
        reconstruction_positions,
        reconstruction.values[:, :scalar_capacity],
    )
    target_present = torch.zeros(
        union_count,
        dtype=torch.bool,
        device=coordinates.device,
    )
    target_present[target_positions] = True
    reconstruction_present = torch.zeros_like(target_present)
    reconstruction_present[reconstruction_positions] = True
    target_counts = torch.zeros(
        union_count,
        dtype=torch.int64,
        device=coordinates.device,
    )
    target_counts.index_copy_(0, target_positions, target_rows.valid_counts)
    reconstruction_counts = torch.zeros_like(target_counts)
    reconstruction_counts.index_copy_(
        0,
        reconstruction_positions,
        reconstruction.valid_counts,
    )
    scalar_counts = torch.maximum(target_counts, reconstruction_counts)
    live = (
        torch.arange(scalar_capacity, device=target_values.device)[None, :]
        < scalar_counts[:, None]
    )
    return AudioChirpletCoefficientUnion(
        document_ids=coordinates[:, 0],
        addresses=coordinates[:, 1:],
        target_values=target_values,
        reconstruction_values=reconstruction_values,
        scalar_counts=scalar_counts,
        target_present=target_present,
        reconstruction_present=reconstruction_present,
        squared_error=(
            (target_values - reconstruction_values).square() * live
        ).sum(1),
    )


def _document_columns(
    target: PackedAudioChirpletDocuments,
    union: AudioChirpletCoefficientUnion,
) -> torch.Tensor:
    document_count = target.sample_counts.shape[0]
    target_present = union.target_present.to(torch.float32)
    reconstruction_present = union.reconstruction_present.to(torch.float32)
    matched = (union.target_present & union.reconstruction_present).to(
        torch.float32
    )
    target_rows = _sum_by(target_present, union.document_ids, document_count)
    reconstruction_rows = _sum_by(
        reconstruction_present,
        union.document_ids,
        document_count,
    )
    matched_rows = _sum_by(matched, union.document_ids, document_count)
    autoencoding_error = _sum_by(
        union.squared_error,
        union.document_ids,
        document_count,
    )
    selected_scalar_count = _sum_by(
        union.scalar_counts.to(torch.float32),
        union.document_ids,
        document_count,
    )
    support_recall = torch.where(
        target_rows > 0,
        matched_rows / target_rows.clamp_min(1.0),
        reconstruction_rows.eq(0).to(torch.float32),
    )
    support_precision = torch.where(
        reconstruction_rows > 0,
        matched_rows / reconstruction_rows.clamp_min(1.0),
        target_rows.eq(0).to(torch.float32),
    )
    complete_scalar_count = (
        target.complete_coefficient_counts
        * target.channel_counts
        * 2
    ).to(torch.float32)
    rejected_error = (
        target.complete_coefficient_energy - target.retained_coefficient_energy
    )
    duration_seconds = target.sample_counts / target.sample_rate
    return torch.stack(
        (
            target.complete_coefficient_counts.to(torch.float32),
            target_rows,
            reconstruction_rows,
            matched_rows,
            _sum_by(
                (union.target_present & ~union.reconstruction_present).to(
                    torch.float32
                ),
                union.document_ids,
                document_count,
            ),
            _sum_by(
                (~union.target_present & union.reconstruction_present).to(
                    torch.float32
                ),
                union.document_ids,
                document_count,
            ),
            support_recall,
            support_precision,
            rejected_error / complete_scalar_count,
            autoencoding_error / selected_scalar_count.clamp_min(1.0),
            (rejected_error + autoencoding_error) / complete_scalar_count,
            torch.zeros_like(autoencoding_error),
            autoencoding_error
            / target.retained_coefficient_energy.clamp_min(
                torch.finfo(torch.float32).tiny
            ),
            target_rows / duration_seconds,
            selected_scalar_count / duration_seconds,
        ),
        dim=1,
    )


def _frame_relation(
    target: PackedAudioChirpletDocuments,
    union: AudioChirpletCoefficientUnion,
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
    target_rows = _sum_by(target_present, groups, count)
    reconstruction_rows = _sum_by(reconstruction_present, groups, count)
    matched = _sum_by(
        (union.target_present & union.reconstruction_present).to(torch.float32),
        groups,
        count,
    )
    scalar_count = _sum_by(
        union.scalar_counts.to(torch.float32),
        groups,
        count,
    )
    error = _sum_by(union.squared_error, groups, count)
    scalar_capacity = target.channel_capacity * 2
    lanes = torch.arange(scalar_capacity, device=union.target_values.device)
    live = lanes[None, :] < union.scalar_counts[:, None]
    scalar_groups = groups[:, None].expand_as(live)[live]
    scalar_documents = union.document_ids[:, None].expand_as(live)[live]
    normalization = target.coefficient_rms.index_select(0, scalar_documents)
    target_values = union.target_values[:, :scalar_capacity][live] / normalization
    reconstruction_values = (
        union.reconstruction_values[:, :scalar_capacity][live] / normalization
    )
    bin_count = 64
    target_bins = torch.floor(
        (target_values.clamp(-8.0, 8.0 - 1.0e-6) + 8.0)
        * (bin_count / 16.0)
    ).to(torch.int64)
    reconstruction_bins = torch.floor(
        (reconstruction_values.clamp(-8.0, 8.0 - 1.0e-6) + 8.0)
        * (bin_count / 16.0)
    ).to(torch.int64)
    target_histogram = torch.bincount(
        scalar_groups * bin_count + target_bins,
        minlength=count * bin_count,
    ).view(count, bin_count).to(torch.float32)
    reconstruction_histogram = torch.bincount(
        scalar_groups * bin_count + reconstruction_bins,
        minlength=count * bin_count,
    ).view(count, bin_count).to(torch.float32)
    target_probability = (target_histogram + 1.0e-6) / (
        target_histogram.sum(1, keepdim=True) + bin_count * 1.0e-6
    )
    reconstruction_probability = (reconstruction_histogram + 1.0e-6) / (
        reconstruction_histogram.sum(1, keepdim=True) + bin_count * 1.0e-6
    )
    histogram_kl = (
        target_probability
        * torch.log(target_probability / reconstruction_probability)
    ).sum(1)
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
    union: AudioChirpletCoefficientUnion,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bin_count = 64
    channel_capacity = target.channel_capacity
    scalar_capacity = channel_capacity * 2
    lanes = torch.arange(scalar_capacity, device=union.target_values.device)
    live = lanes[None, :] < union.scalar_counts[:, None]
    documents = union.document_ids[:, None].expand_as(live)[live]
    scalar_lanes = lanes[None, :].expand_as(live)[live]
    component_groups = documents * scalar_capacity + scalar_lanes
    scale = target.coefficient_rms.index_select(0, documents)
    target_values = union.target_values[:, :scalar_capacity][live] / scale
    reconstructed_values = (
        union.reconstruction_values[:, :scalar_capacity][live] / scale
    )
    target_bins = torch.floor(
        (target_values.clamp(-8.0, 8.0 - 1.0e-6) + 8.0)
        * (bin_count / 16.0)
    ).to(torch.int64)
    reconstruction_bins = torch.floor(
        (reconstructed_values.clamp(-8.0, 8.0 - 1.0e-6) + 8.0)
        * (bin_count / 16.0)
    ).to(torch.int64)
    group_count = target.sample_counts.shape[0] * scalar_capacity
    target_hist = torch.bincount(
        component_groups * bin_count + target_bins,
        minlength=group_count * bin_count,
    ).view(group_count, bin_count).to(torch.float32)
    reconstruction_hist = torch.bincount(
        component_groups * bin_count + reconstruction_bins,
        minlength=group_count * bin_count,
    ).view(group_count, bin_count).to(torch.float32)
    target_probability = (target_hist + 1.0e-6) / (
        target_hist.sum(1, keepdim=True) + bin_count * 1.0e-6
    )
    reconstruction_probability = (reconstruction_hist + 1.0e-6) / (
        reconstruction_hist.sum(1, keepdim=True) + bin_count * 1.0e-6
    )
    divergence = (
        target_probability
        * torch.log(target_probability / reconstruction_probability)
    ).sum(1)
    component_ids = torch.arange(group_count, device=union.target_values.device)
    document_ids = torch.div(component_ids, scalar_capacity, rounding_mode="floor")
    scalar_lanes = torch.remainder(component_ids, scalar_capacity)
    active = torch.div(scalar_lanes, 2, rounding_mode="floor") < target.channel_counts[
        document_ids
    ]
    return (
        document_ids[active],
        torch.div(scalar_lanes[active], 2, rounding_mode="floor"),
        torch.remainder(scalar_lanes[active], 2),
        divergence[active],
    )


def _coordinate_error_covariance(
    target: PackedAudioChirpletDocuments,
    union: AudioChirpletCoefficientUnion,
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
    document_count = target.sample_counts.shape[0]
    weight = union.squared_error
    weight_sum = _sum_by(weight, union.document_ids, document_count).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    means = torch.stack(
        tuple(
            _sum_by(
                weight * coordinates[:, axis],
                union.document_ids,
                document_count,
            )
            / weight_sum
            for axis in range(4)
        ),
        dim=1,
    )
    centered = coordinates - means.index_select(0, union.document_ids)
    pairs = tuple((left, right) for left in range(4) for right in range(left, 4))
    names = tuple(
        f"coefficient_error_covariance_{left}_{right}"
        for left, right in (
            ("scale", "scale"),
            ("scale", "time"),
            ("scale", "frequency"),
            ("scale", "chirp_rate"),
            ("time", "time"),
            ("time", "frequency"),
            ("time", "chirp_rate"),
            ("frequency", "frequency"),
            ("frequency", "chirp_rate"),
            ("chirp_rate", "chirp_rate"),
        )
    )
    columns = torch.stack(
        tuple(
            _sum_by(
                weight * centered[:, left] * centered[:, right],
                union.document_ids,
                document_count,
            )
            / weight_sum
            for left, right in pairs
        ),
        dim=1,
    )
    return names, columns


def measure_audio_chirplet_relation(
    target: PackedAudioChirpletDocuments,
    reconstruction: PackedBasisRows,
) -> AudioChirpletMeasurementRelation:
    """Measure support and values in the declared chirplet coordinate frame."""

    union = audio_chirplet_coefficient_union(target, reconstruction)
    frame_coordinates, frame_columns = _frame_relation(target, union)
    component_documents, channels, complex_parts, histogram_kl = (
        _component_histogram_relation(target, union)
    )
    covariance_names, covariance = _coordinate_error_covariance(target, union)
    return AudioChirpletMeasurementRelation(
        sample_ids=target.sample_ids,
        document_metric_names=(
            "complete_coefficient_rows",
            "retained_coefficient_rows",
            "reconstruction_coefficient_rows",
            "matched_coefficient_rows",
            "missed_coefficient_rows",
            "invented_coefficient_rows",
            "support_recall",
            "support_precision",
            "policy_rejection_coefficient_mse",
            "autoencoding_coefficient_mse",
            "total_coefficient_mse",
            "policy_autoencoding_error_cross_term",
            "autoencoding_relative_squared_error",
            "retained_coefficient_rows_per_second",
            "retained_coefficient_scalars_per_second",
        ),
        document_metric_columns=_document_columns(target, union),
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
    "AudioChirpletCoefficientUnion",
    "AudioChirpletMeasurementRelation",
    "audio_chirplet_coefficient_union",
    "measure_audio_chirplet_relation",
]
