"""Source-assigned frame round trip through canonical-dual synthesis."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .audio_chirplet_analysis import (
    _first_window_start,
    _packed_windows,
    _window_values,
    audio_chirplet_assigned_rate_indices,
    audio_chirplet_demodulations,
    audio_chirplet_rate_assignment_phases,
)
from .audio_chirplet_types import AudioChirpletConfig
from .audio_media import PackedAudioClips


class AudioChirpletFrameRoundTrip(NamedTuple):
    reconstruction: PackedAudioClips
    synthesis_amplitude_mse: torch.Tensor
    coefficient_mse: torch.Tensor
    coefficient_scalar_counts: torch.Tensor


def _scatter_complete_frame(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
) -> PackedAudioClips:
    output = torch.zeros_like(clips.values)
    denominator = torch.zeros(
        clips.values.shape[0],
        dtype=torch.float32,
        device=clips.values.device,
    )
    rate_count = len(config.chirp_rates_hz_per_second)
    assignment_phases = audio_chirplet_rate_assignment_phases(
        clips.sample_ids,
        rate_count,
    )
    configured_rates = torch.tensor(
        config.chirp_rates_hz_per_second,
        dtype=torch.float32,
        device=clips.values.device,
    )
    for window_family, (length, hop) in enumerate(
        zip(config.window_lengths, config.hop_lengths)
    ):
        first_window_start = _first_window_start(length, config.window_law)
        windows, documents, ordinals, _ = _packed_windows(
            clips,
            length=length,
            hop=hop,
            first_window_start=first_window_start,
        )
        window = _window_values(
            length,
            config.window_law,
            device=clips.values.device,
        )
        local_samples = (
            first_window_start
            + ordinals[:, None] * hop
            + torch.arange(length, device=clips.values.device)[None, :]
        )
        live = (local_samples >= 0) & (
            local_samples
            < clips.document_offsets.diff().index_select(0, documents)[:, None]
        )
        output_positions = (
            clips.document_offsets.index_select(0, documents)[:, None]
            + local_samples.clamp_min(0).minimum(
                clips.document_offsets.diff().index_select(
                    0,
                    documents,
                )[:, None]
                - 1,
            )
        )
        denominator.index_add_(
            0,
            output_positions[live],
            window.square()[None, :].expand_as(live)[live],
        )
        assigned_rate_indices = audio_chirplet_assigned_rate_indices(
            assignment_phases,
            documents,
            window_family,
            ordinals,
            rate_count,
        )
        demodulations = audio_chirplet_demodulations(
            length,
            configured_rates.index_select(0, assigned_rate_indices),
            clips.sample_rate,
            device=clips.values.device,
        )
        coefficients = torch.fft.fft(
            windows.to(torch.complex64)
            * window[None, :, None]
            * demodulations[:, :, None],
            dim=1,
            norm="ortho",
        )
        reconstructed = (
            torch.fft.ifft(coefficients, dim=1, norm="ortho")
            * demodulations.conj()[:, :, None]
            * window[None, :, None]
        ).real
        output.index_add_(0, output_positions[live], reconstructed[live])
    output = output / denominator[:, None]
    return PackedAudioClips(
        values=output,
        document_offsets=clips.document_offsets,
        channel_counts=clips.channel_counts,
        sample_rate=clips.sample_rate,
        sample_ids=clips.sample_ids,
        duration_indices=clips.duration_indices,
        media_indices=clips.media_indices,
        media_start_samples=clips.media_start_samples,
        artifact_ids=clips.artifact_ids,
    )


def _document_mse(
    values: torch.Tensor,
    document_offsets: torch.Tensor,
    channel_counts: torch.Tensor,
) -> torch.Tensor:
    counts = document_offsets.diff()
    documents = torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=values.device,
        ),
        counts,
    )
    sums = torch.zeros(
        counts.shape[0],
        dtype=torch.float32,
        device=values.device,
    ).index_add(
        0,
        documents,
        (
            values.square()
            * (
                torch.arange(values.shape[1], device=values.device)[None, :]
                < channel_counts.index_select(0, documents)[:, None]
            )
        ).sum(1),
    )
    return sums / (counts * channel_counts).to(torch.float32)


def complete_audio_chirplet_frame_roundtrip(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
) -> AudioChirpletFrameRoundTrip:
    """Analyze/synthesize the assigned lattice and remeasure its coefficients."""

    match (config.boundary_law, config.chirp_rate_assignment_law):
        case (
            "zero_extension_v1",
            "sample_identity_phase_window_round_robin_v1",
        ):
            pass
        case unsupported:
            raise TypeError(
                f"unsupported chirplet frame boundary {unsupported!r}"
            )

    reconstruction = _scatter_complete_frame(clips, config)
    document_count = clips.document_offsets.shape[0] - 1
    coefficient_error = torch.zeros(
        document_count,
        dtype=torch.float32,
        device=clips.values.device,
    )
    coefficient_scalar_counts = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=clips.values.device,
    )
    rate_count = len(config.chirp_rates_hz_per_second)
    assignment_phases = audio_chirplet_rate_assignment_phases(
        clips.sample_ids,
        rate_count,
    )
    configured_rates = torch.tensor(
        config.chirp_rates_hz_per_second,
        dtype=torch.float32,
        device=clips.values.device,
    )
    for window_family, (length, hop) in enumerate(
        zip(config.window_lengths, config.hop_lengths)
    ):
        first_window_start = _first_window_start(length, config.window_law)
        target_windows, documents, ordinals, window_counts = _packed_windows(
            clips,
            length=length,
            hop=hop,
            first_window_start=first_window_start,
        )
        reconstructed_windows, _, _, _ = _packed_windows(
            reconstruction,
            length=length,
            hop=hop,
            first_window_start=first_window_start,
        )
        live_channels = (
            torch.arange(clips.values.shape[1], device=clips.values.device)[
                None, None, :
            ]
            < clips.channel_counts.index_select(0, documents)[:, None, None]
        )
        window = _window_values(
            length,
            config.window_law,
            device=clips.values.device,
        )
        assigned_rate_indices = audio_chirplet_assigned_rate_indices(
            assignment_phases,
            documents,
            window_family,
            ordinals,
            rate_count,
        )
        demodulations = audio_chirplet_demodulations(
            length,
            configured_rates.index_select(0, assigned_rate_indices),
            clips.sample_rate,
            device=clips.values.device,
        )
        target_coefficients = torch.fft.fft(
            target_windows.to(torch.complex64)
            * window[None, :, None]
            * demodulations[:, :, None],
            dim=1,
            norm="ortho",
        )
        reconstructed_coefficients = torch.fft.fft(
            reconstructed_windows.to(torch.complex64)
            * window[None, :, None]
            * demodulations[:, :, None],
            dim=1,
            norm="ortho",
        )
        coefficient_error.index_add_(
            0,
            documents,
            (target_coefficients - reconstructed_coefficients)
            .abs()
            .square()
            .mul(live_channels)
            .sum((1, 2)),
        )
        coefficient_scalar_counts += (
            window_counts
            * length
            * clips.channel_counts
            * 2
        )
    return AudioChirpletFrameRoundTrip(
        reconstruction=reconstruction,
        synthesis_amplitude_mse=_document_mse(
            clips.values - reconstruction.values,
            clips.document_offsets,
            clips.channel_counts,
        ),
        coefficient_mse=(
            coefficient_error / coefficient_scalar_counts.to(torch.float32)
        ),
        coefficient_scalar_counts=coefficient_scalar_counts,
    )


__all__ = [
    "AudioChirpletFrameRoundTrip",
    "complete_audio_chirplet_frame_roundtrip",
]
