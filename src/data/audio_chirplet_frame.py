"""Streaming complete-frame algebra for model-free chirplet evaluation."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .audio_chirplet_analysis import (
    _chirp_demodulation,
    _packed_windows,
    _window_values,
)
from .audio_chirplet_types import AudioChirpletConfig
from .audio_media import PackedAudioClips


class AudioChirpletFrameRoundTrip(NamedTuple):
    reconstruction: PackedAudioClips
    waveform_mse: torch.Tensor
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
    for length, hop in zip(config.window_lengths, config.hop_lengths):
        windows, documents, ordinals, _ = _packed_windows(
            clips,
            length=length,
            hop=hop,
        )
        window = _window_values(length, config.window_law, device=clips.values.device)
        local_samples = (
            ordinals[:, None] * hop
            + torch.arange(length, device=clips.values.device)[None, :]
        )
        live = local_samples < clips.document_offsets.diff()[documents, None]
        output_positions = (
            clips.document_offsets[documents, None]
            + local_samples.clamp_max(
                clips.document_offsets.diff()[documents, None] - 1
            )
        )
        denominator.index_add_(
            0,
            output_positions[live],
            window.square()[None, :].expand_as(live)[live] * rate_count,
        )
        for chirp_rate in config.chirp_rates_hz_per_second:
            demodulation = _chirp_demodulation(
                length,
                chirp_rate,
                clips.sample_rate,
                device=clips.values.device,
            )
            coefficients = torch.fft.fft(
                windows.to(torch.complex64)
                * window[None, :, None]
                * demodulation[None, :, None],
                dim=1,
                norm="ortho",
            )
            reconstructed = (
                torch.fft.ifft(coefficients, dim=1, norm="ortho")
                * demodulation.conj()[None, :, None]
                * window[None, :, None]
            ).real
            output.index_add_(0, output_positions[live], reconstructed[live])
    output /= denominator[:, None]
    return clips._replace(values=output)


def _document_mse(
    values: torch.Tensor,
    document_offsets: torch.Tensor,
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
    ).index_add(0, documents, values.square().sum(1))
    return sums / (counts * values.shape[1]).to(torch.float32)


def complete_audio_chirplet_frame_roundtrip(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
) -> AudioChirpletFrameRoundTrip:
    """Analyze/synthesize the complete lattice and remeasure its coefficients."""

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
    for length, hop in zip(config.window_lengths, config.hop_lengths):
        target_windows, documents, _, window_counts = _packed_windows(
            clips,
            length=length,
            hop=hop,
        )
        reconstructed_windows, _, _, _ = _packed_windows(
            reconstruction,
            length=length,
            hop=hop,
        )
        window = _window_values(length, config.window_law, device=clips.values.device)
        for chirp_rate in config.chirp_rates_hz_per_second:
            demodulation = _chirp_demodulation(
                length,
                chirp_rate,
                clips.sample_rate,
                device=clips.values.device,
            )
            target_coefficients = torch.fft.fft(
                target_windows.to(torch.complex64)
                * window[None, :, None]
                * demodulation[None, :, None],
                dim=1,
                norm="ortho",
            )
            reconstructed_coefficients = torch.fft.fft(
                reconstructed_windows.to(torch.complex64)
                * window[None, :, None]
                * demodulation[None, :, None],
                dim=1,
                norm="ortho",
            )
            coefficient_error.index_add_(
                0,
                documents,
                (target_coefficients - reconstructed_coefficients)
                .abs()
                .square()
                .sum((1, 2)),
            )
        coefficient_scalar_counts += (
            window_counts
            * length
            * clips.values.shape[1]
            * 2
            * len(config.chirp_rates_hz_per_second)
        )
    return AudioChirpletFrameRoundTrip(
        reconstruction=reconstruction,
        waveform_mse=_document_mse(
            clips.values - reconstruction.values,
            clips.document_offsets,
        ),
        coefficient_mse=coefficient_error
        / coefficient_scalar_counts.to(torch.float32),
        coefficient_scalar_counts=coefficient_scalar_counts,
    )


__all__ = [
    "AudioChirpletFrameRoundTrip",
    "complete_audio_chirplet_frame_roundtrip",
]
