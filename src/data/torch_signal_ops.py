"""Torch-native signal operations shared by dataset preparation scripts."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.terminal_host import terminal_host_array


def gaussian_filter_1d(
    values: np.ndarray,
    *,
    sigma: float,
    axis: int = -1,
    truncate: float = 4.0,
) -> np.ndarray:
    """Smooth one array axis with a normalized Torch convolution."""

    source = torch.as_tensor(np.asarray(values), dtype=torch.float64)
    selected_axis = axis % source.ndim
    source = source.movedim(selected_axis, -1)
    length = source.shape[-1]
    radius = int(truncate * sigma + 0.5)
    coordinates = torch.arange(-radius, radius + 1, dtype=source.dtype)
    kernel = torch.exp(-0.5 * torch.square(coordinates / sigma))
    kernel = (kernel / kernel.sum()).view(1, 1, -1)
    rows = source.reshape(-1, 1, length)
    padding_mode = "reflect" if radius < length else "replicate"
    smoothed = F.conv1d(
        F.pad(rows, (radius, radius), mode=padding_mode),
        kernel,
    ).reshape(source.shape)
    return terminal_host_array(smoothed.movedim(-1, selected_axis)).astype(
        np.asarray(values).dtype,
        copy=False,
    )


def cosine_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Return one minus cosine similarity using Torch reductions."""

    left = torch.as_tensor(first, dtype=torch.float64).flatten()
    right = torch.as_tensor(second, dtype=torch.float64).flatten()
    denominator = left.norm() * right.norm()
    similarity = torch.where(
        denominator.gt(0.0),
        torch.dot(left, right) / denominator,
        torch.zeros((), dtype=left.dtype),
    )
    return float(1.0 - similarity)


def short_time_fourier_transform(
    values: np.ndarray,
    *,
    sample_rate: int,
    frame_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return frequency, time, and complex STFT arrays from ``torch.stft``."""

    source = torch.as_tensor(np.asarray(values), dtype=torch.float32)
    hop = frame_length // 2
    window = torch.hann_window(
        frame_length,
        periodic=True,
        dtype=source.dtype,
    )
    spectrum = torch.stft(
        source,
        n_fft=frame_length,
        hop_length=hop,
        win_length=frame_length,
        window=window,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    ) / window.sum()
    frequencies = torch.fft.rfftfreq(frame_length, d=1.0 / sample_rate)
    times = torch.arange(spectrum.shape[-1], dtype=torch.float32) * (
        hop / sample_rate
    )
    return (
        terminal_host_array(frequencies),
        terminal_host_array(times),
        terminal_host_array(spectrum),
    )


__all__ = [
    "cosine_distance",
    "gaussian_filter_1d",
    "short_time_fourier_transform",
]
