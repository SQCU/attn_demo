"""Declared slow-time chromatic pulse-echo presentation functional."""

from __future__ import annotations

import math

import torch


def chromatic_range_beam_projection(values: torch.Tensor) -> torch.Tensor:
    """Project `[slow, fast, elevation, azimuth, lane]` to chromatic frames."""

    spectrum = torch.fft.fftshift(
        torch.fft.fftn(
            values.to(torch.float32),
            dim=(1, 2, 3),
            norm="ortho",
        ),
        dim=(1, 2, 3),
    ).mean(-1)
    magnitude = spectrum.abs()
    selected_range = magnitude.argmax(1, keepdim=True)
    selected = spectrum.gather(1, selected_range).squeeze(1)
    selected_magnitude = selected.abs()
    phase = torch.angle(selected)
    return selected_magnitude[..., None] * torch.stack(
        (
            0.5 + 0.5 * torch.cos(phase),
            0.5 + 0.5 * torch.cos(phase - 2.0 * math.pi / 3.0),
            0.5 + 0.5 * torch.cos(phase + 2.0 * math.pi / 3.0),
        ),
        dim=-1,
    )


__all__ = ["chromatic_range_beam_projection"]
