"""Shared bounded display geometry for device-resident image relations."""

from __future__ import annotations

import torch


def device_display_sizes(
    image_sizes: torch.Tensor,
    side: int,
) -> torch.Tensor:
    """Map native image extents to the sparse-view display rectangle."""

    longest = image_sizes.amax(dim=1).clamp_min(1)
    scaled = torch.div(
        image_sizes * side + longest[:, None] // 2,
        longest[:, None],
        rounding_mode="floor",
    ).clamp_min(1)
    return torch.where(
        longest[:, None] > side,
        scaled,
        image_sizes,
    ).clamp_max(side)


def device_image_validity(
    image_sizes: torch.Tensor,
    side: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the exact display rectangle and its per-document area."""

    display_sizes = device_display_sizes(image_sizes, side)
    rows = torch.arange(side, device=image_sizes.device)
    columns = torch.arange(side, device=image_sizes.device)
    valid = (
        rows[None, :, None] < display_sizes[:, 0, None, None]
    ) & (
        columns[None, None, :] < display_sizes[:, 1, None, None]
    )
    return valid, display_sizes.prod(dim=1)


__all__ = ["device_display_sizes", "device_image_validity"]
