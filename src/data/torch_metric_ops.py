"""Torch-native image statistics used by coefficient-data evaluation."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
import torch
import torch.nn.functional as F

from src.terminal_host import terminal_host_array


def _image_tensor(values: np.ndarray) -> tuple[torch.Tensor, bool]:
    tensor = torch.as_tensor(np.asarray(values), dtype=torch.float32)
    channel_last = tensor.ndim == 3
    if channel_last:
        tensor = tensor.permute(2, 0, 1)
    return tensor.unsqueeze(0), channel_last


def _image_array(values: torch.Tensor, channel_last: bool) -> np.ndarray:
    tensor = values.squeeze(0)
    if channel_last:
        tensor = tensor.permute(1, 2, 0)
    return terminal_host_array(tensor.contiguous())


def uniform_box_filter(
    values: np.ndarray,
    *,
    size: int | Sequence[int],
) -> np.ndarray:
    """Apply a reflected two-dimensional box filter with Torch pooling."""

    height_size, width_size = (
        (int(size), int(size))
        if isinstance(size, int)
        else (int(size[0]), int(size[1]))
    )
    tensor, channel_last = _image_tensor(values)
    height_left = (height_size - 1) // 2
    height_right = height_size - 1 - height_left
    width_left = (width_size - 1) // 2
    width_right = width_size - 1 - width_left
    padded = F.pad(
        tensor,
        (width_left, width_right, height_left, height_right),
        mode="reflect",
    )
    filtered = F.avg_pool2d(
        padded,
        kernel_size=(height_size, width_size),
        stride=1,
    )
    return _image_array(filtered, channel_last)


def grey_closing_filter(
    values: np.ndarray,
    *,
    size: int | Sequence[int],
) -> np.ndarray:
    """Apply reflected grayscale dilation followed by erosion in Torch."""

    height_size, width_size = (
        (int(size), int(size))
        if isinstance(size, int)
        else (int(size[0]), int(size[1]))
    )
    tensor, channel_last = _image_tensor(values)
    height_left = (height_size - 1) // 2
    height_right = height_size - 1 - height_left
    width_left = (width_size - 1) // 2
    width_right = width_size - 1 - width_left
    padding = (width_left, width_right, height_left, height_right)
    dilated = F.max_pool2d(
        F.pad(tensor, padding, mode="reflect"),
        kernel_size=(height_size, width_size),
        stride=1,
    )
    closed = -F.max_pool2d(
        F.pad(-dilated, padding, mode="reflect"),
        kernel_size=(height_size, width_size),
        stride=1,
    )
    return _image_array(closed, channel_last)


def _shift_coordinates(
    coordinates: torch.Tensor,
    row_offset: int,
    column_offset: int,
) -> torch.Tensor:
    height, width = coordinates.shape[:2]
    shifted = torch.full_like(coordinates, -1.0)
    if abs(row_offset) >= height or abs(column_offset) >= width:
        return shifted
    source_row_start = max(0, -row_offset)
    source_row_stop = min(height, height - row_offset)
    source_column_start = max(0, -column_offset)
    source_column_stop = min(width, width - column_offset)
    destination_row_start = source_row_start + row_offset
    destination_row_stop = source_row_stop + row_offset
    destination_column_start = source_column_start + column_offset
    destination_column_stop = source_column_stop + column_offset
    shifted[
        destination_row_start:destination_row_stop,
        destination_column_start:destination_column_stop,
    ] = coordinates[
        source_row_start:source_row_stop,
        source_column_start:source_column_stop,
    ]
    return shifted


def euclidean_distance_transform(values: np.ndarray) -> np.ndarray:
    """Estimate distance from true cells to the nearest false cell in Torch.

    Jump flooding keeps the operation expressed as regular tensor selection and
    reduction.  The final unit-stride refinement is repeated to remove the
    common coarse-grid survivor error without introducing a scalar pixel loop.
    """

    mask = torch.as_tensor(np.asarray(values), dtype=torch.bool)
    height, width = mask.shape
    rows, columns = torch.meshgrid(
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    grid = torch.stack((rows, columns), dim=-1)
    nearest = torch.where(
        (~mask)[..., None],
        grid,
        torch.full_like(grid, -1.0),
    )
    maximum_extent = max(height, width)
    step = 1 << max(0, maximum_extent.bit_length() - 1)
    steps = []
    while step >= 1:
        steps.append(step)
        step //= 2
    steps.extend((1, 1))
    for stride in steps:
        candidates = torch.stack(
            tuple(
                _shift_coordinates(nearest, dy, dx)
                for dy in (-stride, 0, stride)
                for dx in (-stride, 0, stride)
            ),
            dim=0,
        )
        valid = candidates[..., 0].ge(0.0)
        distances = torch.square(candidates - grid[None]).sum(dim=-1)
        distances = distances.masked_fill(~valid, math.inf)
        selected = distances.argmin(dim=0)
        nearest = candidates.permute(1, 2, 0, 3).gather(
            2,
            selected[..., None, None].expand(height, width, 1, 2),
        )[..., 0, :]
    distance = torch.sqrt(torch.square(nearest - grid).sum(dim=-1))
    return terminal_host_array(distance).astype(np.float32, copy=False)


def weighted_wasserstein_1d(
    first: np.ndarray,
    second: np.ndarray,
    *,
    first_weights: np.ndarray | None,
    second_weights: np.ndarray | None,
) -> float:
    """Compute exact empirical one-dimensional W1 with Torch sorting."""

    first_values = torch.as_tensor(first, dtype=torch.float64).flatten()
    second_values = torch.as_tensor(second, dtype=torch.float64).flatten()
    first_mass = (
        torch.ones_like(first_values)
        if first_weights is None
        else torch.as_tensor(first_weights, dtype=torch.float64).flatten()
    )
    second_mass = (
        torch.ones_like(second_values)
        if second_weights is None
        else torch.as_tensor(second_weights, dtype=torch.float64).flatten()
    )
    first_mass = first_mass / first_mass.sum()
    second_mass = second_mass / second_mass.sum()
    values = torch.cat((first_values, second_values))
    signed_mass = torch.cat((first_mass, -second_mass))
    order = values.argsort()
    ordered_values = values.index_select(0, order)
    cumulative = signed_mass.index_select(0, order).cumsum(0)
    return float(
        (
            cumulative[:-1].abs()
            * (ordered_values[1:] - ordered_values[:-1])
        ).sum()
    )


__all__ = [
    "euclidean_distance_transform",
    "grey_closing_filter",
    "uniform_box_filter",
    "weighted_wasserstein_1d",
]
