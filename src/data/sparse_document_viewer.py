"""Terminal document views synthesized from counted sparse Haar rows.

This is the sparse counterpart of :mod:`src.data.export`.  It transfers only
the counted coefficient publication to the CPU and writes a bounded display
array directly from sparse Morton bricks.  A dense coefficient plane, support
mask, and native raster are never intermediate values.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from src.terminal_host import (
    terminal_host_array,
    terminal_host_scalar,
)


def compact_rectangular_morton_coordinates(
    ranks: np.ndarray,
    height: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert compact rectangular Morton ranks without enumerating the plane."""

    remaining = ranks.astype(np.int64, copy=True)
    rows = np.zeros_like(remaining)
    columns = np.zeros_like(remaining)
    local_height = np.full_like(remaining, height)
    local_width = np.full_like(remaining, width)
    for bit in reversed(range(max(height, width).bit_length())):
        half = 1 << bit
        upper = np.minimum(local_height, half)
        lower = np.maximum(local_height - half, 0)
        left = np.minimum(local_width, half)
        right = np.maximum(local_width - half, 0)
        sizes = np.stack(
            (upper * left, upper * right, lower * left, lower * right),
            axis=1,
        )
        cumulative = np.cumsum(sizes, axis=1)
        child = np.sum(remaining[:, None] >= cumulative, axis=1)
        preceding = np.where(
            child == 0,
            0,
            cumulative[np.arange(remaining.shape[0]), child - 1],
        )
        remaining -= preceding
        downward = child >= 2
        rightward = (child & 1) != 0
        rows += downward.astype(np.int64) * half
        columns += rightward.astype(np.int64) * half
        local_height = np.where(downward, lower, upper)
        local_width = np.where(rightward, right, left)
    return rows, columns


def _display_shape(
    height: int,
    width: int,
    maximum_edge: int,
) -> tuple[int, int]:
    longest = max(height, width)
    if longest <= maximum_edge:
        return height, width
    scale = maximum_edge / longest
    return max(1, round(height * scale)), max(1, round(width * scale))


def _sample_coordinates(native: int, displayed: int) -> np.ndarray:
    if native == displayed:
        return np.arange(native, dtype=np.int64)
    return np.minimum(
        ((np.arange(displayed, dtype=np.float64) + 0.5) * native / displayed)
        .astype(np.int64),
        native - 1,
    )


def _add_rectangle(
    output: np.ndarray,
    row_coordinates: np.ndarray,
    column_coordinates: np.ndarray,
    top: int,
    left: int,
    bottom: int,
    right: int,
    value: np.ndarray,
) -> None:
    y0 = int(np.searchsorted(row_coordinates, top, side="left"))
    y1 = int(np.searchsorted(row_coordinates, bottom, side="left"))
    x0 = int(np.searchsorted(column_coordinates, left, side="left"))
    x1 = int(np.searchsorted(column_coordinates, right, side="left"))
    if y0 < y1 and x0 < x1:
        output[:, y0:y1, x0:x1] += value[:, None, None]


def _add_sparse_scale(
    output: np.ndarray,
    row_coordinates: np.ndarray,
    column_coordinates: np.ndarray,
    values: np.ndarray,
    ordinals: np.ndarray,
    valid_counts: np.ndarray,
    *,
    height: int,
    width: int,
    levels: int,
    scale: int,
    channels: int,
    cells_per_brick: int,
    scalar_order: str,
) -> None:
    exponent = levels if scale <= 1 else levels - scale + 1
    span = 1 << max(exponent, 0)
    plane_height = (height + span - 1) // span
    plane_width = (width + span - 1) // span
    cell_ranks = (
        ordinals[:, None] * cells_per_brick
        + np.arange(cells_per_brick, dtype=np.int64)[None, :]
    ).reshape(-1)
    live_cells = cell_ranks < plane_height * plane_width
    if not np.any(live_cells):
        return
    cell_ranks = cell_ranks[live_cells]
    cell_rows, cell_columns = compact_rectangular_morton_coordinates(
        cell_ranks,
        plane_height,
        plane_width,
    )
    brick_cells = np.broadcast_to(
        np.arange(cells_per_brick, dtype=np.int64),
        (ordinals.shape[0], cells_per_brick),
    ).reshape(-1)[live_cells]
    brick_rows = np.broadcast_to(
        np.arange(ordinals.shape[0], dtype=np.int64)[:, None],
        (ordinals.shape[0], cells_per_brick),
    ).reshape(-1)[live_cells]
    brick_valid_counts = np.repeat(valid_counts, cells_per_brick)[live_cells]
    normalization = np.float32(1.0 / span)
    for index in range(cell_ranks.shape[0]):
        source_row = brick_rows[index]
        cell = brick_cells[index]
        valid_count = brick_valid_counts[index]
        top = int(cell_rows[index]) * span
        left = int(cell_columns[index]) * span
        bottom = min(top + span, height)
        right = min(left + span, width)
        if scale == 0:
            columns = (
                cell * channels + np.arange(channels)
                if scalar_order == "cell_major_component_minor"
                else np.arange(channels) * cells_per_brick + cell
            )
            coefficient = values[
                source_row,
                columns,
            ]
            coefficient = np.where(columns < valid_count, coefficient, 0.0)
            _add_rectangle(
                output,
                row_coordinates,
                column_coordinates,
                top,
                left,
                bottom,
                right,
                coefficient * normalization,
            )
            continue
        half = span >> 1
        detail = np.stack(
            tuple(
                np.where(
                    (
                        cell * (3 * channels)
                        + orientation * channels
                        + np.arange(channels)
                        if scalar_order == "cell_major_component_minor"
                        else orientation * channels * cells_per_brick
                        + np.arange(channels) * cells_per_brick
                        + cell
                    )
                    < valid_count,
                    values[
                        source_row,
                        (
                            cell * (3 * channels)
                            + orientation * channels
                            + np.arange(channels)
                            if scalar_order == "cell_major_component_minor"
                            else orientation * channels * cells_per_brick
                            + np.arange(channels) * cells_per_brick
                            + cell
                        ),
                    ],
                    0.0,
                )
                for orientation in range(3)
            ),
            axis=0,
        )
        for vertical, horizontal in ((0, 0), (0, 1), (1, 0), (1, 1)):
            column_sign = 1.0 if horizontal == 0 else -1.0
            row_sign = 1.0 if vertical == 0 else -1.0
            contribution = (
                detail[0] * column_sign
                + detail[1] * row_sign
                + detail[2] * row_sign * column_sign
            ) * normalization
            _add_rectangle(
                output,
                row_coordinates,
                column_coordinates,
                top + vertical * half,
                left + horizontal * half,
                min(top + (vertical + 1) * half, bottom),
                min(left + (horizontal + 1) * half, right),
                contribution,
            )


def export_sparse_haar_prefix_arrays(
    values: torch.Tensor,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    valid_counts: torch.Tensor,
    logical_row_count: torch.Tensor,
    coefficient_layout_geometry: torch.Tensor,
    *,
    complete_scale_counts: Sequence[int],
    maximum_edge: int,
    scalar_order: str,
) -> dict[int, tuple[np.ndarray, ...]]:
    """Synthesize requested complete-scale prefixes at the display boundary.

    The returned arrays are CPU ``[channel, height, width]`` terminal values.
    When native geometry exceeds ``maximum_edge``, synthesis samples the Haar
    field directly at the bounded display coordinates instead of constructing
    and resizing the native raster.
    """

    row_count = int(terminal_host_scalar(logical_row_count))
    host_values = terminal_host_array(values[:row_count].float())
    host_documents = terminal_host_array(document_ids[:row_count])
    host_scales = terminal_host_array(scale_ids[:row_count])
    host_ordinals = terminal_host_array(ordinals[:row_count])
    host_valid_counts = terminal_host_array(valid_counts[:row_count])
    geometries = terminal_host_array(coefficient_layout_geometry)
    requested = tuple(sorted(set(int(value) for value in complete_scale_counts)))
    exported = {rate: [] for rate in requested}
    for document, geometry in enumerate(geometries):
        height, width, levels, cells_per_brick, channels = (
            int(value) for value in geometry
        )
        display_height, display_width = _display_shape(
            height,
            width,
            maximum_edge,
        )
        row_coordinates = _sample_coordinates(height, display_height)
        column_coordinates = _sample_coordinates(width, display_width)
        reconstruction = np.zeros(
            (channels, display_height, display_width),
            dtype=np.float32,
        )
        document_rows = host_documents == document
        next_rate = 0
        for scale in range(max(requested)):
            selected = document_rows & (host_scales == scale)
            if np.any(selected):
                _add_sparse_scale(
                    reconstruction,
                    row_coordinates,
                    column_coordinates,
                    host_values[selected],
                    host_ordinals[selected],
                    host_valid_counts[selected],
                    height=height,
                    width=width,
                    levels=levels,
                    scale=scale,
                    channels=channels,
                    cells_per_brick=cells_per_brick,
                    scalar_order=scalar_order,
                )
            rate = scale + 1
            while next_rate < len(requested) and requested[next_rate] == rate:
                exported[rate].append(reconstruction.copy())
                next_rate += 1
    return {rate: tuple(arrays) for rate, arrays in exported.items()}


__all__ = [
    "compact_rectangular_morton_coordinates",
    "export_sparse_haar_prefix_arrays",
]
