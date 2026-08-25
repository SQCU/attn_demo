"""Compact O(documents * scales) geometry for sparse video publication.

This compiler retains group offsets, not coefficient-row address columns.
The execution leaves expand only the one publication-sized relation they
consume into their caller-owned device arenas.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_budgeted_coefficient_bricks import (
    budgeted_video_coefficient_brick_counts,
)
from .video_decode_compiler import CompiledVideoDecodeSchedule


class CompiledVideoSparseBrickSchedule(NamedTuple):
    """Ragged group offsets and exact row counts for every scheduled unit."""

    publication_group_offsets: torch.Tensor
    publication_group_offset_offsets: torch.Tensor
    publication_work_counts: torch.Tensor
    publication_sample_capacity_bounds: torch.Tensor


def _segment_group_offsets(
    group_counts: torch.Tensor,
    segment_ids: torch.Tensor,
    local_document_rows: torch.Tensor,
    *,
    segment_count: int,
    maximum_scale_count: int,
    document_stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compile exact scale-major groups into one ragged offset relation."""

    sample_count = segment_ids.numel()
    scales = torch.arange(maximum_scale_count, dtype=torch.int64)[:, None]
    keys = (
        segment_ids[None, :] * (maximum_scale_count * document_stride)
        + scales * document_stride
        + local_document_rows[None, :]
    ).reshape(-1)
    counts = group_counts.reshape(-1)
    order = torch.argsort(keys, stable=True)
    ordered_segments = segment_ids.repeat(maximum_scale_count)[order]
    ordered_counts = counts[order]
    group_counts_per_segment = torch.bincount(
        ordered_segments, minlength=segment_count
    )
    group_offset_offsets = torch.empty(
        segment_count + 1, dtype=torch.int64
    )
    group_offset_offsets[0] = 0
    torch.cumsum(
        group_counts_per_segment + 1,
        dim=0,
        out=group_offset_offsets[1:],
    )

    positions = torch.arange(
        sample_count * maximum_scale_count, dtype=torch.int64
    )
    starts = torch.zeros_like(positions)
    starts[1:] = (
        ordered_segments[1:] != ordered_segments[:-1]
    ).to(torch.int64)
    segment_ordinals = torch.cumsum(starts, dim=0)
    inclusive = torch.cumsum(ordered_counts, dim=0)
    preceding = inclusive - ordered_counts
    segment_bases = torch.where(
        starts.ne(0), preceding, torch.zeros_like(preceding)
    ).cummax(0).values
    local_inclusive = inclusive - segment_bases
    destinations = positions + segment_ordinals + 1
    offsets = torch.empty(
        ordered_counts.numel() + segment_count, dtype=torch.int64
    )
    offsets[group_offset_offsets[:-1]] = 0
    offsets[destinations] = local_inclusive
    return offsets, group_offset_offsets, torch.bincount(
        ordered_segments,
        weights=ordered_counts,
        minlength=segment_count,
    ).to(torch.int64)


def compile_video_sparse_brick_schedule(
    image_sizes: torch.Tensor,
    sample_levels: torch.Tensor,
    coefficient_budgets: torch.Tensor,
    decoding: CompiledVideoDecodeSchedule,
    *,
    maximum_scale_count: int,
    cells_per_brick: int,
    publication_document_stride: int,
) -> CompiledVideoSparseBrickSchedule:
    """Compile exact future coefficient work without materializing rows."""

    group_counts = budgeted_video_coefficient_brick_counts(
        image_sizes,
        sample_levels,
        coefficient_budgets,
        maximum_scale_count=maximum_scale_count,
        cells_per_brick=cells_per_brick,
    ).reshape(maximum_scale_count, -1)
    macroblock_rows = torch.div(
        image_sizes[:, 0] + 15, 16, rounding_mode="floor"
    )
    macroblock_columns = torch.div(
        image_sizes[:, 1] + 15, 16, rounding_mode="floor"
    )
    sample_capacity_bounds = macroblock_rows * macroblock_columns
    publication_ids = decoding.sample_publication_batch_ids
    publication_count = decoding.publication_sample_offsets.numel() - 1
    ordered_rows = decoding.publication_sample_rows
    ordered_publications = publication_ids[ordered_rows]
    ordered_positions = torch.arange(
        ordered_rows.numel(), dtype=torch.int64
    )
    publication_starts = torch.zeros_like(ordered_positions)
    publication_starts[1:] = (
        ordered_publications[1:] != ordered_publications[:-1]
    ).to(torch.int64)
    local_publication_rows = ordered_positions - torch.where(
        publication_starts.ne(0),
        ordered_positions,
        torch.zeros_like(ordered_positions),
    ).cummax(0).values
    sample_local_publication_rows = torch.empty_like(local_publication_rows)
    sample_local_publication_rows[ordered_rows] = local_publication_rows
    publication_offsets, publication_offset_offsets, publication_counts = (
        _segment_group_offsets(
            group_counts,
            publication_ids,
            sample_local_publication_rows,
            segment_count=publication_count,
            maximum_scale_count=maximum_scale_count,
            document_stride=publication_document_stride,
        )
    )
    publication_sample_bounds = torch.zeros(
        publication_count, dtype=torch.int64
    )
    publication_sample_bounds.scatter_add_(
        0, publication_ids, sample_capacity_bounds
    )
    columns = (
        publication_offsets,
        publication_offset_offsets,
        publication_counts,
        publication_sample_bounds,
    )
    if image_sizes.device.type == "cpu":
        columns = tuple(column.pin_memory() for column in columns)
    return CompiledVideoSparseBrickSchedule(*columns)


def select_publication_group_offsets(
    schedule: CompiledVideoSparseBrickSchedule,
    publication_id: int,
) -> torch.Tensor:
    begin = int(schedule.publication_group_offset_offsets[publication_id])
    terminal = int(
        schedule.publication_group_offset_offsets[publication_id + 1]
    )
    return schedule.publication_group_offsets.narrow(
        0, begin, terminal - begin
    )


__all__ = [
    "CompiledVideoSparseBrickSchedule",
    "compile_video_sparse_brick_schedule",
    "select_publication_group_offsets",
]
