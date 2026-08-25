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

    sample_levels: torch.Tensor
    sample_group_counts: torch.Tensor
    sample_work_counts: torch.Tensor
    sample_contribution_capacity_bounds: torch.Tensor
    sample_unique_macroblock_capacity_bounds: torch.Tensor
    program_group_offsets: torch.Tensor
    program_group_offset_offsets: torch.Tensor
    program_work_counts: torch.Tensor
    program_contribution_capacity_bounds: torch.Tensor
    program_unique_macroblock_capacity_bounds: torch.Tensor
    publication_group_offsets: torch.Tensor
    publication_group_offset_offsets: torch.Tensor
    publication_work_counts: torch.Tensor
    publication_contribution_capacity_bounds: torch.Tensor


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
    program_document_stride: int,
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
    sample_work_counts = group_counts.sum(dim=0)
    scales = torch.arange(maximum_scale_count, dtype=torch.int64)[:, None]
    level_rows = sample_levels[None, :]
    exponents = torch.where(
        scales <= 1, level_rows, level_rows - scales + 1
    ).clamp_min(1)
    half_spans = torch.bitwise_left_shift(
        torch.ones_like(exponents), exponents - 1
    )
    macroblocks_per_axis = torch.maximum(
        torch.div(half_spans + 15, 16, rounding_mode="floor"),
        torch.ones_like(half_spans),
    )
    contribution_group_bounds = group_counts * (
        cells_per_brick * 4 * macroblocks_per_axis.square()
    )
    sample_contribution_bounds = contribution_group_bounds.sum(dim=0)
    full_frame_macroblocks = (
        torch.div(
            image_sizes[:, 0].to(torch.int64) + 15,
            16,
            rounding_mode="floor",
        )
        * torch.div(
            image_sizes[:, 1].to(torch.int64) + 15,
            16,
            rounding_mode="floor",
        )
    )
    sample_unique_macroblock_bounds = torch.minimum(
        sample_contribution_bounds, full_frame_macroblocks
    )
    program_count = decoding.slot_demand_offsets.numel() - 1
    program_ids = decoding.demand_slot_ids[
        decoding.demand.sampled_demand_ids
    ]
    program_offsets, program_offset_offsets, program_counts = (
        _segment_group_offsets(
            group_counts,
            program_ids,
            decoding.sample_program_rows,
            segment_count=program_count,
            maximum_scale_count=maximum_scale_count,
            document_stride=program_document_stride,
        )
    )
    program_contribution_bounds = torch.zeros(
        program_count, dtype=torch.int64
    )
    program_contribution_bounds.scatter_add_(
        0, program_ids, sample_contribution_bounds
    )
    program_unique_macroblock_bounds = torch.zeros(
        program_count, dtype=torch.int64
    )
    program_unique_macroblock_bounds.scatter_add_(
        0, program_ids, sample_unique_macroblock_bounds
    )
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
    publication_contribution_bounds = torch.zeros(
        publication_count, dtype=torch.int64
    )
    publication_contribution_bounds.scatter_add_(
        0, publication_ids, sample_contribution_bounds
    )
    columns = (
        sample_levels,
        group_counts,
        sample_work_counts,
        sample_contribution_bounds,
        sample_unique_macroblock_bounds,
        program_offsets,
        program_offset_offsets,
        program_counts,
        program_contribution_bounds,
        program_unique_macroblock_bounds,
        publication_offsets,
        publication_offset_offsets,
        publication_counts,
        publication_contribution_bounds,
    )
    if image_sizes.device.type == "cpu":
        columns = tuple(column.pin_memory() for column in columns)
    return CompiledVideoSparseBrickSchedule(*columns)


def select_program_group_offsets(
    schedule: CompiledVideoSparseBrickSchedule,
    program_slot: int,
) -> torch.Tensor:
    begin = int(schedule.program_group_offset_offsets[program_slot])
    terminal = int(schedule.program_group_offset_offsets[program_slot + 1])
    return schedule.program_group_offsets.narrow(0, begin, terminal - begin)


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
    "select_program_group_offsets",
    "select_publication_group_offsets",
]
