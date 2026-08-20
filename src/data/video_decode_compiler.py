"""Compile future video samples into bounded, accelerator-wide decode slots."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_sampling_schedule import VideoSamplingSchedule
from .video_serial_schedule import (
    VideoAccessUnitDemand,
    VideoSerialMediaRelation,
    compile_access_unit_demand,
)


class VideoDecodeCompiledProperties(NamedTuple):
    """Exact slot widths and optimistic occupancy bounds."""

    slot_sample_counts: torch.Tensor
    slot_demand_counts: torch.Tensor
    slot_access_unit_counts: torch.Tensor
    slot_maximum_causal_depths: torch.Tensor
    slot_coefficient_counts: torch.Tensor
    slot_coefficient_bytes: torch.Tensor
    slot_parallel_reconstruction_blocks: torch.Tensor
    slot_resident_reconstruction_blocks: torch.Tensor


class CompiledVideoDecodeSchedule(NamedTuple):
    """One future demand relation partitioned without expanding its packets."""

    demand: VideoAccessUnitDemand
    demand_slot_ids: torch.Tensor
    slot_demand_offsets: torch.Tensor
    slot_access_unit_offsets: torch.Tensor
    properties: VideoDecodeCompiledProperties


def _segment_offsets(counts: torch.Tensor) -> torch.Tensor:
    offsets = torch.empty(counts.shape[0] + 1, dtype=torch.int64)
    offsets[0] = 0
    torch.cumsum(counts, dim=0, out=offsets[1:])
    return offsets


def compile_video_decode_schedule(
    schedule: VideoSamplingSchedule,
    media: VideoSerialMediaRelation,
    coefficient_budgets: torch.Tensor,
    *,
    maximum_access_units_per_slot: int,
    maximum_wave_population: int,
    resident_reconstruction_blocks: int,
    coefficient_row_bytes: int,
) -> CompiledVideoDecodeSchedule:
    """Lower a future sample PDF to bounded, width-described decode slots."""

    if coefficient_budgets.device.type != "cpu":
        raise TypeError("video decode compilation consumes CPU budget operands")
    if coefficient_budgets.dtype != torch.int64:
        raise TypeError("video coefficient budgets must be int64")
    if coefficient_budgets.numel() != schedule.sample_ids.numel():
        raise ValueError("every scheduled sample requires one coefficient budget")
    if (
        maximum_access_units_per_slot < 1
        or maximum_wave_population < 1
        or resident_reconstruction_blocks < 1
        or coefficient_row_bytes < 1
    ):
        raise ValueError("compiled video bounds must be positive")

    demand = compile_access_unit_demand(schedule, media)
    demand_lengths = torch.diff(demand.demand_access_unit_offsets)
    maximum_demand_length = int(torch.max(demand_lengths))
    if maximum_demand_length > maximum_access_units_per_slot:
        raise ValueError(
            "one causal video demand exceeds the access-unit slot capacity"
        )
    demands_per_slot = max(
        1, maximum_access_units_per_slot // maximum_demand_length
    )
    demand_slot_ids = torch.div(
        torch.arange(demand_lengths.shape[0], dtype=torch.int64),
        demands_per_slot,
        rounding_mode="floor",
    )
    slot_count = int(demand_slot_ids[-1]) + 1
    slot_demand_counts = torch.bincount(
        demand_slot_ids, minlength=slot_count
    )
    slot_access_unit_counts = torch.zeros(
        slot_count, dtype=torch.int64
    )
    slot_access_unit_counts.scatter_add_(
        0, demand_slot_ids, demand_lengths
    )
    slot_maximum_causal_depths = torch.zeros(
        slot_count, dtype=torch.int64
    )
    slot_maximum_causal_depths.scatter_reduce_(
        0,
        demand_slot_ids,
        demand_lengths,
        reduce="amax",
        include_self=True,
    )
    sample_slot_ids = demand_slot_ids[demand.sampled_demand_ids]
    slot_sample_counts = torch.bincount(
        sample_slot_ids, minlength=slot_count
    )
    slot_coefficient_counts = torch.zeros(
        slot_count, dtype=torch.int64
    )
    slot_coefficient_counts.scatter_add_(
        0, sample_slot_ids, coefficient_budgets.reshape(-1)
    )
    parallel_blocks = slot_demand_counts * maximum_wave_population
    resident_blocks = torch.minimum(
        parallel_blocks,
        torch.full_like(parallel_blocks, resident_reconstruction_blocks),
    )
    return CompiledVideoDecodeSchedule(
        demand=demand,
        demand_slot_ids=demand_slot_ids,
        slot_demand_offsets=_segment_offsets(slot_demand_counts),
        slot_access_unit_offsets=_segment_offsets(slot_access_unit_counts),
        properties=VideoDecodeCompiledProperties(
            slot_sample_counts=slot_sample_counts,
            slot_demand_counts=slot_demand_counts,
            slot_access_unit_counts=slot_access_unit_counts,
            slot_maximum_causal_depths=slot_maximum_causal_depths,
            slot_coefficient_counts=slot_coefficient_counts,
            slot_coefficient_bytes=(
                slot_coefficient_counts * coefficient_row_bytes
            ),
            slot_parallel_reconstruction_blocks=parallel_blocks,
            slot_resident_reconstruction_blocks=resident_blocks,
        ),
    )


def select_video_decode_slot(
    schedule: CompiledVideoDecodeSchedule,
    slot: int,
) -> VideoAccessUnitDemand:
    """Return one bounded slot while preserving presentation identities."""

    demand_begin = int(schedule.slot_demand_offsets[slot])
    demand_terminal = int(schedule.slot_demand_offsets[slot + 1])
    unit_begin = int(schedule.slot_access_unit_offsets[slot])
    unit_terminal = int(schedule.slot_access_unit_offsets[slot + 1])
    demand = schedule.demand
    sampled_rows = torch.nonzero(
        torch.logical_and(
            demand.sampled_demand_ids >= demand_begin,
            demand.sampled_demand_ids < demand_terminal,
        ),
        as_tuple=False,
    ).flatten()
    return VideoAccessUnitDemand(
        sampled_media_ids=demand.sampled_media_ids[sampled_rows],
        sampled_packet_ids=demand.sampled_packet_ids[sampled_rows],
        sampled_demand_ids=(
            demand.sampled_demand_ids[sampled_rows] - demand_begin
        ),
        demand_media_ids=demand.demand_media_ids[
            demand_begin:demand_terminal
        ],
        demand_keyframe_packets=demand.demand_keyframe_packets[
            demand_begin:demand_terminal
        ],
        demand_terminal_packets=demand.demand_terminal_packets[
            demand_begin:demand_terminal
        ],
        demand_access_unit_offsets=(
            demand.demand_access_unit_offsets[
                demand_begin:demand_terminal + 1
            ]
            - unit_begin
        ),
        access_unit_media_ids=demand.access_unit_media_ids[
            unit_begin:unit_terminal
        ],
        access_unit_packet_ids=demand.access_unit_packet_ids[
            unit_begin:unit_terminal
        ],
    )


__all__ = [
    "CompiledVideoDecodeSchedule",
    "VideoDecodeCompiledProperties",
    "compile_video_decode_schedule",
    "select_video_decode_slot",
]
