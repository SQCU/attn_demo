"""Tensor schedule from sampled presentation frames to codec access units.

Sampling order and decode order are independent relations.  A future horizon
is first sampled in presentation order, then lowered to the smallest union of
keyframe-rooted access-unit spans required to reconstruct those samples.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_bitstream_aot import MatroskaVideoIndex
from .video_sampling_schedule import VideoSamplingSchedule


class VideoSerialMediaRelation(NamedTuple):
    indices: tuple[MatroskaVideoIndex, ...]
    presentation_media_offsets: torch.Tensor
    presentation_to_packet_rows: torch.Tensor
    packet_keyframe_root_rows: torch.Tensor
    packet_media_offsets: torch.Tensor
    packet_file_offsets: torch.Tensor
    packet_sizes: torch.Tensor
    packet_timecodes: torch.Tensor
    packet_flags: torch.Tensor


class VideoAccessUnitDemand(NamedTuple):
    sampled_media_ids: torch.Tensor
    sampled_packet_ids: torch.Tensor
    sampled_demand_ids: torch.Tensor
    demand_group_ids: torch.Tensor
    demand_media_ids: torch.Tensor
    demand_keyframe_packets: torch.Tensor
    demand_terminal_packets: torch.Tensor
    demand_access_unit_offsets: torch.Tensor
    access_unit_media_ids: torch.Tensor
    access_unit_packet_ids: torch.Tensor


def compile_serial_media_relation(
    indices: tuple[MatroskaVideoIndex, ...],
) -> VideoSerialMediaRelation:
    packet_counts = torch.tensor(
        tuple(index.packet_sizes.shape[0] for index in indices),
        dtype=torch.int64,
    )
    packet_media_offsets = torch.empty(
        len(indices) + 1, dtype=torch.int64
    )
    packet_media_offsets[0] = 0
    torch.cumsum(packet_counts, 0, out=packet_media_offsets[1:])
    packet_file_offsets = torch.cat(tuple(
        index.packet_file_offsets for index in indices
    ))
    packet_sizes = torch.cat(tuple(index.packet_sizes for index in indices))
    packet_timecodes = torch.cat(tuple(
        index.packet_timecodes for index in indices
    ))
    packet_flags = torch.cat(tuple(index.packet_flags for index in indices))
    packet_media_ids = torch.repeat_interleave(
        torch.arange(len(indices), dtype=torch.int64), packet_counts
    )
    global_packet_ids = torch.arange(packet_sizes.shape[0], dtype=torch.int64)
    local_packet_ids = (
        global_packet_ids - packet_media_offsets[packet_media_ids]
    )
    presentation_order = torch.argsort(packet_timecodes, stable=True)
    presentation_order = presentation_order[
        torch.argsort(packet_media_ids[presentation_order], stable=True)
    ]
    presentation_to_packet_rows = local_packet_ids[presentation_order]
    keyframe_rows = torch.where(
        torch.logical_or(
            torch.bitwise_and(packet_flags, 1) != 0,
            local_packet_ids == 0,
        ),
        global_packet_ids,
        torch.full_like(global_packet_ids, -1),
    )
    packet_keyframe_root_rows = (
        torch.cummax(keyframe_rows, dim=0).values
        - packet_media_offsets[packet_media_ids]
    )
    return VideoSerialMediaRelation(
        indices=indices,
        presentation_media_offsets=packet_media_offsets,
        presentation_to_packet_rows=presentation_to_packet_rows,
        packet_keyframe_root_rows=packet_keyframe_root_rows,
        packet_media_offsets=packet_media_offsets,
        packet_file_offsets=packet_file_offsets,
        packet_sizes=packet_sizes,
        packet_timecodes=packet_timecodes,
        packet_flags=packet_flags,
    )


def compile_access_unit_demand(
    schedule: VideoSamplingSchedule,
    media: VideoSerialMediaRelation,
    sample_group_ids: torch.Tensor | None = None,
) -> VideoAccessUnitDemand:
    sampled_media_ids = schedule.media_indices
    if sample_group_ids is None:
        sample_group_ids = torch.zeros_like(sampled_media_ids)
    if (
        sample_group_ids.device.type != "cpu"
        or sample_group_ids.dtype != torch.int64
        or sample_group_ids.shape != sampled_media_ids.shape
    ):
        raise TypeError("video sample groups must match the sampled CPU relation")
    presentation_rows = (
        media.presentation_media_offsets[sampled_media_ids]
        + schedule.frame_indices
    )
    sampled_packet_ids = media.presentation_to_packet_rows[presentation_rows]
    sampled_packet_rows = (
        media.packet_media_offsets[sampled_media_ids] + sampled_packet_ids
    )
    sampled_roots = media.packet_keyframe_root_rows[sampled_packet_rows]
    order = torch.argsort(sampled_packet_ids, stable=True)
    order = order[torch.argsort(sampled_roots[order], stable=True)]
    order = order[torch.argsort(sampled_media_ids[order], stable=True)]
    order = order[torch.argsort(sample_group_ids[order], stable=True)]
    new_demand = torch.ones(order.shape[0], dtype=torch.bool)
    new_demand[1:] = torch.logical_or(
        sample_group_ids[order[1:]] != sample_group_ids[order[:-1]],
        torch.logical_or(
            sampled_media_ids[order[1:]] != sampled_media_ids[order[:-1]],
            sampled_roots[order[1:]] != sampled_roots[order[:-1]],
        ),
    )
    starts = torch.cat((
        torch.zeros(1, dtype=torch.int64),
        torch.nonzero(new_demand[1:]).flatten() + 1,
    ))
    terminals = torch.cat((
        starts[1:],
        torch.tensor((order.shape[0],), dtype=torch.int64),
    ))
    demand_media_ids = sampled_media_ids[order[starts]]
    demand_keyframe_packets = sampled_roots[order[starts]]
    demand_terminal_packets = sampled_packet_ids[
        order[terminals - 1]
    ] + 1
    demand_lengths = demand_terminal_packets - demand_keyframe_packets
    demand_access_unit_offsets = torch.empty(
        demand_lengths.shape[0] + 1, dtype=torch.int64
    )
    demand_access_unit_offsets[0] = 0
    torch.cumsum(
        demand_lengths,
        dim=0,
        out=demand_access_unit_offsets[1:],
    )
    ordered_demand_ids = torch.cumsum(new_demand.to(torch.int64), dim=0) - 1
    demand_ids = torch.empty_like(ordered_demand_ids)
    demand_ids[order] = ordered_demand_ids
    access_unit_count = int(demand_access_unit_offsets[-1])
    access_unit_ids = torch.arange(access_unit_count, dtype=torch.int64)
    access_unit_demand_ids = torch.searchsorted(
        demand_access_unit_offsets[1:], access_unit_ids, right=True
    )
    access_unit_packet_ids = (
        demand_keyframe_packets[access_unit_demand_ids]
        + access_unit_ids
        - demand_access_unit_offsets[access_unit_demand_ids]
    )
    return VideoAccessUnitDemand(
        sampled_media_ids=sampled_media_ids,
        sampled_packet_ids=sampled_packet_ids,
        sampled_demand_ids=demand_ids,
        demand_group_ids=sample_group_ids[order[starts]],
        demand_media_ids=demand_media_ids,
        demand_keyframe_packets=demand_keyframe_packets,
        demand_terminal_packets=demand_terminal_packets,
        demand_access_unit_offsets=demand_access_unit_offsets,
        access_unit_media_ids=demand_media_ids[access_unit_demand_ids],
        access_unit_packet_ids=access_unit_packet_ids,
    )


def compile_scheduled_video_batch_demand(
    schedule: VideoSamplingSchedule,
    sample_ids: torch.Tensor,
    media: VideoSerialMediaRelation,
) -> VideoAccessUnitDemand:
    """Compile one requested presentation batch from a future schedule."""

    positions = torch.searchsorted(schedule.sample_ids, sample_ids)
    batch = VideoSamplingSchedule(
        sample_ids=schedule.sample_ids[positions],
        media_indices=schedule.media_indices[positions],
        frame_indices=schedule.frame_indices[positions],
        span_starts=schedule.span_starts[positions],
        span_offsets=schedule.span_offsets[positions],
        decode_order=torch.arange(positions.numel(), dtype=torch.int64),
        decode_keys=torch.empty(positions.numel(), dtype=torch.int64),
        batch_offsets=torch.tensor(
            (0, positions.numel()), dtype=torch.int64
        ),
    )
    return compile_access_unit_demand(batch, media)


__all__ = [
    "VideoAccessUnitDemand",
    "VideoSerialMediaRelation",
    "compile_access_unit_demand",
    "compile_scheduled_video_batch_demand",
    "compile_serial_media_relation",
]
