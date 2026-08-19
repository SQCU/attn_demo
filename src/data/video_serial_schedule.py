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
    presentation_to_packet: tuple[torch.Tensor, ...]
    packet_to_presentation: tuple[torch.Tensor, ...]
    packet_keyframe_roots: tuple[torch.Tensor, ...]
    packet_media_offsets: torch.Tensor
    packet_file_offsets: torch.Tensor
    packet_sizes: torch.Tensor
    packet_timecodes: torch.Tensor
    packet_flags: torch.Tensor


class VideoAccessUnitDemand(NamedTuple):
    sampled_media_ids: torch.Tensor
    sampled_packet_ids: torch.Tensor
    sampled_demand_ids: torch.Tensor
    demand_media_ids: torch.Tensor
    demand_keyframe_packets: torch.Tensor
    demand_terminal_packets: torch.Tensor
    demand_access_unit_offsets: torch.Tensor
    access_unit_media_ids: torch.Tensor
    access_unit_packet_ids: torch.Tensor


def compile_serial_media_relation(
    indices: tuple[MatroskaVideoIndex, ...],
) -> VideoSerialMediaRelation:
    presentation_to_packet = tuple(
        torch.argsort(index.packet_timecodes, stable=True)
        for index in indices
    )
    packet_to_presentation = tuple(
        torch.argsort(order, stable=True) for order in presentation_to_packet
    )
    roots: list[torch.Tensor] = []
    for index in indices:
        packet_ids = torch.arange(index.packet_sizes.shape[0], dtype=torch.int64)
        keyframes = torch.where(
            torch.bitwise_and(index.packet_flags, 1) != 0,
            packet_ids,
            torch.full_like(packet_ids, -1),
        )
        roots.append(torch.cummax(keyframes, dim=0).values)
    packet_counts = torch.tensor(
        tuple(index.packet_sizes.shape[0] for index in indices),
        dtype=torch.int64,
    )
    packet_media_offsets = torch.empty(
        len(indices) + 1, dtype=torch.int64
    )
    packet_media_offsets[0] = 0
    torch.cumsum(packet_counts, 0, out=packet_media_offsets[1:])
    return VideoSerialMediaRelation(
        indices=indices,
        presentation_to_packet=presentation_to_packet,
        packet_to_presentation=packet_to_presentation,
        packet_keyframe_roots=tuple(roots),
        packet_media_offsets=packet_media_offsets,
        packet_file_offsets=torch.cat(tuple(
            index.packet_file_offsets for index in indices
        )),
        packet_sizes=torch.cat(tuple(index.packet_sizes for index in indices)),
        packet_timecodes=torch.cat(tuple(
            index.packet_timecodes for index in indices
        )),
        packet_flags=torch.cat(tuple(index.packet_flags for index in indices)),
    )


def compile_access_unit_demand(
    schedule: VideoSamplingSchedule,
    media: VideoSerialMediaRelation,
) -> VideoAccessUnitDemand:
    sampled_media_ids = schedule.media_indices
    sampled_packet_ids = torch.empty_like(schedule.frame_indices)
    sampled_roots = torch.empty_like(schedule.frame_indices)
    for media_id, (presentation, roots) in enumerate(zip(
        media.presentation_to_packet,
        media.packet_keyframe_roots,
        strict=True,
    )):
        rows = torch.nonzero(sampled_media_ids == media_id).flatten()
        packets = presentation[schedule.frame_indices[rows]]
        sampled_packet_ids[rows] = packets
        sampled_roots[rows] = roots[packets]
    span_keys = torch.bitwise_xor(
        sampled_media_ids << 48,
        sampled_roots,
    )
    order = torch.argsort(span_keys, stable=True)
    ordered_keys = span_keys[order]
    starts = torch.cat((
        torch.zeros(1, dtype=torch.int64),
        torch.nonzero(ordered_keys[1:] != ordered_keys[:-1]).flatten() + 1,
    ))
    terminals = torch.cat((
        starts[1:],
        torch.tensor((ordered_keys.shape[0],), dtype=torch.int64),
    ))
    demand_media_ids = sampled_media_ids[order[starts]]
    demand_keyframe_packets = sampled_roots[order[starts]]
    demand_terminal_packets = torch.segment_reduce(
        sampled_packet_ids[order],
        "max",
        lengths=terminals - starts,
    ) + 1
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
    demand_ids = torch.searchsorted(ordered_keys[starts], span_keys)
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
        demand_media_ids=demand_media_ids,
        demand_keyframe_packets=demand_keyframe_packets,
        demand_terminal_packets=demand_terminal_packets,
        demand_access_unit_offsets=demand_access_unit_offsets,
        access_unit_media_ids=demand_media_ids[access_unit_demand_ids],
        access_unit_packet_ids=access_unit_packet_ids,
    )


__all__ = [
    "VideoAccessUnitDemand",
    "VideoSerialMediaRelation",
    "compile_access_unit_demand",
    "compile_serial_media_relation",
]
