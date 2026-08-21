"""Live encoded-packet transport for a compiled access-unit demand."""

from __future__ import annotations

import os
from typing import NamedTuple

import torch

from .video_bitstream_aot import enqueue_packet_descriptors_out
from .video_manifest import VideoMediaRecord
from .video_decode_compiler import CompiledVideoDecodeSchedule
from .video_serial_schedule import (
    VideoSerialMediaRelation,
)


class EncodedAccessUnitPlan(NamedTuple):
    """Ragged packet-offset and coalesced-extent relations for all programs."""

    packet_output_offsets: torch.Tensor
    extent_media_ids: torch.Tensor
    extent_file_offsets: torch.Tensor
    extent_sizes: torch.Tensor
    extent_output_offsets: torch.Tensor
    program_extent_offsets: torch.Tensor
    program_byte_counts: torch.Tensor


class EncodedAccessUnitDemand(NamedTuple):
    """Zero-copy views of one compiled program's packet and extent relation."""

    packet_output_offsets: torch.Tensor
    extent_media_ids: torch.Tensor
    extent_file_offsets: torch.Tensor
    extent_sizes: torch.Tensor
    extent_output_offsets: torch.Tensor
    byte_count: int


def compile_encoded_access_unit_plan(
    media: VideoSerialMediaRelation,
    schedule: CompiledVideoDecodeSchedule,
) -> EncodedAccessUnitPlan:
    """Compile packet layout and maximal contiguous reads by scan/scatter."""

    demand = schedule.demand
    unit_count = demand.access_unit_packet_ids.numel()
    unit_rows = torch.arange(unit_count, dtype=torch.int64)
    unit_demand_ids = torch.searchsorted(
        demand.demand_access_unit_offsets[1:], unit_rows, right=True
    )
    unit_program_ids = schedule.demand_slot_ids[unit_demand_ids]
    packet_rows = (
        media.packet_media_offsets[demand.access_unit_media_ids]
        + demand.access_unit_packet_ids
    )
    packet_sizes = media.packet_sizes[packet_rows]
    global_byte_offsets = torch.empty(unit_count + 1, dtype=torch.int64)
    global_byte_offsets[0] = 0
    torch.cumsum(packet_sizes, 0, out=global_byte_offsets[1:])
    program_count = schedule.slot_access_unit_offsets.numel() - 1
    program_global_byte_begins = global_byte_offsets[
        schedule.slot_access_unit_offsets[:-1]
    ]
    local_packet_starts = (
        global_byte_offsets[:-1]
        - program_global_byte_begins[unit_program_ids]
    )
    program_byte_counts = torch.zeros(program_count, dtype=torch.int64)
    program_byte_counts.scatter_add_(0, unit_program_ids, packet_sizes)

    packet_output_offsets = torch.empty(
        unit_count + program_count, dtype=torch.int64
    )
    packet_output_offsets[unit_rows + unit_program_ids] = local_packet_starts
    packet_output_offsets[
        schedule.slot_access_unit_offsets[1:]
        + torch.arange(program_count, dtype=torch.int64)
    ] = program_byte_counts

    extent_start = torch.ones(unit_count, dtype=torch.bool)
    extent_start[1:] = (
        (unit_program_ids[1:] != unit_program_ids[:-1])
        | (demand.access_unit_media_ids[1:]
           != demand.access_unit_media_ids[:-1])
        | (media.packet_file_offsets[packet_rows[1:]]
           != media.packet_file_offsets[packet_rows[:-1]] + packet_sizes[:-1])
    )
    extent_ids = torch.cumsum(extent_start.to(torch.int64), 0) - 1
    extent_starts = torch.nonzero(extent_start, as_tuple=False).flatten()
    extent_count = extent_starts.numel()
    extent_sizes = torch.zeros(extent_count, dtype=torch.int64)
    extent_sizes.scatter_add_(0, extent_ids, packet_sizes)
    extent_program_ids = unit_program_ids[extent_starts]
    program_extent_counts = torch.bincount(
        extent_program_ids, minlength=program_count
    )
    program_extent_offsets = torch.empty(
        program_count + 1, dtype=torch.int64
    )
    program_extent_offsets[0] = 0
    torch.cumsum(
        program_extent_counts, 0, out=program_extent_offsets[1:]
    )
    return EncodedAccessUnitPlan(
        packet_output_offsets=packet_output_offsets,
        extent_media_ids=demand.access_unit_media_ids[extent_starts],
        extent_file_offsets=media.packet_file_offsets[
            packet_rows[extent_starts]
        ],
        extent_sizes=extent_sizes,
        extent_output_offsets=local_packet_starts[extent_starts],
        program_extent_offsets=program_extent_offsets,
        program_byte_counts=program_byte_counts,
    )


def select_encoded_access_unit_demand(
    plan: EncodedAccessUnitPlan,
    schedule: CompiledVideoDecodeSchedule,
    program: int,
) -> EncodedAccessUnitDemand:
    """Project one program through views over the compiled transport relation."""

    packet_begin = int(schedule.slot_access_unit_offsets[program]) + program
    packet_count = int(
        schedule.slot_access_unit_offsets[program + 1]
        - schedule.slot_access_unit_offsets[program]
    )
    extent_begin = int(plan.program_extent_offsets[program])
    extent_count = int(
        plan.program_extent_offsets[program + 1]
        - plan.program_extent_offsets[program]
    )
    extents = slice(extent_begin, extent_begin + extent_count)
    return EncodedAccessUnitDemand(
        packet_output_offsets=plan.packet_output_offsets.narrow(
            0, packet_begin, packet_count + 1
        ),
        extent_media_ids=plan.extent_media_ids[extents],
        extent_file_offsets=plan.extent_file_offsets[extents],
        extent_sizes=plan.extent_sizes[extents],
        extent_output_offsets=plan.extent_output_offsets[extents],
        byte_count=int(plan.program_byte_counts[program]),
    )

def open_video_packet_descriptors(
    records: tuple[VideoMediaRecord, ...],
) -> torch.Tensor:
    """Open media once; packet reads consume this stable descriptor relation."""

    return torch.tensor(
        tuple(os.open(record.path, os.O_RDONLY) for record in records),
        dtype=torch.int64,
    )


def close_video_packet_descriptors(descriptors: torch.Tensor) -> None:
    """Close a descriptor relation at the source lifetime boundary."""

    for descriptor in descriptors:
        os.close(int(descriptor))


def read_access_unit_demand_out(
    reference: torch.Tensor,
    descriptors: torch.Tensor,
    demand: EncodedAccessUnitDemand,
    packet_bytes: torch.Tensor,
    packet_offsets: torch.Tensor,
) -> None:
    """Read one compiled demand directly into caller-owned pinned carriers."""

    packet_count = demand.packet_output_offsets.shape[0] - 1
    if packet_offsets.shape[0] < packet_count + 1:
        raise ValueError("packet-offset carrier is smaller than the demand")
    selected_offsets = packet_offsets.narrow(0, 0, packet_count + 1)
    selected_offsets.copy_(demand.packet_output_offsets)
    if packet_bytes.shape[0] < demand.byte_count:
        raise ValueError("packet-byte carrier is smaller than the demand")
    enqueue_packet_descriptors_out(
        reference,
        descriptors,
        demand.extent_media_ids,
        demand.extent_file_offsets,
        demand.extent_sizes,
        demand.extent_output_offsets,
        packet_bytes.narrow(0, 0, demand.byte_count),
    )


__all__ = [
    "close_video_packet_descriptors",
    "compile_encoded_access_unit_plan",
    "open_video_packet_descriptors",
    "read_access_unit_demand_out",
    "select_encoded_access_unit_demand",
]
