"""Live encoded-packet transport for a compiled access-unit demand."""

from __future__ import annotations

import os

import torch

from .video_bitstream_aot import read_packet_descriptors_out
from .video_manifest import VideoMediaRecord
from .video_serial_schedule import (
    VideoAccessUnitDemand,
    VideoSerialMediaRelation,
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
    descriptors: torch.Tensor,
    media: VideoSerialMediaRelation,
    demand: VideoAccessUnitDemand,
    packet_bytes: torch.Tensor,
    packet_offsets: torch.Tensor,
) -> tuple[int, int]:
    """Read one compiled demand directly into caller-owned pinned carriers."""

    packet_count = demand.access_unit_packet_ids.shape[0]
    if packet_offsets.shape[0] < packet_count + 1:
        raise ValueError("packet-offset carrier is smaller than the demand")
    global_packet_ids = (
        media.packet_media_offsets[demand.access_unit_media_ids]
        + demand.access_unit_packet_ids
    )
    packet_sizes = media.packet_sizes[global_packet_ids]
    selected_offsets = packet_offsets.narrow(0, 0, packet_count + 1)
    selected_offsets[0] = 0
    torch.cumsum(packet_sizes, 0, out=selected_offsets[1:])
    byte_count = int(selected_offsets[packet_count])
    if packet_bytes.shape[0] < byte_count:
        raise ValueError("packet-byte carrier is smaller than the demand")
    read_packet_descriptors_out(
        descriptors,
        demand.access_unit_media_ids,
        media.packet_file_offsets[global_packet_ids],
        packet_sizes,
        selected_offsets,
        packet_bytes.narrow(0, 0, byte_count),
    )
    return packet_count, byte_count


__all__ = [
    "close_video_packet_descriptors",
    "open_video_packet_descriptors",
    "read_access_unit_demand_out",
]
