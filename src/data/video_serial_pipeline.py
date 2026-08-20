"""One source-neutral stage from scheduled AVC packets to a device program.

Iteration over future stages belongs to the caller.  This functional performs
one bounded file-read/H2D/lowering stage into a borrowed ring slot and returns
the event-counted device relation consumed by coefficient-moment publication.
"""

from __future__ import annotations

import torch

from .video_packet_transport import read_access_unit_demand_out
from .video_serial_ring import (
    AvcSerialProgramRing,
    StagedAvcSerialProgram,
    stage_avc_serial_program,
)
from .video_serial_schedule import (
    VideoAccessUnitDemand,
    VideoSerialMediaRelation,
)
from .video_serial_cuda import AvcMacroblockPublicationOperand


def stage_access_unit_demand(
    ring: AvcSerialProgramRing,
    descriptors: torch.Tensor,
    media: VideoSerialMediaRelation,
    demand: VideoAccessUnitDemand,
    sequence_values: torch.Tensor,
    picture_values: torch.Tensor,
    length_size: int,
    publication: AvcMacroblockPublicationOperand,
    slot_ordinal: int,
) -> StagedAvcSerialProgram:
    """Fill one pinned slot and enqueue its device lowering without waiting."""

    slot = ring.slots[slot_ordinal % len(ring.slots)]
    packet_count, byte_count = read_access_unit_demand_out(
        descriptors,
        media,
        demand,
        slot.host_packet_bytes,
        slot.host_packet_offsets,
    )
    demand_count = demand.demand_access_unit_offsets.shape[0] - 1
    slot.host_demand_access_unit_offsets.narrow(
        0, 0, demand_count + 1
    ).copy_(demand.demand_access_unit_offsets)
    return stage_avc_serial_program(
        ring,
        slot_ordinal,
        packet_count=packet_count,
        demand_count=demand_count,
        byte_count=byte_count,
        sequence_values=sequence_values,
        picture_values=picture_values,
        length_size=length_size,
        publication=publication,
    )


__all__ = ["stage_access_unit_demand"]
