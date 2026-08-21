"""Bounded asynchronous slots from encoded AVC bytes to device programs.

The future sampling horizon is not a storage dimension.  Each slot owns one
fixed packet arena and one fixed counted-program arena.  A producer stream
lowers a caller-selected access-unit span; a consumer stream waits on the
slot's ready event and releases the same storage after the coefficient-moment
consumer has finished with it.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_serial_cuda import (
    AvcDecodedVideoProgram,
    AvcMacroblockPublicationOperand,
    AvcSerialDecodeWorkspace,
    allocate_avc_serial_decode_workspace,
    lower_avc_serial_program_out,
)


class AvcSerialSlotCompiledProperties(NamedTuple):
    packet_byte_capacity: int
    packet_capacity: int
    nal_capacity: int
    entropy_lane_capacity: int
    macroblock_capacity: int
    prediction_capacity: int
    transform_capacity: int
    coefficient_capacity: int
    topology_macroblock_capacity: int


class AvcSerialProgramSlot(NamedTuple):
    properties: AvcSerialSlotCompiledProperties
    host_packet_bytes: torch.Tensor
    host_packet_offsets: torch.Tensor
    host_demand_access_unit_offsets: torch.Tensor
    device_packet_bytes: torch.Tensor
    device_packet_offsets: torch.Tensor
    device_demand_access_unit_offsets: torch.Tensor
    workspace: AvcSerialDecodeWorkspace
    producer_stream: torch.cuda.Stream
    ready: torch.cuda.Event
    reusable: torch.cuda.Event
    host_slice_count: torch.Tensor
    host_program_page_counts: torch.Tensor
    host_decode_status: torch.Tensor


class AvcSerialProgramRing(NamedTuple):
    slots: tuple[AvcSerialProgramSlot, ...]


class AvcScheduledVideoProgram(NamedTuple):
    demand_access_unit_offsets: torch.Tensor
    decoded: AvcDecodedVideoProgram


class StagedAvcSerialProgram(NamedTuple):
    program: AvcScheduledVideoProgram
    ready: torch.cuda.Event
    slot_ordinal: int
    packet_count: int
    demand_count: int
    byte_count: int


def avc_serial_slot_properties_contain(
    storage: AvcSerialSlotCompiledProperties,
    demand: AvcSerialSlotCompiledProperties,
) -> bool:
    """Return whether one physical slot can receive a compiled program."""

    return all(
        int(available) >= int(required)
        for available, required in zip(storage, demand, strict=True)
    )


def union_avc_serial_slot_properties(
    left: AvcSerialSlotCompiledProperties,
    right: AvcSerialSlotCompiledProperties,
) -> AvcSerialSlotCompiledProperties:
    """Return the grow-only physical envelope of two program operands."""

    return AvcSerialSlotCompiledProperties(
        *(
            max(int(left_value), int(right_value))
            for left_value, right_value in zip(left, right, strict=True)
        )
    )


def _allocate_program_slot(
    reference: torch.Tensor,
    *,
    properties: AvcSerialSlotCompiledProperties,
    maximum_macroblock_width: int,
    topology_macroblocks_per_packet: int,
) -> AvcSerialProgramSlot:
    device = reference.device
    host_packet_bytes = torch.empty(
        properties.packet_byte_capacity, dtype=torch.uint8, pin_memory=True
    )
    host_packet_offsets = torch.empty(
        properties.packet_capacity + 1, dtype=torch.int64, pin_memory=True
    )
    host_demand_access_unit_offsets = torch.empty(
        properties.packet_capacity + 1, dtype=torch.int64, pin_memory=True
    )
    device_packet_bytes = torch.empty(
        properties.packet_byte_capacity, dtype=torch.uint8, device=device
    )
    device_packet_offsets = torch.empty(
        properties.packet_capacity + 1, dtype=torch.int64, device=device
    )
    device_demand_access_unit_offsets = torch.empty(
        properties.packet_capacity + 1, dtype=torch.int64, device=device
    )
    producer_stream = torch.cuda.Stream(device=device)
    ready = torch.cuda.Event(blocking=False)
    reusable = torch.cuda.Event(blocking=False)
    reusable.record(torch.cuda.current_stream(device))
    workspace = allocate_avc_serial_decode_workspace(
        device_packet_bytes,
        packet_capacity=properties.packet_capacity,
        nal_capacity=properties.nal_capacity,
        maximum_macroblock_width=maximum_macroblock_width,
        entropy_lane_capacity=properties.entropy_lane_capacity,
        macroblock_capacity=properties.macroblock_capacity,
        prediction_capacity=properties.prediction_capacity,
        transform_capacity=properties.transform_capacity,
        coefficient_capacity=properties.coefficient_capacity,
        topology_macroblock_capacity=properties.topology_macroblock_capacity,
        topology_macroblocks_per_packet=topology_macroblocks_per_packet,
    )
    return AvcSerialProgramSlot(
        properties=properties,
        host_packet_bytes=host_packet_bytes,
        host_packet_offsets=host_packet_offsets,
        host_demand_access_unit_offsets=host_demand_access_unit_offsets,
        device_packet_bytes=device_packet_bytes,
        device_packet_offsets=device_packet_offsets,
        device_demand_access_unit_offsets=device_demand_access_unit_offsets,
        workspace=workspace,
        producer_stream=producer_stream,
        ready=ready,
        reusable=reusable,
        host_slice_count=torch.empty((), dtype=torch.int64, pin_memory=True),
        host_program_page_counts=torch.empty(
            4, dtype=torch.int64, pin_memory=True
        ),
        host_decode_status=torch.empty(
            (), dtype=torch.int32, pin_memory=True
        ),
    )


def allocate_avc_serial_program_ring(
    reference: torch.Tensor,
    *,
    slot_properties: tuple[AvcSerialSlotCompiledProperties, ...],
    maximum_macroblock_width: int,
    topology_macroblocks_per_packet: int,
) -> AvcSerialProgramRing:
    """Allocate a fixed resident ring independent of the future horizon."""

    if reference.device.type != "cuda":
        raise ValueError("the AVC program ring is device-resident")
    if len(slot_properties) < 2:
        raise ValueError("an asynchronous program ring needs at least two slots")
    return AvcSerialProgramRing(
        slots=tuple(
            _allocate_program_slot(
                reference,
                properties=properties,
                maximum_macroblock_width=maximum_macroblock_width,
                topology_macroblocks_per_packet=topology_macroblocks_per_packet,
            )
            for properties in slot_properties
        ),
    )


def host_packet_slot(
    ring: AvcSerialProgramRing,
    slot_ordinal: int,
    *,
    packet_count: int,
    byte_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Borrow the pinned packet carriers populated by the file reader."""

    slot = ring.slots[slot_ordinal % len(ring.slots)]
    if packet_count > slot.host_packet_offsets.shape[0] - 1:
        raise ValueError("packet span exceeds the configured ring slot")
    if byte_count > slot.host_packet_bytes.shape[0]:
        raise ValueError("packet bytes exceed the configured ring slot")
    return (
        slot.host_packet_bytes.narrow(0, 0, byte_count),
        slot.host_packet_offsets.narrow(0, 0, packet_count + 1),
    )


def stage_avc_serial_program(
    ring: AvcSerialProgramRing,
    slot_ordinal: int,
    *,
    packet_count: int,
    demand_count: int,
    byte_count: int,
    sequence_values: torch.Tensor,
    picture_values: torch.Tensor,
    length_size: int,
    publication: AvcMacroblockPublicationOperand,
) -> StagedAvcSerialProgram:
    """Enqueue H2D and serial syntax lowering without a host wait."""

    slot = ring.slots[slot_ordinal % len(ring.slots)]
    host_bytes, host_offsets = host_packet_slot(
        ring,
        slot_ordinal,
        packet_count=packet_count,
        byte_count=byte_count,
    )
    device_bytes = slot.device_packet_bytes.narrow(0, 0, byte_count)
    device_offsets = slot.device_packet_offsets.narrow(
        0, 0, packet_count + 1
    )
    host_demand_offsets = slot.host_demand_access_unit_offsets.narrow(
        0, 0, demand_count + 1
    )
    device_demand_offsets = slot.device_demand_access_unit_offsets.narrow(
        0, 0, demand_count + 1
    )
    operand_stream = torch.cuda.current_stream(device_bytes.device)
    with torch.cuda.device(device_bytes.device), torch.cuda.stream(
        slot.producer_stream
    ):
        slot.producer_stream.wait_event(slot.reusable)
        slot.producer_stream.wait_stream(operand_stream)
        device_bytes.copy_(host_bytes, non_blocking=True)
        device_offsets.copy_(host_offsets, non_blocking=True)
        device_demand_offsets.copy_(host_demand_offsets, non_blocking=True)
        lowered = lower_avc_serial_program_out(
            device_bytes,
            device_offsets,
            sequence_values,
            picture_values,
            publication,
            slot.workspace,
            length_size=length_size,
        )
        slot.host_slice_count.copy_(
            slot.workspace.entropy.slice_count, non_blocking=True
        )
        slot.host_program_page_counts.copy_(
            slot.workspace.entropy.program.page_counts,
            non_blocking=True,
        )
        slot.host_decode_status.copy_(
            slot.workspace.entropy.overflow_status,
            non_blocking=True,
        )
        program = AvcScheduledVideoProgram(
            demand_access_unit_offsets=device_demand_offsets,
            decoded=lowered,
        )
        slot.ready.record(slot.producer_stream)
    return StagedAvcSerialProgram(
        program=program,
        ready=slot.ready,
        slot_ordinal=slot_ordinal,
        packet_count=packet_count,
        demand_count=demand_count,
        byte_count=byte_count,
    )


def required_avc_serial_slot_properties(
    ring: AvcSerialProgramRing,
    staged: StagedAvcSerialProgram,
) -> AvcSerialSlotCompiledProperties | None:
    """Return the exact larger page envelope requested by a failed lowering."""

    slot = ring.slots[staged.slot_ordinal % len(ring.slots)]
    slot.ready.synchronize()
    status = int(slot.host_decode_status)
    if status == 0:
        return None
    if status not in (-10, -20):
        raise RuntimeError(f"direct AVC serial lowering status {status}")
    current = slot.properties
    pages = tuple(int(value) for value in slot.host_program_page_counts)
    return AvcSerialSlotCompiledProperties(
        packet_byte_capacity=current.packet_byte_capacity,
        packet_capacity=current.packet_capacity,
        nal_capacity=current.nal_capacity,
        entropy_lane_capacity=max(
            current.entropy_lane_capacity,
            int(slot.host_slice_count),
        ),
        macroblock_capacity=max(current.macroblock_capacity, pages[0] * 64),
        prediction_capacity=max(current.prediction_capacity, pages[1] * 64),
        transform_capacity=max(current.transform_capacity, pages[2] * 64),
        coefficient_capacity=max(current.coefficient_capacity, pages[3] * 64),
        topology_macroblock_capacity=current.topology_macroblock_capacity,
    )


def replace_avc_serial_program_ring_slot(
    ring: AvcSerialProgramRing,
    reference: torch.Tensor,
    slot_ordinal: int,
    *,
    properties: AvcSerialSlotCompiledProperties,
    maximum_macroblock_width: int,
    topology_macroblocks_per_packet: int,
) -> AvcSerialProgramRing:
    """Replace only one exhausted physical slot at the replay boundary."""

    physical = slot_ordinal % len(ring.slots)
    slots = list(ring.slots)
    slots[physical] = _allocate_program_slot(
        reference,
        properties=properties,
        maximum_macroblock_width=maximum_macroblock_width,
        topology_macroblocks_per_packet=topology_macroblocks_per_packet,
    )
    return AvcSerialProgramRing(slots=tuple(slots))


def await_avc_serial_program(
    ring: AvcSerialProgramRing,
    staged: StagedAvcSerialProgram,
    consumer_stream: torch.cuda.Stream,
) -> AvcScheduledVideoProgram:
    """Install the producer dependency on a consumer CUDA stream."""

    slot = ring.slots[staged.slot_ordinal % len(ring.slots)]
    consumer_stream.wait_event(slot.ready)
    return staged.program


def release_avc_serial_program(
    ring: AvcSerialProgramRing,
    staged: StagedAvcSerialProgram,
    consumer_stream: torch.cuda.Stream,
) -> None:
    """Recycle a slot after all device consumers have been enqueued."""

    slot = ring.slots[staged.slot_ordinal % len(ring.slots)]
    slot.reusable.record(consumer_stream)


__all__ = [
    "AvcSerialProgramRing",
    "AvcSerialProgramSlot",
    "AvcSerialSlotCompiledProperties",
    "AvcScheduledVideoProgram",
    "StagedAvcSerialProgram",
    "allocate_avc_serial_program_ring",
    "avc_serial_slot_properties_contain",
    "await_avc_serial_program",
    "host_packet_slot",
    "release_avc_serial_program",
    "replace_avc_serial_program_ring_slot",
    "required_avc_serial_slot_properties",
    "stage_avc_serial_program",
    "union_avc_serial_slot_properties",
]
