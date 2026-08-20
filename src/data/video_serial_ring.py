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


class AvcSerialProgramSlot(NamedTuple):
    host_packet_bytes: torch.Tensor
    host_packet_offsets: torch.Tensor
    host_demand_access_unit_offsets: torch.Tensor
    device_packet_bytes: torch.Tensor
    device_packet_offsets: torch.Tensor
    device_demand_access_unit_offsets: torch.Tensor
    sequence_values: torch.Tensor
    picture_values: torch.Tensor
    length_size: int
    workspace: AvcSerialDecodeWorkspace
    producer_stream: torch.cuda.Stream
    ready: torch.cuda.Event
    reusable: torch.cuda.Event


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


def _allocate_program_slot(
    reference: torch.Tensor,
    *,
    properties: AvcSerialSlotCompiledProperties,
    sequence_values: torch.Tensor,
    picture_values: torch.Tensor,
    length_size: int,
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
        length_size=length_size,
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
        host_packet_bytes=host_packet_bytes,
        host_packet_offsets=host_packet_offsets,
        host_demand_access_unit_offsets=host_demand_access_unit_offsets,
        device_packet_bytes=device_packet_bytes,
        device_packet_offsets=device_packet_offsets,
        device_demand_access_unit_offsets=device_demand_access_unit_offsets,
        sequence_values=sequence_values,
        picture_values=picture_values,
        length_size=length_size,
        workspace=workspace,
        producer_stream=producer_stream,
        ready=ready,
        reusable=reusable,
    )


def allocate_avc_serial_program_ring(
    reference: torch.Tensor,
    *,
    slot_properties: tuple[AvcSerialSlotCompiledProperties, ...],
    slot_sequence_values: tuple[torch.Tensor, ...],
    slot_picture_values: tuple[torch.Tensor, ...],
    slot_length_sizes: tuple[int, ...],
    maximum_macroblock_width: int,
    topology_macroblocks_per_packet: int,
) -> AvcSerialProgramRing:
    """Allocate a fixed resident ring independent of the future horizon."""

    if reference.device.type != "cuda":
        raise ValueError("the AVC program ring is device-resident")
    if len(slot_properties) < 2:
        raise ValueError("an asynchronous program ring needs at least two slots")
    if not (
        len(slot_properties)
        == len(slot_sequence_values)
        == len(slot_picture_values)
        == len(slot_length_sizes)
    ):
        raise ValueError("every AVC ring slot needs one complete codec parameter set")
    return AvcSerialProgramRing(
        slots=tuple(
            _allocate_program_slot(
                reference,
                properties=properties,
                sequence_values=slot_sequence_values[ordinal],
                picture_values=slot_picture_values[ordinal],
                length_size=slot_length_sizes[ordinal],
                maximum_macroblock_width=maximum_macroblock_width,
                topology_macroblocks_per_packet=topology_macroblocks_per_packet,
            )
            for ordinal, properties in enumerate(slot_properties)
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
            slot.sequence_values,
            slot.picture_values,
            publication,
            slot.workspace,
            length_size=slot.length_size,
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
    "await_avc_serial_program",
    "host_packet_slot",
    "release_avc_serial_program",
    "stage_avc_serial_program",
]
