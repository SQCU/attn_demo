"""Compile future video identities into bounded direct-decoder operands."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_decode_compiler import (
    CompiledVideoDecodeSchedule,
    VideoDecodeMachineProperties,
    compile_video_decode_schedule,
    select_video_decode_slot,
    select_video_decode_slot_sample_rows,
)
from .video_packet_transport import (
    EncodedAccessUnitDemand,
    EncodedAccessUnitPlan,
    compile_encoded_access_unit_plan,
    select_encoded_access_unit_demand,
)
from .video_sampling_schedule import (
    VideoSamplingSchedule,
    compile_video_sampling_schedule,
)
from .video_serial_ring import AvcSerialSlotCompiledProperties
from .video_serial_schedule import VideoAccessUnitDemand
from .video_sparse_corpus import DirectVideoCorpus


class DirectVideoSourcePlan(NamedTuple):
    """One future identity relation plus its resident storage envelope."""

    sampling: VideoSamplingSchedule
    decoding: CompiledVideoDecodeSchedule
    encoded: EncodedAccessUnitPlan
    program_storage: torch.Tensor


class DirectVideoResidentGroup(NamedTuple):
    """One resident program and every future sample which consumes it."""

    program_slot: int
    sample_rows: torch.Tensor
    sample_ids: torch.Tensor
    demand: VideoAccessUnitDemand
    encoded: EncodedAccessUnitDemand
    document_packet_ids: torch.Tensor
    media_id: int


def _selected_packet_rows(
    corpus: DirectVideoCorpus,
    demand: VideoAccessUnitDemand,
) -> torch.Tensor:
    return (
        corpus.media.packet_media_offsets[demand.access_unit_media_ids]
        + demand.access_unit_packet_ids
    )


def compile_avc_program_storage_relation(
    corpus: DirectVideoCorpus,
    decoding: CompiledVideoDecodeSchedule,
    *,
    nal_rows_per_packet: int,
    entropy_lanes_per_packet: int,
    program_rows_per_encoded_byte: tuple[int, int, int, int],
) -> torch.Tensor:
    """Compile every program arena by segmented reduction over exact demand.

    The four ratios are initial growable high-water widths for macroblock,
    prediction, transform, and coefficient relations.  One row per traversed
    macroblock bounds the initial variable-length relations; the serial
    lowering receipt publishes exact page demand and grows only an exhausted
    slot before replay.  Exact packet bytes and topology width come from the
    selected access-unit relation, so the future horizon is never an arena
    dimension.
    """

    demand = decoding.demand
    packet_rows = _selected_packet_rows(corpus, demand)
    packet_sizes = corpus.media.packet_sizes[packet_rows]
    packet_ids = torch.arange(packet_rows.numel(), dtype=torch.int64)
    access_unit_demand_ids = torch.searchsorted(
        demand.demand_access_unit_offsets[1:], packet_ids, right=True
    )
    access_unit_slot_ids = decoding.demand_slot_ids[
        access_unit_demand_ids
    ]
    slot_count = decoding.program_properties.demand_counts.numel()
    packet_counts = torch.bincount(
        access_unit_slot_ids, minlength=slot_count
    )
    byte_counts = torch.zeros(slot_count, dtype=torch.int64)
    byte_counts.scatter_add_(0, access_unit_slot_ids, packet_sizes)
    topology_rows = packet_counts * (
        corpus.maximum_macroblock_width
        * corpus.maximum_macroblock_height
    )
    ratios = torch.tensor(
        program_rows_per_encoded_byte, dtype=torch.int64
    )
    row_widths = torch.maximum(
        packet_counts[:, None],
        torch.minimum(topology_rows[:, None], byte_counts[:, None] * ratios),
    )
    one = torch.ones_like(packet_counts)
    return torch.stack(
        (
            torch.maximum(byte_counts, one),
            torch.maximum(packet_counts, one),
            torch.maximum(packet_counts * nal_rows_per_packet, one),
            torch.maximum(packet_counts * entropy_lanes_per_packet, one),
            row_widths[:, 0],
            row_widths[:, 1],
            row_widths[:, 2],
            row_widths[:, 3],
            torch.maximum(topology_rows, one),
        ),
        dim=1,
    )


def select_avc_program_storage(
    relation: torch.Tensor,
    slot: int,
) -> AvcSerialSlotCompiledProperties:
    """Project one fixed-width compiler row into the ring allocation ABI."""

    row = relation[slot]
    return AvcSerialSlotCompiledProperties(
        packet_byte_capacity=int(row[0]),
        packet_capacity=int(row[1]),
        nal_capacity=int(row[2]),
        entropy_lane_capacity=int(row[3]),
        macroblock_capacity=int(row[4]),
        prediction_capacity=int(row[5]),
        transform_capacity=int(row[6]),
        coefficient_capacity=int(row[7]),
        topology_macroblock_capacity=int(row[8]),
    )


def compile_avc_double_buffer_storage(
    relation: torch.Tensor,
) -> tuple[AvcSerialSlotCompiledProperties, AvcSerialSlotCompiledProperties]:
    """Reduce the exact future plan to one high-water row per ring parity."""

    even = relation[0::2].amax(dim=0)
    odd = relation[1::2].amax(dim=0) if relation.shape[0] > 1 else even
    envelopes = torch.stack((even, odd), dim=0)
    return (
        select_avc_program_storage(envelopes, 0),
        select_avc_program_storage(envelopes, 1),
    )


def compile_direct_video_source_plan(
    sample_ids: torch.Tensor,
    corpus: DirectVideoCorpus,
    coefficient_budgets: torch.Tensor,
    machine: VideoDecodeMachineProperties,
    *,
    population_stride: int,
    decode_span: int,
    sampling_seed: int,
    program_window_documents: int,
    publication_window_documents: int,
    maximum_wave_population: int,
    coefficient_row_bytes: int,
    nal_rows_per_packet: int,
    entropy_lanes_per_packet: int,
    program_rows_per_encoded_byte: tuple[int, int, int, int],
) -> DirectVideoSourcePlan:
    """Compile identities, execution width, and the growable ring envelope."""

    sampling = compile_video_sampling_schedule(
        sample_ids,
        corpus.catalog,
        population_stride=population_stride,
        decode_span=decode_span,
        sampling_seed=sampling_seed,
    )
    decoding = compile_video_decode_schedule(
        sampling,
        corpus.media,
        coefficient_budgets,
        machine,
        program_window_documents=program_window_documents,
        publication_window_documents=publication_window_documents,
        maximum_wave_population=maximum_wave_population,
        coefficient_row_bytes=coefficient_row_bytes,
    )
    storage = compile_avc_program_storage_relation(
        corpus,
        decoding,
        nal_rows_per_packet=nal_rows_per_packet,
        entropy_lanes_per_packet=entropy_lanes_per_packet,
        program_rows_per_encoded_byte=program_rows_per_encoded_byte,
    )
    return DirectVideoSourcePlan(
        sampling=sampling,
        decoding=decoding,
        encoded=compile_encoded_access_unit_plan(corpus.media, decoding),
        program_storage=storage,
    )


def select_direct_video_resident_group(
    plan: DirectVideoSourcePlan,
    slot: int,
) -> DirectVideoResidentGroup:
    """Project one compiled resident slot without rebuilding its demand."""

    sample_rows = select_video_decode_slot_sample_rows(plan.decoding, slot)
    demand = select_video_decode_slot(plan.decoding, slot)
    document_packet_ids = (
        demand.demand_access_unit_offsets[demand.sampled_demand_ids]
        + demand.sampled_packet_ids
        - demand.demand_keyframe_packets[demand.sampled_demand_ids]
    )
    return DirectVideoResidentGroup(
        program_slot=slot,
        sample_rows=sample_rows,
        sample_ids=plan.sampling.sample_ids[sample_rows],
        demand=demand,
        encoded=select_encoded_access_unit_demand(
            plan.encoded, plan.decoding, slot
        ),
        document_packet_ids=document_packet_ids,
        media_id=int(demand.demand_media_ids[0]),
    )


__all__ = [
    "DirectVideoSourcePlan",
    "DirectVideoResidentGroup",
    "compile_avc_program_storage_relation",
    "compile_avc_double_buffer_storage",
    "compile_direct_video_source_plan",
    "select_avc_program_storage",
    "select_direct_video_resident_group",
]
