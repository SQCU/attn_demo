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
    program_storage: AvcSerialSlotCompiledProperties


class DirectVideoResidentGroup(NamedTuple):
    """One resident program and every future sample which consumes it."""

    program_slot: int
    sample_rows: torch.Tensor
    sample_ids: torch.Tensor
    demand: VideoAccessUnitDemand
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


def compile_avc_program_storage(
    corpus: DirectVideoCorpus,
    demand: VideoAccessUnitDemand,
    *,
    nal_rows_per_packet: int,
    entropy_lanes_per_packet: int,
    program_rows_per_encoded_byte: tuple[int, int, int, int],
) -> AvcSerialSlotCompiledProperties:
    """Compile one query-conditioned program arena from encoded width.

    The four ratios are initial growable high-water widths for macroblock,
    prediction, transform, and coefficient relations.  One row per traversed
    macroblock bounds the initial variable-length relations; the serial
    lowering receipt publishes exact page demand and grows only an exhausted
    slot before replay.  Exact packet bytes and topology width come from the
    selected access-unit relation, so the future horizon is never an arena
    dimension.
    """

    packet_rows = _selected_packet_rows(corpus, demand)
    packet_sizes = corpus.media.packet_sizes[packet_rows]
    packet_count = int(packet_rows.numel())
    byte_count = int(packet_sizes.sum())
    topology_rows = (
        packet_count
        * corpus.maximum_macroblock_width
        * corpus.maximum_macroblock_height
    )
    queried_macroblocks = (
        max(int(demand.sampled_packet_ids.numel()), 1)
        * corpus.maximum_macroblock_width
        * corpus.maximum_macroblock_height
    )
    structural_rows = (
        packet_count,
        topology_rows,
        topology_rows,
        topology_rows,
    )
    row_widths = tuple(
        max(
            packet_count,
            min(structural, byte_count * int(ratio)),
        )
        for structural, ratio in zip(
            structural_rows, program_rows_per_encoded_byte, strict=True
        )
    )
    return AvcSerialSlotCompiledProperties(
        packet_byte_capacity=max(byte_count, 1),
        packet_capacity=max(packet_count, 1),
        nal_capacity=max(packet_count * nal_rows_per_packet, 1),
        entropy_lane_capacity=max(
            packet_count * entropy_lanes_per_packet, 1
        ),
        macroblock_capacity=row_widths[0],
        prediction_capacity=row_widths[1],
        transform_capacity=row_widths[2],
        coefficient_capacity=row_widths[3],
        topology_macroblock_capacity=max(topology_rows, 1),
    )


def _maximum_storage(
    properties: tuple[AvcSerialSlotCompiledProperties, ...],
) -> AvcSerialSlotCompiledProperties:
    columns = tuple(zip(*properties, strict=True))
    return AvcSerialSlotCompiledProperties(
        *(max(int(value) for value in column) for column in columns)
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
    maximum_access_units_per_slot: int,
    maximum_demands_per_slot: int,
    maximum_samples_per_slot: int,
    maximum_samples_per_publication_batch: int,
    maximum_coefficient_rows_per_publication_batch: int,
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
        maximum_access_units_per_slot=maximum_access_units_per_slot,
        maximum_demands_per_slot=maximum_demands_per_slot,
        maximum_samples_per_slot=maximum_samples_per_slot,
        maximum_samples_per_publication_batch=(
            maximum_samples_per_publication_batch
        ),
        maximum_coefficient_rows_per_publication_batch=(
            maximum_coefficient_rows_per_publication_batch
        ),
        maximum_wave_population=maximum_wave_population,
        coefficient_row_bytes=coefficient_row_bytes,
    )
    slot_count = int(decoding.slot_demand_offsets.numel() - 1)
    storage = tuple(
        compile_avc_program_storage(
            corpus,
            select_video_decode_slot(decoding, slot),
            nal_rows_per_packet=nal_rows_per_packet,
            entropy_lanes_per_packet=entropy_lanes_per_packet,
            program_rows_per_encoded_byte=program_rows_per_encoded_byte,
        )
        for slot in range(slot_count)
    )
    return DirectVideoSourcePlan(
        sampling=sampling,
        decoding=decoding,
        program_storage=_maximum_storage(storage),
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
        document_packet_ids=document_packet_ids,
        media_id=int(demand.demand_media_ids[0]),
    )


__all__ = [
    "DirectVideoSourcePlan",
    "DirectVideoResidentGroup",
    "compile_avc_program_storage",
    "compile_direct_video_source_plan",
    "select_direct_video_resident_group",
]
