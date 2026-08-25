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
from .video_sparse_brick_schedule import (
    CompiledVideoSparseBrickSchedule,
    compile_video_sparse_brick_schedule,
)
from .ztc_rejection import CompiledRejectionOperands


class DirectVideoResidentGroup(NamedTuple):
    """One resident program and every future sample which consumes it."""

    program_slot: int
    sample_rows: torch.Tensor
    sample_ids: torch.Tensor
    levels: torch.Tensor
    demand: VideoAccessUnitDemand
    encoded: EncodedAccessUnitDemand
    document_packet_ids: torch.Tensor
    media_id: int
    first_publication_batch: int
    publication_count: int


class DirectVideoPublicationRelation(NamedTuple):
    """Contiguous pinned columns consumed by publication execution."""

    sample_ids: torch.Tensor
    levels: torch.Tensor
    program_rows: torch.Tensor
    document_packet_ids: torch.Tensor
    sampled_packet_ids: torch.Tensor
    rejection_w_own: torch.Tensor
    rejection_w_sibling_deviation: torch.Tensor
    rejection_w_concentration: torch.Tensor
    rejection_budget: torch.Tensor
    rejection_tiebreak_seed: torch.Tensor


class DirectVideoSourcePlan(NamedTuple):
    """One future identity relation plus its resident storage envelope."""

    sampling: VideoSamplingSchedule
    decoding: CompiledVideoDecodeSchedule
    encoded: EncodedAccessUnitPlan
    program_storage: torch.Tensor
    rejection: CompiledRejectionOperands
    bricks: CompiledVideoSparseBrickSchedule
    scale_count: int
    resident_groups: tuple[DirectVideoResidentGroup, ...]
    publication: DirectVideoPublicationRelation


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
    machine: VideoDecodeMachineProperties,
) -> torch.Tensor:
    """Compile grammar-bounded program arenas over the exact packet demand."""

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
    one = torch.ones_like(packet_counts)
    topology_rows = packet_counts * (
        corpus.maximum_macroblock_width
        * corpus.maximum_macroblock_height
    )
    nal_rows = torch.maximum(packet_counts * nal_rows_per_packet, one)
    entropy_lanes = torch.maximum(
        packet_counts * entropy_lanes_per_packet, nal_rows
    )
    page_slack = entropy_lanes * (machine.program_page_rows - 1)
    encoded_bits = byte_counts * 8
    macroblock_rows = topology_rows
    prediction_rows = (
        topology_rows * machine.maximum_predictions_per_macroblock
    )
    transform_rows = torch.minimum(
        topology_rows * machine.maximum_transforms_per_macroblock,
        encoded_bits,
    )
    coefficient_rows = torch.minimum(
        topology_rows * machine.maximum_coefficients_per_macroblock,
        encoded_bits,
    )
    row_widths = torch.stack(
        (
            macroblock_rows,
            prediction_rows,
            transform_rows,
            coefficient_rows,
        ),
        dim=1,
    ) + page_slack[:, None]
    row_widths = torch.maximum(row_widths, one[:, None])
    return torch.stack(
        (
            torch.maximum(byte_counts, one),
            torch.maximum(packet_counts, one),
            nal_rows,
            entropy_lanes,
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
    rejection: CompiledRejectionOperands,
    machine: VideoDecodeMachineProperties,
    *,
    population_stride: int,
    decode_span: int,
    sampling_seed: int,
    program_window_documents: int,
    publication_window_documents: int,
    coefficient_row_bytes: int,
    nal_rows_per_packet: int,
    entropy_lanes_per_packet: int,
    maximum_scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
) -> DirectVideoSourcePlan:
    """Compile identities, execution width, and the exact ring envelope."""

    sampling = compile_video_sampling_schedule(
        sample_ids,
        corpus.catalog,
        population_stride=population_stride,
        decode_span=decode_span,
        sampling_seed=sampling_seed,
    )
    selected_image_sizes = corpus.image_sizes[sampling.media_indices]
    ratios = torch.div(
        selected_image_sizes.amin(dim=1),
        target_coarsest_dimension,
        rounding_mode="floor",
    ).clamp_min(1)
    sample_levels = torch.floor(
        torch.log2(ratios.to(torch.float64))
    ).to(torch.int64).clamp_min(minimum_levels)
    decoding = compile_video_decode_schedule(
        sampling,
        corpus.media,
        rejection.budget,
        machine,
        program_window_documents=program_window_documents,
        publication_window_documents=publication_window_documents,
        coefficient_row_bytes=coefficient_row_bytes,
    )
    encoded = compile_encoded_access_unit_plan(corpus.media, decoding)
    storage = compile_avc_program_storage_relation(
        corpus,
        decoding,
        nal_rows_per_packet=nal_rows_per_packet,
        entropy_lanes_per_packet=entropy_lanes_per_packet,
        machine=machine,
    )
    bricks = compile_video_sparse_brick_schedule(
        selected_image_sizes,
        sample_levels,
        rejection.budget,
        decoding,
        maximum_scale_count=maximum_scale_count,
        cells_per_brick=cells_per_brick,
        program_document_stride=program_window_documents,
        publication_document_stride=publication_window_documents,
    )
    demand = decoding.demand
    sample_document_packet_ids = (
        demand.demand_access_unit_offsets[demand.sampled_demand_ids]
        + demand.sampled_packet_ids
        - demand.demand_keyframe_packets[demand.sampled_demand_ids]
    )
    resident_groups = tuple(
        _compile_direct_video_resident_group(
            sampling,
            decoding,
            encoded,
            sample_levels,
            sample_document_packet_ids,
            slot,
        )
        for slot in range(decoding.program_properties.sample_counts.numel())
    )
    publication_rows = decoding.publication_sample_rows
    publication_columns = (
        sampling.sample_ids[publication_rows],
        sample_levels[publication_rows],
        decoding.sample_program_rows[publication_rows],
        sample_document_packet_ids[publication_rows],
        demand.sampled_packet_ids[publication_rows],
        rejection.w_own[publication_rows],
        rejection.w_sibling_deviation[publication_rows],
        rejection.w_concentration[publication_rows],
        rejection.budget[publication_rows],
        rejection.tiebreak_seed[publication_rows],
    )
    publication_columns = tuple(
        column.pin_memory() for column in publication_columns
    )
    return DirectVideoSourcePlan(
        sampling=sampling,
        decoding=decoding,
        encoded=encoded,
        program_storage=storage,
        rejection=rejection,
        bricks=bricks,
        scale_count=maximum_scale_count,
        resident_groups=resident_groups,
        publication=DirectVideoPublicationRelation(*publication_columns),
    )


def _compile_direct_video_resident_group(
    sampling: VideoSamplingSchedule,
    decoding: CompiledVideoDecodeSchedule,
    encoded: EncodedAccessUnitPlan,
    sample_levels: torch.Tensor,
    sample_document_packet_ids: torch.Tensor,
    slot: int,
) -> DirectVideoResidentGroup:
    """Construct one immutable resident relation during plan compilation."""

    sample_rows = select_video_decode_slot_sample_rows(decoding, slot)
    demand = select_video_decode_slot(decoding, slot)
    columns = (
        sample_rows,
        sampling.sample_ids[sample_rows],
        sample_levels[sample_rows],
        sample_document_packet_ids[sample_rows],
    )
    columns = tuple(column.pin_memory() for column in columns)
    publications = decoding.sample_publication_batch_ids[sample_rows]
    return DirectVideoResidentGroup(
        program_slot=slot,
        sample_rows=columns[0],
        sample_ids=columns[1],
        levels=columns[2],
        demand=demand,
        encoded=select_encoded_access_unit_demand(encoded, decoding, slot),
        document_packet_ids=columns[3],
        media_id=int(demand.demand_media_ids[0]),
        first_publication_batch=int(publications[0]),
        publication_count=int(publications[-1] - publications[0]) + 1,
    )


def select_direct_video_resident_group(
    plan: DirectVideoSourcePlan,
    slot: int,
) -> DirectVideoResidentGroup:
    """Project one compiled resident slot without rebuilding its demand."""

    return plan.resident_groups[slot]


__all__ = [
    "DirectVideoSourcePlan",
    "DirectVideoResidentGroup",
    "DirectVideoPublicationRelation",
    "compile_avc_program_storage_relation",
    "compile_avc_double_buffer_storage",
    "compile_direct_video_source_plan",
    "select_avc_program_storage",
    "select_direct_video_resident_group",
]
