"""Compile future video samples into bounded accelerator execution relations."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_sampling_schedule import VideoSamplingSchedule
from .video_serial_schedule import (
    VideoAccessUnitDemand,
    VideoSerialMediaRelation,
    compile_access_unit_demand,
)


class VideoDecodeMachineProperties(NamedTuple):
    """Kernel-derived resident widths for one accelerator."""

    resident_entropy_lanes: int
    resident_reconstruction_blocks: int
    maximum_reconstruction_cluster_blocks: int


class VideoProgramSlotProperties(NamedTuple):
    """Exact byte-program work and hardware fill of every resident slot."""

    demand_counts: torch.Tensor
    access_unit_counts: torch.Tensor
    maximum_causal_depths: torch.Tensor
    entropy_lane_fill: torch.Tensor
    parallel_reconstruction_blocks: torch.Tensor
    reconstruction_block_fill: torch.Tensor


class VideoPublicationBatchProperties(NamedTuple):
    """Exact sample and sparse-coefficient work of every publication batch."""

    sample_counts: torch.Tensor
    coefficient_counts: torch.Tensor
    coefficient_bytes: torch.Tensor


class CompiledVideoDecodeSchedule(NamedTuple):
    """Separate resident-program and coefficient-publication schedules."""

    demand: VideoAccessUnitDemand
    demand_slot_ids: torch.Tensor
    sample_program_rows: torch.Tensor
    slot_demand_offsets: torch.Tensor
    slot_access_unit_offsets: torch.Tensor
    sample_publication_batch_ids: torch.Tensor
    publication_sample_rows: torch.Tensor
    publication_sample_offsets: torch.Tensor
    program_properties: VideoProgramSlotProperties
    publication_properties: VideoPublicationBatchProperties


def query_video_decode_machine_properties(
    reference: torch.Tensor,
) -> VideoDecodeMachineProperties:
    """Read resource bounds from the actual registered kernels and device."""

    return VideoDecodeMachineProperties(
        resident_entropy_lanes=int(
            torch.ops.attn_demo_video_cuda.avc_program_entropy_resident_lanes(
                reference
            )
        ),
        resident_reconstruction_blocks=int(
            torch.ops.attn_demo_video_cuda
            .avc_sparse_sample_reconstruction_worker_blocks(reference)
        ),
        maximum_reconstruction_cluster_blocks=int(
            torch.ops.attn_demo_video_cuda
            .avc_sparse_sample_reconstruction_cluster_blocks(reference)
        ),
    )


def _segment_offsets(counts: torch.Tensor) -> torch.Tensor:
    offsets = torch.empty(counts.shape[0] + 1, dtype=torch.int64)
    offsets[0] = 0
    torch.cumsum(counts, dim=0, out=offsets[1:])
    return offsets


def _compile_publication_batch_ids(
    program_slot_ids: torch.Tensor,
    coefficient_budgets: torch.Tensor,
    *,
    maximum_samples_per_batch: int,
    maximum_coefficient_rows_per_batch: int,
) -> torch.Tensor:
    """Compile program-local fixed-capacity groups by sort/scan/scatter."""

    maximum_budget = int(coefficient_budgets.max())
    if maximum_budget > maximum_coefficient_rows_per_batch:
        raise ValueError("one video sample exceeds publication capacity")
    documents_per_batch = min(
        maximum_samples_per_batch,
        maximum_coefficient_rows_per_batch // max(maximum_budget, 1),
    )
    order = torch.argsort(program_slot_ids, stable=True)
    ordered_programs = program_slot_ids[order]
    positions = torch.arange(order.numel(), dtype=torch.int64)
    program_starts = torch.where(
        torch.cat((torch.ones(1, dtype=torch.bool),
                   ordered_programs[1:] != ordered_programs[:-1])),
        positions,
        torch.zeros_like(positions),
    ).cummax(0).values
    program_local_rows = positions - program_starts
    groups_per_program = (
        order.numel() + documents_per_batch - 1
    ) // documents_per_batch
    ordered_keys = (
        ordered_programs * groups_per_program
        + torch.div(
            program_local_rows, documents_per_batch, rounding_mode="floor"
        )
    )
    _keys, ordered_batch_ids = torch.unique(
        ordered_keys, sorted=True, return_inverse=True
    )
    batch_ids = torch.empty_like(program_slot_ids)
    batch_ids[order] = ordered_batch_ids
    return batch_ids


def compile_video_decode_schedule(
    schedule: VideoSamplingSchedule,
    media: VideoSerialMediaRelation,
    coefficient_budgets: torch.Tensor,
    machine: VideoDecodeMachineProperties,
    *,
    program_window_documents: int,
    publication_window_documents: int,
    maximum_wave_population: int,
    coefficient_row_bytes: int,
) -> CompiledVideoDecodeSchedule:
    """Lower one future PDF without conflating decode and sample batches."""

    if coefficient_budgets.device.type != "cpu":
        raise TypeError("video decode compilation consumes CPU budget operands")
    if coefficient_budgets.dtype != torch.int64:
        raise TypeError("video coefficient budgets must be int64")
    if coefficient_budgets.numel() != schedule.sample_ids.numel():
        raise ValueError("every scheduled sample requires one coefficient budget")
    bounds = (
        program_window_documents,
        publication_window_documents,
        maximum_wave_population,
        coefficient_row_bytes,
        machine.resident_entropy_lanes,
        machine.resident_reconstruction_blocks,
        machine.maximum_reconstruction_cluster_blocks,
    )
    if any(value < 1 for value in bounds):
        raise ValueError("compiled video bounds must be positive")

    reconstruction_blocks_per_demand = min(
        maximum_wave_population,
        machine.maximum_reconstruction_cluster_blocks,
    )
    sample_count = schedule.sample_ids.numel()
    decode_order = schedule.decode_order
    ordered_media = schedule.media_indices[decode_order]
    ordered_positions = torch.arange(sample_count, dtype=torch.int64)
    media_starts = torch.where(
        torch.cat(
            (
                torch.ones(1, dtype=torch.bool),
                ordered_media[1:] != ordered_media[:-1],
            )
        ),
        ordered_positions,
        torch.zeros_like(ordered_positions),
    ).cummax(0).values
    media_local_rows = ordered_positions - media_starts
    maximum_programs_per_media = (
        sample_count + program_window_documents - 1
    ) // program_window_documents
    ordered_program_keys = (
        ordered_media * maximum_programs_per_media
        + torch.div(
            media_local_rows,
            program_window_documents,
            rounding_mode="floor",
        )
    )
    _program_keys, ordered_program_ids = torch.unique(
        ordered_program_keys, sorted=True, return_inverse=True
    )
    sample_program_ids = torch.empty_like(ordered_program_ids)
    sample_program_ids[decode_order] = ordered_program_ids
    demand = compile_access_unit_demand(
        schedule, media, sample_program_ids
    )
    _demand_keys, demand_slot_ids = torch.unique(
        demand.demand_group_ids, sorted=True, return_inverse=True
    )
    slot_count = _demand_keys.numel()
    demand_lengths = torch.diff(demand.demand_access_unit_offsets)
    slot_demand_counts = torch.bincount(
        demand_slot_ids,minlength=slot_count
    )
    slot_access_unit_counts = torch.zeros(slot_count,dtype=torch.int64)
    slot_access_unit_counts.scatter_add_(0,demand_slot_ids,demand_lengths)
    slot_maximum_causal_depths = torch.zeros(slot_count,dtype=torch.int64)
    slot_maximum_causal_depths.scatter_reduce_(
        0,demand_slot_ids,demand_lengths,reduce="amax",include_self=True
    )
    parallel_blocks = slot_demand_counts * reconstruction_blocks_per_demand

    sample_slot_ids = demand_slot_ids[demand.sampled_demand_ids]
    sample_program_order = torch.argsort(sample_slot_ids, stable=True)
    ordered_program_ids = sample_slot_ids[sample_program_order]
    ordered_positions = torch.arange(sample_count, dtype=torch.int64)
    ordered_program_starts = torch.where(
        torch.cat(
            (
                torch.ones(1, dtype=torch.bool),
                ordered_program_ids[1:] != ordered_program_ids[:-1],
            )
        ),
        ordered_positions,
        torch.zeros_like(ordered_positions),
    ).cummax(0).values
    sample_program_rows = torch.empty_like(sample_slot_ids)
    sample_program_rows[sample_program_order] = (
        ordered_positions - ordered_program_starts
    )
    publication_batch_ids = _compile_publication_batch_ids(
        sample_slot_ids,
        coefficient_budgets.reshape(-1),
        maximum_samples_per_batch=publication_window_documents,
        maximum_coefficient_rows_per_batch=(
            publication_window_documents * int(coefficient_budgets.max())
        ),
    )
    publication_count = int(publication_batch_ids.max()) + 1
    publication_sample_counts = torch.bincount(
        publication_batch_ids,minlength=publication_count
    )
    publication_coefficient_counts = torch.zeros(
        publication_count,dtype=torch.int64
    )
    publication_coefficient_counts.scatter_add_(
        0,publication_batch_ids,coefficient_budgets.reshape(-1)
    )
    publication_sample_rows = torch.argsort(
        publication_batch_ids,stable=True
    )
    return CompiledVideoDecodeSchedule(
        demand=demand,
        demand_slot_ids=demand_slot_ids,
        sample_program_rows=sample_program_rows,
        slot_demand_offsets=_segment_offsets(slot_demand_counts),
        slot_access_unit_offsets=_segment_offsets(slot_access_unit_counts),
        sample_publication_batch_ids=publication_batch_ids,
        publication_sample_rows=publication_sample_rows,
        publication_sample_offsets=_segment_offsets(publication_sample_counts),
        program_properties=VideoProgramSlotProperties(
            demand_counts=slot_demand_counts,
            access_unit_counts=slot_access_unit_counts,
            maximum_causal_depths=slot_maximum_causal_depths,
            entropy_lane_fill=(
                slot_access_unit_counts.to(torch.float64)
                / machine.resident_entropy_lanes
            ),
            parallel_reconstruction_blocks=parallel_blocks,
            reconstruction_block_fill=(
                parallel_blocks.to(torch.float64)
                / machine.resident_reconstruction_blocks
            ),
        ),
        publication_properties=VideoPublicationBatchProperties(
            sample_counts=publication_sample_counts,
            coefficient_counts=publication_coefficient_counts,
            coefficient_bytes=(
                publication_coefficient_counts * coefficient_row_bytes
            ),
        ),
    )


def select_video_decode_slot(
    schedule: CompiledVideoDecodeSchedule,
    slot: int,
) -> VideoAccessUnitDemand:
    """Return one resident program slot without changing demand identity."""

    demand_begin = int(schedule.slot_demand_offsets[slot])
    demand_terminal = int(schedule.slot_demand_offsets[slot + 1])
    unit_begin = int(schedule.slot_access_unit_offsets[slot])
    unit_terminal = int(schedule.slot_access_unit_offsets[slot + 1])
    demand = schedule.demand
    sampled_rows = select_video_decode_slot_sample_rows(schedule, slot)
    return VideoAccessUnitDemand(
        sampled_media_ids=demand.sampled_media_ids[sampled_rows],
        sampled_packet_ids=demand.sampled_packet_ids[sampled_rows],
        sampled_demand_ids=(
            demand.sampled_demand_ids[sampled_rows] - demand_begin
        ),
        demand_group_ids=demand.demand_group_ids[
            demand_begin:demand_terminal
        ],
        demand_media_ids=demand.demand_media_ids[
            demand_begin:demand_terminal
        ],
        demand_keyframe_packets=demand.demand_keyframe_packets[
            demand_begin:demand_terminal
        ],
        demand_terminal_packets=demand.demand_terminal_packets[
            demand_begin:demand_terminal
        ],
        demand_access_unit_offsets=(
            demand.demand_access_unit_offsets[
                demand_begin:demand_terminal + 1
            ]
            - unit_begin
        ),
        access_unit_media_ids=demand.access_unit_media_ids[
            unit_begin:unit_terminal
        ],
        access_unit_packet_ids=demand.access_unit_packet_ids[
            unit_begin:unit_terminal
        ],
    )


def select_video_decode_slot_sample_rows(
    schedule: CompiledVideoDecodeSchedule,
    slot: int,
) -> torch.Tensor:
    """Return future sample rows backed by one resident program slot."""

    demand_begin = int(schedule.slot_demand_offsets[slot])
    demand_terminal = int(schedule.slot_demand_offsets[slot + 1])
    demand = schedule.demand
    return torch.nonzero(
        torch.logical_and(
            demand.sampled_demand_ids >= demand_begin,
            demand.sampled_demand_ids < demand_terminal,
        ),
        as_tuple=False,
    ).flatten()


def select_video_publication_batch(
    schedule: CompiledVideoDecodeSchedule,
    batch: int,
) -> torch.Tensor:
    """Return sample rows whose compact publication shares one batch."""

    begin = int(schedule.publication_sample_offsets[batch])
    terminal = int(schedule.publication_sample_offsets[batch + 1])
    return schedule.publication_sample_rows[begin:terminal]


__all__ = [
    "CompiledVideoDecodeSchedule",
    "VideoDecodeMachineProperties",
    "VideoProgramSlotProperties",
    "VideoPublicationBatchProperties",
    "compile_video_decode_schedule",
    "query_video_decode_machine_properties",
    "select_video_decode_slot",
    "select_video_decode_slot_sample_rows",
    "select_video_publication_batch",
]
