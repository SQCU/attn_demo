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


def _compile_program_slot_ids(
    access_unit_counts: torch.Tensor,
    media_ids: torch.Tensor,
    *,
    maximum_access_units_per_slot: int,
    maximum_demands_per_slot: int,
    resident_entropy_lanes: int,
    resident_reconstruction_blocks: int,
    reconstruction_blocks_per_demand: int,
) -> torch.Tensor:
    """Next-fit whole causal demands into kernel-saturating program slots."""

    slot_ids = torch.empty_like(access_unit_counts)
    slot = 0
    slot_access_units = 0
    slot_demands = 0
    slot_media = -1
    for demand, access_units_value in enumerate(access_unit_counts.tolist()):
        access_units = int(access_units_value)
        media = int(media_ids[demand])
        if access_units > maximum_access_units_per_slot:
            raise ValueError("one causal video demand exceeds program capacity")
        saturated = (
            slot_access_units >= resident_entropy_lanes
            and slot_demands * reconstruction_blocks_per_demand
            >= resident_reconstruction_blocks
        )
        over_capacity = (
            slot_access_units + access_units
            > maximum_access_units_per_slot
            or slot_demands + 1 > maximum_demands_per_slot
        )
        if slot_demands > 0 and (
            media != slot_media or saturated or over_capacity
        ):
            slot += 1
            slot_access_units = 0
            slot_demands = 0
        if slot_demands == 0:
            slot_media = media
        slot_ids[demand] = slot
        slot_access_units += access_units
        slot_demands += 1
    return slot_ids


def _compile_publication_batch_ids(
    program_slot_ids: torch.Tensor,
    coefficient_budgets: torch.Tensor,
    *,
    maximum_samples_per_batch: int,
    maximum_coefficient_rows_per_batch: int,
) -> torch.Tensor:
    """Pack sample work without splitting or replaying its resident program."""

    order = torch.argsort(program_slot_ids, stable=True)
    batch_ids = torch.empty_like(program_slot_ids)
    batch = -1
    current_program = -1
    batch_samples = 0
    batch_coefficients = 0
    for sample_value in order.tolist():
        sample = int(sample_value)
        program = int(program_slot_ids[sample])
        coefficients = int(coefficient_budgets[sample])
        if coefficients > maximum_coefficient_rows_per_batch:
            raise ValueError("one video sample exceeds publication capacity")
        new_program = program != current_program
        over_capacity = (
            batch_samples + 1 > maximum_samples_per_batch
            or batch_coefficients + coefficients
            > maximum_coefficient_rows_per_batch
        )
        if batch < 0 or new_program or over_capacity:
            batch += 1
            current_program = program
            batch_samples = 0
            batch_coefficients = 0
        batch_ids[sample] = batch
        batch_samples += 1
        batch_coefficients += coefficients
    return batch_ids


def _merge_program_slots_across_presentation_batches(
    sample_slot_ids: torch.Tensor,
    batch_offsets: torch.Tensor,
) -> torch.Tensor:
    """Keep every model batch inside one resident decode program."""

    slot_count = int(sample_slot_ids.max()) + 1
    batch_counts = torch.diff(batch_offsets)
    batch_ids = torch.arange(
        batch_counts.numel(), dtype=torch.int64
    ).repeat_interleave(batch_counts)
    batch_minima = torch.full(
        (batch_counts.numel(),), slot_count, dtype=torch.int64
    )
    batch_maxima = torch.zeros(batch_counts.numel(), dtype=torch.int64)
    batch_minima.scatter_reduce_(
        0,
        batch_ids,
        sample_slot_ids,
        reduce="amin",
        include_self=True,
    )
    batch_maxima.scatter_reduce_(
        0,
        batch_ids,
        sample_slot_ids,
        reduce="amax",
        include_self=True,
    )
    interval_delta = torch.zeros(slot_count + 1, dtype=torch.int64)
    interval_delta.scatter_add_(
        0, batch_minima, torch.ones_like(batch_minima)
    )
    interval_delta.scatter_add_(
        0, batch_maxima, -torch.ones_like(batch_maxima)
    )
    joined_boundaries = torch.cumsum(interval_delta, dim=0)[:-2] > 0
    slot_mapping = torch.zeros(slot_count, dtype=torch.int64)
    if slot_count > 1:
        torch.cumsum(
            torch.logical_not(joined_boundaries).to(torch.int64),
            dim=0,
            out=slot_mapping[1:],
        )
    return slot_mapping[sample_slot_ids]


def compile_video_decode_schedule(
    schedule: VideoSamplingSchedule,
    media: VideoSerialMediaRelation,
    coefficient_budgets: torch.Tensor,
    machine: VideoDecodeMachineProperties,
    *,
    maximum_access_units_per_slot: int,
    maximum_demands_per_slot: int,
    maximum_samples_per_publication_batch: int,
    maximum_coefficient_rows_per_publication_batch: int,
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
        maximum_access_units_per_slot,
        maximum_demands_per_slot,
        maximum_samples_per_publication_batch,
        maximum_coefficient_rows_per_publication_batch,
        maximum_wave_population,
        coefficient_row_bytes,
        machine.resident_entropy_lanes,
        machine.resident_reconstruction_blocks,
        machine.maximum_reconstruction_cluster_blocks,
    )
    if any(value < 1 for value in bounds):
        raise ValueError("compiled video bounds must be positive")

    natural_demand = compile_access_unit_demand(schedule,media)
    natural_lengths = torch.diff(natural_demand.demand_access_unit_offsets)
    reconstruction_blocks_per_demand = min(
        maximum_wave_population,
        machine.maximum_reconstruction_cluster_blocks,
    )
    natural_slot_ids = _compile_program_slot_ids(
        natural_lengths,
        natural_demand.demand_media_ids,
        maximum_access_units_per_slot=maximum_access_units_per_slot,
        maximum_demands_per_slot=maximum_demands_per_slot,
        resident_entropy_lanes=machine.resident_entropy_lanes,
        resident_reconstruction_blocks=machine.resident_reconstruction_blocks,
        reconstruction_blocks_per_demand=reconstruction_blocks_per_demand,
    )
    sample_slot_ids = natural_slot_ids[
        natural_demand.sampled_demand_ids
    ]
    sample_slot_ids = _merge_program_slots_across_presentation_batches(
        sample_slot_ids,
        schedule.batch_offsets,
    )
    demand = compile_access_unit_demand(schedule,media,sample_slot_ids)
    demand_slot_ids = demand.demand_group_ids
    slot_count = int(demand_slot_ids[-1]) + 1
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
    publication_batch_ids = _compile_publication_batch_ids(
        sample_slot_ids,
        coefficient_budgets.reshape(-1),
        maximum_samples_per_batch=maximum_samples_per_publication_batch,
        maximum_coefficient_rows_per_batch=(
            maximum_coefficient_rows_per_publication_batch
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
