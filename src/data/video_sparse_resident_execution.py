"""Execute one future-width AVC program into reusable sparse samples."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import compile_avc_moment_demand_out
from .video_serial_pipeline import stage_access_unit_demand
from .video_serial_ring import (
    AvcSerialProgramRing,
    AvcScheduledVideoProgram,
    StagedAvcSerialProgram,
    await_avc_serial_program,
    release_avc_serial_program,
    replace_avc_serial_program_ring_slot,
    required_avc_serial_slot_properties,
)
from .video_source_plan import DirectVideoResidentGroup
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_decode import (
    AvcSparseSampleWorkspace,
    AvcSparseSampleProgram,
    allocate_avc_sparse_sample_workspace,
    reconstruct_avc_sparse_sample_program_out,
)
from .video_sparse_resident_workspace import (
    VideoResidentQueryWorkspace,
    allocate_video_resident_query_workspace,
)


class VideoResidentSampleGroup(NamedTuple):
    plan: DirectVideoResidentGroup
    query: VideoResidentQueryWorkspace
    staged_program: StagedAvcSerialProgram
    program: AvcScheduledVideoProgram
    execution: AvcSparseSampleWorkspace
    samples: AvcSparseSampleProgram
    query_status: torch.Tensor
    direct_prediction_status: torch.Tensor
    schedule_status: torch.Tensor


def stage_video_resident_sample_group(
    group: DirectVideoResidentGroup,
    *,
    ring: AvcSerialProgramRing,
    corpus: DirectVideoCorpus,
    descriptors: torch.Tensor,
    stream: torch.cuda.Stream,
    ring_slot: int,
    packet_capacity: int,
    macroblocks_per_packet: int,
    maximum_macroblock_height: int,
    maximum_macroblock_width: int,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    contribution_rows_per_macroblock_scale: int,
) -> tuple[VideoResidentSampleGroup, AvcSerialProgramRing]:
    """Issue one compiled group without waiting for host-visible status."""

    media_id = group.media_id
    image_height = int(corpus.image_sizes[media_id, 0])
    image_width = int(corpus.image_sizes[media_id, 1])
    reference = torch.empty((), dtype=torch.float32, device=stream.device)
    query = allocate_video_resident_query_workspace(
        reference,
        document_count=group.sample_ids.numel(),
        packet_count=packet_capacity,
        image_height=image_height,
        image_width=image_width,
        coefficient_budget=coefficient_budget,
        scale_count=scale_count,
        target_coarsest_dimension=target_coarsest_dimension,
        minimum_levels=minimum_levels,
        cells_per_brick=cells_per_brick,
        contribution_rows_per_macroblock_scale=(
            contribution_rows_per_macroblock_scale
        ),
    )
    query.sample_ids.copy_(group.sample_ids, non_blocking=True)
    query.document_packet_ids.copy_(
        group.document_packet_ids, non_blocking=True
    )
    query.packet_image_sizes.fill_(0)
    query.packet_image_sizes[:, 0].fill_(image_height)
    query.packet_image_sizes[:, 1].fill_(image_width)
    publication = compile_avc_moment_demand_out(
        query.queries,
        image_sizes=query.image_sizes,
        levels=query.levels,
        document_packet_ids=query.document_packet_ids,
        active_document_count=query.active_document_count,
        active_scale_count=query.active_scale_count,
        work_group_ids=query.work_group_ids,
        work_local_units=query.work_local_units,
        publish_topology=query.publish_topology,
        topology_macroblocks_per_packet=macroblocks_per_packet,
    )
    staged_program = stage_access_unit_demand(
        ring,
        descriptors,
        corpus.media,
        group.demand,
        corpus.device_sequence_values[media_id],
        corpus.device_picture_values[media_id],
        corpus.indices[media_id].nal_length_size,
        publication,
        ring_slot,
    )
    program = await_avc_serial_program(ring, staged_program, stream)
    execution = allocate_avc_sparse_sample_workspace(
        program,
        query.queries,
        packet_capacity=packet_capacity,
        macroblocks_per_packet=macroblocks_per_packet,
        maximum_macroblock_height=maximum_macroblock_height,
        maximum_macroblock_width=maximum_macroblock_width,
        demand_capacity=group.demand.demand_access_unit_offsets.numel() - 1,
    )
    samples = reconstruct_avc_sparse_sample_program_out(
        program,
        query.queries,
        query.packet_image_sizes,
        corpus.device_picture_values[media_id],
        execution,
    )
    return (
        VideoResidentSampleGroup(
            plan=group,
            query=query,
            staged_program=staged_program,
            program=program,
            execution=execution,
            samples=samples,
            query_status=query.queries.relation.status,
            direct_prediction_status=execution.direct_prediction_status,
            schedule_status=execution.schedule.status,
        ),
        ring,
    )


def resolve_video_resident_sample_group(
    resident: VideoResidentSampleGroup,
    *,
    ring: AvcSerialProgramRing,
    corpus: DirectVideoCorpus,
    descriptors: torch.Tensor,
    stream: torch.cuda.Stream,
    ring_slot: int,
    macroblocks_per_packet: int,
    maximum_macroblock_width: int,
) -> tuple[VideoResidentSampleGroup, AvcSerialProgramRing]:
    """Resolve rare physical growth after an asynchronously issued group."""

    required = required_avc_serial_slot_properties(
        ring, resident.staged_program
    )
    while required is not None:
        stream.synchronize()
        ring = replace_avc_serial_program_ring_slot(
            ring,
            resident.query.sample_ids,
            ring_slot,
            properties=required,
            maximum_macroblock_width=maximum_macroblock_width,
            topology_macroblocks_per_packet=macroblocks_per_packet,
        )
        plan = resident.plan
        media_id = plan.media_id
        publication = compile_avc_moment_demand_out(
            resident.query.queries,
            image_sizes=resident.query.image_sizes,
            levels=resident.query.levels,
            document_packet_ids=resident.query.document_packet_ids,
            active_document_count=resident.query.active_document_count,
            active_scale_count=resident.query.active_scale_count,
            work_group_ids=resident.query.work_group_ids,
            work_local_units=resident.query.work_local_units,
            publish_topology=resident.query.publish_topology,
            topology_macroblocks_per_packet=macroblocks_per_packet,
        )
        staged_program = stage_access_unit_demand(
            ring,
            descriptors,
            corpus.media,
            plan.demand,
            corpus.device_sequence_values[media_id],
            corpus.device_picture_values[media_id],
            corpus.indices[media_id].nal_length_size,
            publication,
            ring_slot,
        )
        program = await_avc_serial_program(ring, staged_program, stream)
        samples = reconstruct_avc_sparse_sample_program_out(
            program,
            resident.query.queries,
            resident.query.packet_image_sizes,
            corpus.device_picture_values[media_id],
            resident.execution,
        )
        resident = resident._replace(
            staged_program=staged_program,
            program=program,
            samples=samples,
        )
        required = required_avc_serial_slot_properties(ring, staged_program)
    return resident, ring


def release_video_resident_sample_group(
    group: VideoResidentSampleGroup,
    ring: AvcSerialProgramRing,
    stream: torch.cuda.Stream,
) -> None:
    release_avc_serial_program(ring, group.staged_program, stream)


__all__ = [
    "VideoResidentSampleGroup",
    "release_video_resident_sample_group",
    "resolve_video_resident_sample_group",
    "stage_video_resident_sample_group",
]
