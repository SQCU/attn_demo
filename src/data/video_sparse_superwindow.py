"""Compile one future video program into one reusable sparse sample relation."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import compile_avc_sample_demand_out
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_decode import (
    AvcSparseReferenceWorkspace,
    AvcSparseSampleProgram,
    AvcSparseSampleWorkspace,
    allocate_avc_sparse_reference_workspace,
    allocate_avc_sparse_sample_workspace,
    prepare_avc_sparse_reference_program_out,
    reconstruct_avc_sparse_sample_program_out,
)
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_sparse_query_workspace import (
    VideoSparseQueryWorkspace,
    allocate_video_sparse_sample_demand_workspace,
)


class VideoSparseSampleSuperwindow(NamedTuple):
    """A resident program plus the keyed samples shared by its publications."""

    program_slot: int
    query: VideoSparseQueryWorkspace
    reference: AvcSparseReferenceWorkspace
    workspace: AvcSparseSampleWorkspace
    samples: AvcSparseSampleProgram
    active_demand_count: torch.Tensor


def stage_video_sparse_sample_superwindow(
    resident: VideoResidentProgramGroup,
    corpus: DirectVideoCorpus,
    *,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    packet_capacity: int,
    document_capacity: int,
    prior: VideoSparseSampleSuperwindow | None = None,
) -> VideoSparseSampleSuperwindow:
    """Reconstruct the union demanded by every document in one program slot."""

    media_id = resident.plan.media_id
    image_height = int(corpus.image_sizes[media_id, 0])
    image_width = int(corpus.image_sizes[media_id, 1])
    document_count = resident.plan.sample_ids.numel()
    reference = resident.program.decoded.topology.macroblocks
    query = (
        allocate_video_sparse_sample_demand_workspace(
            reference,
            document_count=document_capacity,
            packet_count=packet_capacity,
            image_height=image_height,
            image_width=image_width,
            coefficient_budget=coefficient_budget,
            scale_count=scale_count,
            target_coarsest_dimension=target_coarsest_dimension,
            minimum_levels=minimum_levels,
            cells_per_brick=cells_per_brick,
        )
        if prior is None
        else prior.query
    )
    query.active_document_count.fill_(document_count)
    query.sample_ids[:document_count].copy_(
        resident.plan.sample_ids, non_blocking=True
    )
    query.document_packet_ids[:document_count].copy_(
        resident.plan.document_packet_ids, non_blocking=True
    )
    query.packet_image_sizes[:, 0].fill_(image_height)
    query.packet_image_sizes[:, 1].fill_(image_width)
    compile_avc_sample_demand_out(
        query.queries,
        image_sizes=query.image_sizes,
        levels=query.levels,
        document_packet_ids=query.document_packet_ids,
        active_document_count=query.active_document_count,
        active_scale_count=query.active_scale_count,
        work_group_ids=query.work.group_ids,
        work_local_units=query.work.local_units,
        publish_topology=query.publish_topology,
        topology_macroblocks_per_packet=(
            corpus.maximum_macroblock_width
            * corpus.maximum_macroblock_height
        ),
    )
    reference_workspace = (
        allocate_avc_sparse_reference_workspace(
            resident.program,
            demand_capacity=(
                resident.program.demand_access_unit_offsets.shape[0] - 1
            ),
        )
        if prior is None
        else prior.reference
    )
    references = prepare_avc_sparse_reference_program_out(
        resident.program, reference_workspace
    )
    workspace = (
        allocate_avc_sparse_sample_workspace(
            query.queries,
            packet_capacity=packet_capacity,
            macroblocks_per_packet=(
                corpus.maximum_macroblock_width
                * corpus.maximum_macroblock_height
            ),
            maximum_macroblock_height=corpus.maximum_macroblock_height,
            maximum_macroblock_width=corpus.maximum_macroblock_width,
            demand_capacity=(
                resident.program.demand_access_unit_offsets.shape[0] - 1
            ),
        )
        if prior is None
        else prior.workspace
    )
    active_demand_count = (
        torch.tensor(
            resident.program.demand_access_unit_offsets.shape[0] - 1,
            dtype=torch.int64,
            device=reference.device,
        )
        if prior is None
        else prior.active_demand_count
    )
    offsets = resident.program.demand_access_unit_offsets
    samples = reconstruct_avc_sparse_sample_program_out(
        resident.program,
        query.queries,
        offsets[:-1],
        offsets[1:],
        active_demand_count,
        query.packet_image_sizes,
        corpus.device_picture_values[media_id],
        references,
        workspace,
    )
    return VideoSparseSampleSuperwindow(
        program_slot=resident.plan.program_slot,
        query=query,
        reference=reference_workspace,
        workspace=workspace,
        samples=samples,
        active_demand_count=active_demand_count,
    )


__all__ = [
    "VideoSparseSampleSuperwindow",
    "stage_video_sparse_sample_superwindow",
]
