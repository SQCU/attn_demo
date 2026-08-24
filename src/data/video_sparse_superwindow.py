"""Resolve one future video program into its reusable reference relation."""

from __future__ import annotations

from typing import NamedTuple

from .video_sparse_decode import (
    AvcSparseReferenceWorkspace,
    AvcSparseSampleWorkspace,
    allocate_avc_sparse_reference_workspace,
    allocate_avc_sparse_sample_workspace,
    prepare_avc_sparse_reference_program_out,
    resolve_avc_sparse_samples_out,
)
from .video_sparse_brick_demand_workspace import (
    VideoSparseBrickDemandWorkspace,
    allocate_video_sparse_brick_demand_workspace,
    append_video_sparse_brick_demands_out,
    stage_video_sparse_brick_demand_operands_out,
)
from .video_sparse_demand import initialize_avc_sparse_demand_relation_out
from .video_sparse_sample_moments import (
    compile_avc_sparse_sample_moments_out,
)
from .video_sparse_resident_execution import VideoResidentProgramGroup


class VideoSparseProgramSuperwindow(NamedTuple):
    """One resident syntax, reference, demand, and reconstructed sample union."""

    program_slot: int
    reference: AvcSparseReferenceWorkspace
    samples: AvcSparseSampleWorkspace
    prefetch: VideoSparseBrickDemandWorkspace


def stage_video_sparse_program_superwindow(
    resident: VideoResidentProgramGroup,
    *,
    sample_capacity: int,
    document_capacity: int,
    packet_capacity: int,
    image_height: int,
    image_width: int,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    prior: VideoSparseProgramSuperwindow | None = None,
) -> VideoSparseProgramSuperwindow:
    """Resolve one future-width sample union before bounded publication."""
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
    del references
    samples = (
        allocate_avc_sparse_sample_workspace(
            resident.program.decoded.topology.macroblocks,
            unique_capacity=sample_capacity,
            demand_capacity=(
                resident.program.demand_access_unit_offsets.shape[0] - 1
            ),
            image_height=image_height,
            image_width=image_width,
        )
        if prior is None
        else prior.samples
    )
    if prior is not None:
        initialize_avc_sparse_demand_relation_out(
            samples.demand, samples.samples.states
        )
    prefetch = (
        allocate_video_sparse_brick_demand_workspace(
            resident.program.decoded.topology.macroblocks,
            document_capacity=document_capacity,
            packet_capacity=packet_capacity,
            image_height=image_height,
            image_width=image_width,
            coefficient_budget=coefficient_budget,
            scale_count=scale_count,
            target_coarsest_dimension=target_coarsest_dimension,
            minimum_levels=minimum_levels,
            cells_per_brick=cells_per_brick,
        )
        if prior is None
        else prior.prefetch
    )
    stage_video_sparse_brick_demand_operands_out(
        prefetch,
        resident.plan.document_packet_ids,
        image_height=image_height,
        image_width=image_width,
        scale_count=scale_count,
    )
    append_video_sparse_brick_demands_out(
        prefetch, samples.demand, resident.program.decoded.topology
    )
    resolve_avc_sparse_samples_out(
        resident.program,
        samples.demand,
        reference_workspace.references,
        prefetch.packet_image_sizes,
        samples,
    )
    compile_avc_sparse_sample_moments_out(
        samples.demand,
        samples.samples,
        prefetch.packet_image_sizes,
        samples.moments,
    )
    return VideoSparseProgramSuperwindow(
        program_slot=resident.plan.program_slot,
        reference=reference_workspace,
        samples=samples,
        prefetch=prefetch,
    )


__all__ = [
    "VideoSparseProgramSuperwindow",
    "stage_video_sparse_program_superwindow",
]
