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
    bind_video_sparse_brick_demand_workspace,
    stage_video_sparse_brick_demand_operands_out,
)
from .video_sparse_demand import initialize_avc_sparse_demand_relation_out
from .video_sparse_sample_moments import (
    compile_avc_sparse_sample_moments_out,
)
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_document_color import (
    AvcDocumentColorWorkspace,
    allocate_avc_document_color_workspace,
    compile_avc_document_color_transforms_out,
)


class VideoSparseProgramSuperwindow(NamedTuple):
    """One resident syntax, reference, demand, and reconstructed sample union."""

    program_slot: int
    reference: AvcSparseReferenceWorkspace
    samples: AvcSparseSampleWorkspace
    prefetch: VideoSparseBrickDemandWorkspace
    color: AvcDocumentColorWorkspace


def allocate_video_sparse_program_superwindow(
    resident: VideoResidentProgramGroup,
    *,
    sample_capacity: int,
    demand_capacity: int,
    document_capacity: int,
    packet_capacity: int,
    image_height: int,
    image_width: int,
    scale_count: int,
    cells_per_brick: int,
    unspecified_matrix_coefficients: int,
    unspecified_full_range: bool,
) -> VideoSparseProgramSuperwindow:
    """Allocate one physical program slot before any execution is issued."""

    reference_workspace = allocate_avc_sparse_reference_workspace(
        resident.program,
        demand_capacity=demand_capacity,
    )
    samples = allocate_avc_sparse_sample_workspace(
            resident.program.decoded.topology.macroblocks,
            unique_capacity=sample_capacity,
            demand_capacity=demand_capacity,
            image_height=image_height,
            image_width=image_width,
        )
    prefetch = allocate_video_sparse_brick_demand_workspace(
            resident.program.decoded.topology.macroblocks,
            document_capacity=document_capacity,
            packet_capacity=packet_capacity,
            scale_count=scale_count,
            cells_per_brick=cells_per_brick,
        )
    return VideoSparseProgramSuperwindow(
        program_slot=-1,
        reference=reference_workspace,
        samples=samples,
        prefetch=prefetch,
        color=allocate_avc_document_color_workspace(
            resident.program.decoded.topology.macroblocks,
            packet_capacity=packet_capacity,
            document_capacity=document_capacity,
            unspecified_matrix_coefficients=unspecified_matrix_coefficients,
            unspecified_full_range=unspecified_full_range,
        ),
    )


def stage_video_sparse_program_superwindow_out(
    resident: VideoResidentProgramGroup,
    arena: VideoSparseProgramSuperwindow,
    *,
    image_height: int,
    image_width: int,
    scale_count: int,
    levels,
    group_offsets,
    work_count: int,
) -> VideoSparseProgramSuperwindow:
    """Fill one allocated slot from exact compact planning relations."""

    initialize_avc_sparse_demand_relation_out(
        arena.samples.demand, arena.samples.samples.states
    )
    prepare_avc_sparse_reference_program_out(
        resident.program, arena.reference
    )
    documents = resident.plan.document_packet_ids.numel()
    prefetch = bind_video_sparse_brick_demand_workspace(
        arena.prefetch,
        document_count=documents,
        scale_count=scale_count,
        work_count=work_count,
    )
    stage_video_sparse_brick_demand_operands_out(
        prefetch,
        resident.plan.document_packet_ids,
        levels,
        group_offsets,
        image_height=image_height,
        image_width=image_width,
        scale_count=scale_count,
    )
    append_video_sparse_brick_demands_out(
        prefetch, arena.samples.demand, resident.program.decoded.topology
    )
    resolve_avc_sparse_samples_out(
        resident.program,
        arena.samples.demand,
        arena.reference.references,
        prefetch.packet_image_sizes,
        arena.samples,
    )
    compile_avc_sparse_sample_moments_out(
        arena.samples.demand,
        arena.samples.samples,
        prefetch.packet_image_sizes,
        arena.samples.moments,
    )
    compile_avc_document_color_transforms_out(
        resident.program.decoded,
        prefetch.document_packet_ids,
        prefetch.active_document_count,
        arena.color,
    )
    return VideoSparseProgramSuperwindow(
        program_slot=resident.plan.program_slot,
        reference=arena.reference,
        samples=arena.samples,
        prefetch=prefetch,
        color=arena.color,
    )


__all__ = [
    "VideoSparseProgramSuperwindow",
    "allocate_video_sparse_program_superwindow",
    "stage_video_sparse_program_superwindow_out",
]
