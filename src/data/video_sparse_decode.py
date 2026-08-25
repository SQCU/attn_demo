"""One composed AVC byte-program to sparse-coefficient execution."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import torch

from .analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedSparseHaarCoefficients,
    PackedSparseHaarWorkspace,
)
from .sparse_coefficient_rejection import (
    ground_truth_epsilon_measure,
    reject_sparse_coefficients,
    sampled_epsilon_threshold_predicate,
)
from .sparse_coefficient_rejection_kernels import (
    SampledEpsilonPublicationArena,
)
from .video_direct_prediction import resolve_avc_direct_predictions_out
from .video_prediction_dependency import (
    AvcPredictionDependencyState,
    allocate_avc_prediction_dependency_state,
    expand_avc_prediction_dependencies_out,
)
from .video_reference_program import (
    AvcReferenceProgramRelation,
    allocate_avc_reference_program,
    resolve_avc_reference_program_out,
)
from .video_sample_reconstruction import (
    AvcMacroblockSampleRelation,
    allocate_avc_macroblock_sample_relation,
    reconstruct_avc_macroblock_samples_out,
)
from .video_sample_schedule import (
    AvcSampleScheduleRelation,
    allocate_avc_sample_schedule_relation,
    compile_avc_sample_schedule_out,
)
from .video_serial_ring import AvcScheduledVideoProgram
from .video_sparse_brick_moments import (
    AvcSparseBrickMomentWorkspace,
    allocate_avc_sparse_brick_moment_workspace,
    avc_sparse_brick_moments_out,
    bind_avc_sparse_brick_moment_workspace,
)
from .video_sparse_brick_demand_workspace import (
    append_video_sparse_brick_demands_out,
)
from .video_sparse_brick_workspace import VideoSparseBrickWorkspace
from .video_sparse_demand import (
    AvcSparseDemandRelation,
    allocate_avc_sparse_demand_relation,
    initialize_avc_sparse_demand_relation_out,
)
from .video_document_color import AvcDocumentColorWorkspace
from .video_sparse_sample_moments import (
    AvcSparseSampleMomentRelation,
    allocate_avc_sparse_sample_moment_relation,
    compile_avc_sparse_sample_moments_out,
)
from .sparse_frame_transcoder import (
    MomentSparseHaarTransformOperands,
    produce_moment_sparse_haar_candidates,
)
from .sparse_haar_ztc_stream import stream_sparse_haar_ground_truth_ztc


class AvcSparseSampleWorkspace(NamedTuple):
    """Caller-owned storage through sparse sample reconstruction."""

    demand: AvcSparseDemandRelation
    dependencies: AvcPredictionDependencyState
    schedule: AvcSampleScheduleRelation
    samples: AvcMacroblockSampleRelation
    moments: AvcSparseSampleMomentRelation


class AvcSparseReferenceWorkspace(NamedTuple):
    """Resident syntax/reference IR shared by bounded publications."""

    references: AvcReferenceProgramRelation


class AvcSparsePublicationScratch(NamedTuple):
    """Reusable moment scratch for one publication stream."""

    moments: AvcSparseBrickMomentWorkspace


class AvcSparsePublicationOutput(NamedTuple):
    """Retained Haar/ZTC/rejection state for one published batch."""

    geometry: PackedAnalyticFieldGeometry
    coefficients: PackedSparseHaarCoefficients
    document_count: torch.Tensor
    active_scale_count: torch.Tensor
    work_group_ids: torch.Tensor
    work_local_units: torch.Tensor
    work_group_offsets: torch.Tensor
    haar: PackedSparseHaarWorkspace
    rejection_arena: SampledEpsilonPublicationArena


class AvcSparsePublicationWorkspace(NamedTuple):
    """Composition of reusable execution scratch and retained output."""

    color: AvcDocumentColorWorkspace
    scratch: AvcSparsePublicationScratch
    output: AvcSparsePublicationOutput


def allocate_avc_sparse_sample_workspace(
    reference: torch.Tensor,
    *,
    unique_capacity: int,
    demand_capacity: int,
    image_height: int,
    image_width: int,
) -> AvcSparseSampleWorkspace:
    """Allocate the causal sample-program half of the public composition."""

    demand = allocate_avc_sparse_demand_relation(
        reference, unique_capacity=unique_capacity
    )
    return AvcSparseSampleWorkspace(
        demand=demand,
        dependencies=allocate_avc_prediction_dependency_state(demand),
        schedule=allocate_avc_sample_schedule_relation(
            demand, demand_capacity=demand_capacity
        ),
        samples=allocate_avc_macroblock_sample_relation(
            demand,
            image_height=image_height,
            image_width=image_width,
        ),
        moments=allocate_avc_sparse_sample_moment_relation(demand),
    )


def allocate_avc_sparse_reference_workspace(
    program: AvcScheduledVideoProgram,
    *,
    demand_capacity: int,
) -> AvcSparseReferenceWorkspace:
    """Allocate only the resident DPB/reference-list program."""

    return AvcSparseReferenceWorkspace(
        references=allocate_avc_reference_program(
            program, demand_capacity=demand_capacity
        ),
    )


def prepare_avc_sparse_reference_program_out(
    program: AvcScheduledVideoProgram,
    workspace: AvcSparseReferenceWorkspace,
) -> AvcReferenceProgramRelation:
    """Resolve one resident program's DPB and direct-prediction IR."""

    references = resolve_avc_reference_program_out(
        program, workspace.references
    )
    resolve_avc_direct_predictions_out(program, references)
    return references


def allocate_avc_sparse_publication_scratch(
    bricks: VideoSparseBrickWorkspace,
) -> AvcSparsePublicationScratch:
    """Allocate reusable moment carriers once per output stream."""

    return AvcSparsePublicationScratch(
        moments=allocate_avc_sparse_brick_moment_workspace(bricks.program),
    )


def bind_avc_sparse_publication_scratch(
    arena: AvcSparsePublicationScratch,
    bricks: VideoSparseBrickWorkspace,
) -> AvcSparsePublicationScratch:
    """Bind exact work views to one retained publication scratch arena."""

    return AvcSparsePublicationScratch(
        moments=bind_avc_sparse_brick_moment_workspace(
            arena.moments, bricks.program
        )
    )


def resolve_avc_sparse_samples_out(
    program: AvcScheduledVideoProgram,
    demand: AvcSparseDemandRelation,
    references: AvcReferenceProgramRelation,
    packet_image_sizes: torch.Tensor,
    resident_samples: AvcSparseSampleWorkspace,
) -> AvcMacroblockSampleRelation:
    """Resolve only sample phases absent from one resident demand relation."""

    expand_avc_prediction_dependencies_out(
        program.decoded.topology,
        program.decoded.blocks,
        program.decoded.slices.values,
        demand,
        references,
        packet_image_sizes,
        resident_samples.dependencies,
    )
    schedule = compile_avc_sample_schedule_out(
        demand,
        packet_image_sizes,
        program.demand_access_unit_offsets,
        macroblocks_per_packet=(
            program.decoded.topology.macroblocks_per_packet
        ),
        sample_states=resident_samples.samples.states,
        output=resident_samples.schedule,
    )
    return reconstruct_avc_macroblock_samples_out(
        program,
        demand,
        schedule,
        references,
        packet_image_sizes,
        program.decoded.picture_values,
        resident_samples.samples,
    )


def prepare_avc_sparse_program_samples_out(
    program: AvcScheduledVideoProgram,
    bricks: VideoSparseBrickWorkspace,
    references: AvcReferenceProgramRelation,
    samples: AvcSparseSampleWorkspace,
) -> AvcSparseSampleWorkspace:
    """Resolve one resident program's coefficient-required sample union."""

    initialize_avc_sparse_demand_relation_out(
        samples.demand,
        samples.samples.states,
    )
    append_video_sparse_brick_demands_out(
        bricks,
        samples.demand,
        program.decoded,
        references,
    )
    resolve_avc_sparse_samples_out(
        program,
        samples.demand,
        references,
        bricks.packet_image_sizes,
        samples,
    )
    compile_avc_sparse_sample_moments_out(
        samples.demand,
        samples.samples,
        bricks.packet_image_sizes,
        samples.moments,
    )
    return samples


def decode_avc_sparse_coefficients_out(
    program: AvcScheduledVideoProgram,
    bricks: VideoSparseBrickWorkspace,
    packet_image_sizes: torch.Tensor,
    document_packet_ids: torch.Tensor,
    active_document_count: torch.Tensor,
    color_transform: torch.Tensor,
    references: AvcReferenceProgramRelation,
    resident_samples: AvcSparseSampleWorkspace,
    workspace: AvcSparsePublicationWorkspace,
) -> PackedSparseHaarCoefficients:
    """Join resident samples into one publication's exact Haar moments."""

    scratch = workspace.scratch
    output = workspace.output
    sample_values = resident_samples.samples
    moments = avc_sparse_brick_moments_out(
        bricks.program,
        resident_samples.demand,
        sample_values,
        resident_samples.moments,
        image_sizes=output.geometry.image_sizes,
        levels=output.geometry.levels,
        active_document_count=active_document_count,
        active_scale_count=output.active_scale_count,
        document_packet_ids=document_packet_ids,
        packet_image_sizes=packet_image_sizes,
        decoded=program.decoded,
        references=references,
        color_transform=color_transform,
        output=scratch.moments,
    )
    transform = MomentSparseHaarTransformOperands(
        image_sizes=output.geometry.image_sizes,
        levels=output.geometry.levels,
        document_count=output.document_count,
        active_scale_count=output.active_scale_count,
        analysis_relative_epsilon=output.geometry.analysis_relative_epsilon,
        work_group_ids=output.work_group_ids,
        work_local_units=output.work_local_units,
        work_group_offsets=output.work_group_offsets,
        coefficient_relation=moments,
        maximum_scale_count=output.geometry.maximum_scale_count,
    )
    coefficients = stream_sparse_haar_ground_truth_ztc(
        partial(produce_moment_sparse_haar_candidates, transform),
        output.geometry,
        output.coefficients,
        output.haar,
    )
    selected = reject_sparse_coefficients(
        coefficients,
        ground_truth_epsilon_measure,
        sampled_epsilon_threshold_predicate,
        output.rejection_arena,
        row_count=output.haar.row_capacity,
        document_count=output.geometry.image_sizes.shape[0],
        scale_count=output.haar.maximum_scale_count,
        minimum_threshold_scale=(
            output.coefficients.rejection_minimum_threshold_scale
        ),
    )
    return selected


__all__ = [
    "AvcSparsePublicationWorkspace",
    "AvcSparsePublicationOutput",
    "AvcSparsePublicationScratch",
    "AvcSparseReferenceWorkspace",
    "AvcSparseSampleWorkspace",
    "allocate_avc_sparse_reference_workspace",
    "allocate_avc_sparse_publication_scratch",
    "allocate_avc_sparse_sample_workspace",
    "bind_avc_sparse_publication_scratch",
    "decode_avc_sparse_coefficients_out",
    "prepare_avc_sparse_reference_program_out",
    "prepare_avc_sparse_program_samples_out",
    "resolve_avc_sparse_samples_out",
]
