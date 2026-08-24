"""One composed AVC byte-program to sparse-coefficient execution."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .analytic_sparse_haar import (
    PackedSparseHaarCoefficients,
    PackedSparseHaarWorkspace,
)
from .sparse_coefficient_rejection import CompiledCoefficientRejection
from .sparse_coefficient_rejection_kernels import (
    SampledEpsilonPublicationArena,
)
from .video_direct_prediction import resolve_avc_direct_predictions_out
from .video_document_color import (
    AvcDocumentColorWorkspace,
    allocate_avc_document_color_workspace,
    compile_avc_document_color_transforms_out,
)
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
)
from .video_sparse_brick_program import compile_avc_sparse_brick_program_out
from .video_sparse_brick_workspace import VideoSparseBrickWorkspace
from .video_sparse_demand import (
    AvcSparseDemandRelation,
    allocate_avc_sparse_demand_relation,
    initialize_avc_sparse_demand_relation_out,
)
from .video_sparse_sample_moments import (
    AvcSparseSampleMomentRelation,
    allocate_avc_sparse_sample_moment_relation,
)
from .video_sparse_coefficient_publication import (
    AvcSparseCoefficientPublicationContinuation,
    AvcSparseCoefficientPublicationOperands,
    publish_avc_sparse_coefficients,
)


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
    direct_prediction_status: torch.Tensor


class AvcSparsePublicationScratch(NamedTuple):
    """Reusable color/moment scratch for one publication stream."""

    color: AvcDocumentColorWorkspace
    moments: AvcSparseBrickMomentWorkspace


class AvcSparsePublicationOutput(NamedTuple):
    """Retained Haar/ZTC/rejection state for one published batch."""

    publication: AvcSparseCoefficientPublicationOperands
    haar: PackedSparseHaarWorkspace
    rejection: CompiledCoefficientRejection
    rejection_arena: SampledEpsilonPublicationArena


class AvcSparsePublicationWorkspace(NamedTuple):
    """Composition of reusable execution scratch and retained output."""

    scratch: AvcSparsePublicationScratch
    output: AvcSparsePublicationOutput


class AvcSparseDecodeResult(NamedTuple):
    coefficients: PackedSparseHaarCoefficients
    continuation: AvcSparseCoefficientPublicationContinuation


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
    output = AvcSparseSampleWorkspace(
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
    initialize_avc_sparse_demand_relation_out(demand, output.samples.states)
    return output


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
        direct_prediction_status=torch.empty(
            (),
            dtype=torch.int32,
            device=program.decoded.topology.macroblocks.device,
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
    resolve_avc_direct_predictions_out(
        program, references, workspace.direct_prediction_status
    )
    return references


def allocate_avc_sparse_publication_workspace(
    bricks: VideoSparseBrickWorkspace,
    publication: AvcSparseCoefficientPublicationOperands,
    haar: PackedSparseHaarWorkspace,
    rejection: CompiledCoefficientRejection,
    rejection_arena: SampledEpsilonPublicationArena,
    *,
    packet_capacity: int,
    unspecified_matrix_coefficients: int,
    unspecified_full_range: bool,
) -> AvcSparsePublicationWorkspace:
    """Allocate the moment and coefficient-publication half."""

    return AvcSparsePublicationWorkspace(
        scratch=allocate_avc_sparse_publication_scratch(
            bricks,
            packet_capacity=packet_capacity,
            unspecified_matrix_coefficients=unspecified_matrix_coefficients,
            unspecified_full_range=unspecified_full_range,
        ),
        output=AvcSparsePublicationOutput(
            publication=publication,
            haar=haar,
            rejection=rejection,
            rejection_arena=rejection_arena,
        ),
    )


def allocate_avc_sparse_publication_scratch(
    bricks: VideoSparseBrickWorkspace,
    *,
    packet_capacity: int,
    unspecified_matrix_coefficients: int,
    unspecified_full_range: bool,
) -> AvcSparsePublicationScratch:
    """Allocate reusable color and moment carriers once per output stream."""

    return AvcSparsePublicationScratch(
        color=allocate_avc_document_color_workspace(
            bricks.program.demand.status,
            packet_capacity=packet_capacity,
            document_capacity=bricks.sample_ids.shape[0],
            unspecified_matrix_coefficients=unspecified_matrix_coefficients,
            unspecified_full_range=unspecified_full_range,
        ),
        moments=allocate_avc_sparse_brick_moment_workspace(bricks.program),
    )


def bind_avc_sparse_publication_workspace(
    scratch: AvcSparsePublicationScratch,
    output: AvcSparsePublicationOutput,
) -> AvcSparsePublicationWorkspace:
    """Compose borrowed scratch with one retained output relation."""

    return AvcSparsePublicationWorkspace(scratch=scratch, output=output)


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


def decode_avc_sparse_coefficients_out(
    program: AvcScheduledVideoProgram,
    bricks: VideoSparseBrickWorkspace,
    packet_image_sizes: torch.Tensor,
    document_packet_ids: torch.Tensor,
    active_document_count: torch.Tensor,
    resident_samples: AvcSparseSampleWorkspace,
    workspace: AvcSparsePublicationWorkspace,
) -> AvcSparseDecodeResult:
    """Compile brick-counted samples and publish their exact Haar moments."""

    scratch = workspace.scratch
    output = workspace.output
    brick_program = compile_avc_sparse_brick_program_out(
        bricks.program,
        image_sizes=output.publication.geometry.image_sizes,
        levels=output.publication.geometry.levels,
        active_document_count=active_document_count,
        active_scale_count=output.publication.active_scale_count,
        document_packet_ids=document_packet_ids,
        packet_image_sizes=packet_image_sizes,
        topology=program.decoded.topology,
    )
    sample_values = resident_samples.samples
    color_transform = compile_avc_document_color_transforms_out(
        program.decoded,
        document_packet_ids,
        active_document_count,
        scratch.color,
    )
    moments = avc_sparse_brick_moments_out(
        brick_program,
        sample_values,
        resident_samples.moments,
        image_sizes=output.publication.geometry.image_sizes,
        levels=output.publication.geometry.levels,
        active_document_count=active_document_count,
        active_scale_count=output.publication.active_scale_count,
        color_transform=color_transform,
        output=scratch.moments,
    )
    coefficients, continuation = publish_avc_sparse_coefficients(
        moments,
        output.publication,
        output.haar,
        output.rejection,
        output.rejection_arena,
    )
    return AvcSparseDecodeResult(
        coefficients=coefficients,
        continuation=continuation,
    )


__all__ = [
    "AvcSparseDecodeResult",
    "AvcSparsePublicationWorkspace",
    "AvcSparsePublicationOutput",
    "AvcSparsePublicationScratch",
    "AvcSparseReferenceWorkspace",
    "AvcSparseSampleWorkspace",
    "allocate_avc_sparse_publication_workspace",
    "allocate_avc_sparse_reference_workspace",
    "allocate_avc_sparse_publication_scratch",
    "allocate_avc_sparse_sample_workspace",
    "bind_avc_sparse_publication_workspace",
    "decode_avc_sparse_coefficients_out",
    "prepare_avc_sparse_reference_program_out",
    "resolve_avc_sparse_samples_out",
]
