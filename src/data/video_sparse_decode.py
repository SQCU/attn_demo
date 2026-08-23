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
from .video_macroblock_residual import (
    AvcMacroblockResidualRelation,
    allocate_avc_macroblock_residual_relation,
    assemble_avc_macroblock_residuals_out,
)
from .video_moment_query import (
    AvcMomentQueryWorkspace,
    resolve_avc_moment_queries_out,
)
from .video_prediction_dependency import (
    AvcPredictionDependencyState,
    allocate_avc_prediction_dependency_state,
    expand_avc_prediction_dependencies_out,
)
from .video_query_child_moments import (
    AvcQueryChildMomentWorkspace,
    allocate_avc_query_child_moment_workspace,
    avc_query_child_moments_out,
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
from .video_sparse_decode_types import AvcSparseSampleProgram
from .video_sparse_coefficient_publication import (
    AvcSparseCoefficientPublicationContinuation,
    AvcSparseCoefficientPublicationOperands,
    publish_avc_sparse_coefficients,
)


class AvcSparseSampleWorkspace(NamedTuple):
    """Caller-owned storage through sparse sample reconstruction."""

    dependencies: AvcPredictionDependencyState
    schedule: AvcSampleScheduleRelation
    residuals: AvcMacroblockResidualRelation
    samples: AvcMacroblockSampleRelation


class AvcSparseReferenceWorkspace(NamedTuple):
    """Resident syntax/reference IR shared by bounded publications."""

    references: AvcReferenceProgramRelation
    direct_prediction_status: torch.Tensor


class AvcSparsePublicationScratch(NamedTuple):
    """Reusable color/moment scratch for one publication stream."""

    color: AvcDocumentColorWorkspace
    moments: AvcQueryChildMomentWorkspace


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


class AvcSparseDecodeWorkspace(NamedTuple):
    """Ordinary composition of sample and publication workspaces."""

    reference: AvcSparseReferenceWorkspace
    sample: AvcSparseSampleWorkspace
    publication: AvcSparsePublicationWorkspace


class AvcSparseDecodeResult(NamedTuple):
    coefficients: PackedSparseHaarCoefficients
    continuation: AvcSparseCoefficientPublicationContinuation


def allocate_avc_sparse_sample_workspace(
    queries: AvcMomentQueryWorkspace,
    *,
    packet_capacity: int,
    macroblocks_per_packet: int,
    maximum_macroblock_height: int,
    maximum_macroblock_width: int,
    demand_capacity: int,
) -> AvcSparseSampleWorkspace:
    """Allocate the causal sample-program half of the public composition."""

    return AvcSparseSampleWorkspace(
        dependencies=allocate_avc_prediction_dependency_state(queries),
        schedule=allocate_avc_sample_schedule_relation(
            queries.relation,
            packet_capacity=packet_capacity,
            macroblocks_per_packet=macroblocks_per_packet,
            maximum_macroblock_height=maximum_macroblock_height,
            maximum_macroblock_width=maximum_macroblock_width,
        ),
        residuals=allocate_avc_macroblock_residual_relation(queries.relation),
        samples=allocate_avc_macroblock_sample_relation(
            queries, demand_capacity=demand_capacity
        ),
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
    queries: AvcMomentQueryWorkspace,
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
            queries,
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
    queries: AvcMomentQueryWorkspace,
    *,
    packet_capacity: int,
    unspecified_matrix_coefficients: int,
    unspecified_full_range: bool,
) -> AvcSparsePublicationScratch:
    """Allocate reusable color and moment carriers once per output stream."""

    return AvcSparsePublicationScratch(
        color=allocate_avc_document_color_workspace(
            queries.relation.status,
            packet_capacity=packet_capacity,
            document_capacity=queries.document_capacity,
            unspecified_matrix_coefficients=unspecified_matrix_coefficients,
            unspecified_full_range=unspecified_full_range,
        ),
        moments=allocate_avc_query_child_moment_workspace(queries),
    )


def bind_avc_sparse_publication_workspace(
    scratch: AvcSparsePublicationScratch,
    output: AvcSparsePublicationOutput,
) -> AvcSparsePublicationWorkspace:
    """Compose borrowed scratch with one retained output relation."""

    return AvcSparsePublicationWorkspace(scratch=scratch, output=output)


def allocate_avc_sparse_decode_workspace(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    publication: AvcSparseCoefficientPublicationOperands,
    haar: PackedSparseHaarWorkspace,
    rejection: CompiledCoefficientRejection,
    rejection_arena: SampledEpsilonPublicationArena,
    *,
    packet_capacity: int,
    macroblocks_per_packet: int,
    maximum_macroblock_height: int,
    maximum_macroblock_width: int,
    unspecified_matrix_coefficients: int,
    unspecified_full_range: bool,
    demand_capacity: int,
) -> AvcSparseDecodeWorkspace:
    """Allocate the ordinary six-leaf composition."""

    return AvcSparseDecodeWorkspace(
        reference=allocate_avc_sparse_reference_workspace(
            program, demand_capacity=demand_capacity
        ),
        sample=allocate_avc_sparse_sample_workspace(
            queries,
            packet_capacity=packet_capacity,
            macroblocks_per_packet=macroblocks_per_packet,
            maximum_macroblock_height=maximum_macroblock_height,
            maximum_macroblock_width=maximum_macroblock_width,
            demand_capacity=demand_capacity,
        ),
        publication=allocate_avc_sparse_publication_workspace(
            queries,
            publication,
            haar,
            rejection,
            rejection_arena,
            packet_capacity=packet_capacity,
            unspecified_matrix_coefficients=unspecified_matrix_coefficients,
            unspecified_full_range=unspecified_full_range,
        ),
    )


def reconstruct_avc_sparse_sample_program_out(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    demand_begins: torch.Tensor,
    demand_terminals: torch.Tensor,
    active_demand_count: torch.Tensor,
    packet_image_sizes: torch.Tensor,
    picture_parameter_sets: torch.Tensor,
    references: AvcReferenceProgramRelation,
    workspace: AvcSparseSampleWorkspace,
) -> AvcSparseSampleProgram:
    """Execute syntax-conditioned closure and sparse sample reconstruction."""

    expand_avc_prediction_dependencies_out(
        program.decoded.topology,
        program.decoded.blocks,
        program.decoded.slices.values,
        queries,
        references,
        packet_image_sizes,
        workspace.dependencies,
    )
    resolve_avc_moment_queries_out(queries)
    compile_avc_sample_schedule_out(
        queries.relation,
        packet_image_sizes,
        workspace.schedule,
    )
    residuals = assemble_avc_macroblock_residuals_out(
        program.decoded.topology,
        program.decoded.blocks,
        workspace.residuals,
    )
    samples = reconstruct_avc_macroblock_samples_out(
        program,
        demand_begins,
        demand_terminals,
        active_demand_count,
        queries,
        workspace.schedule,
        references,
        residuals,
        packet_image_sizes,
        picture_parameter_sets,
        workspace.samples,
    )
    return AvcSparseSampleProgram(
        samples=samples,
        unique_macroblock_keys=queries.relation.unique_macroblock_keys,
        identity_hash_keys=queries.identity_hash_keys,
        identity_hash_rows=queries.identity_hash_rows,
    )


def publish_avc_sparse_coefficients_from_samples_out(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    sample_program: AvcSparseSampleProgram,
    packet_image_sizes: torch.Tensor,
    document_packet_ids: torch.Tensor,
    active_document_count: torch.Tensor,
    workspace: AvcSparsePublicationWorkspace,
) -> AvcSparseDecodeResult:
    """Join batch queries to resident samples and publish sparse coefficients."""

    resolve_avc_moment_queries_out(queries)
    scratch = workspace.scratch
    output = workspace.output
    color_transform = compile_avc_document_color_transforms_out(
        program.decoded,
        document_packet_ids,
        active_document_count,
        scratch.color,
    )
    moments = avc_query_child_moments_out(
        queries,
        sample_program,
        packet_image_sizes,
        output.publication.work_group_ids,
        output.publication.active_scale_count,
        color_transform,
        scratch.moments,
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


def decode_avc_sparse_coefficients_out(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    demand_begins: torch.Tensor,
    demand_terminals: torch.Tensor,
    active_demand_count: torch.Tensor,
    packet_image_sizes: torch.Tensor,
    document_packet_ids: torch.Tensor,
    active_document_count: torch.Tensor,
    picture_parameter_sets: torch.Tensor,
    workspace: AvcSparseDecodeWorkspace,
) -> AvcSparseDecodeResult:
    """Execute the ordinary composition of the exact six public leaves."""

    references = prepare_avc_sparse_reference_program_out(
        program, workspace.reference
    )
    sample_program = reconstruct_avc_sparse_sample_program_out(
        program,
        queries,
        demand_begins,
        demand_terminals,
        active_demand_count,
        packet_image_sizes,
        picture_parameter_sets,
        references,
        workspace.sample,
    )
    return publish_avc_sparse_coefficients_from_samples_out(
        program,
        queries,
        sample_program,
        packet_image_sizes,
        document_packet_ids,
        active_document_count,
        workspace.publication,
    )


__all__ = [
    "AvcSparseDecodeResult",
    "AvcSparseDecodeWorkspace",
    "AvcSparsePublicationWorkspace",
    "AvcSparsePublicationOutput",
    "AvcSparsePublicationScratch",
    "AvcSparseReferenceWorkspace",
    "AvcSparseSampleProgram",
    "AvcSparseSampleWorkspace",
    "allocate_avc_sparse_decode_workspace",
    "allocate_avc_sparse_publication_workspace",
    "allocate_avc_sparse_reference_workspace",
    "allocate_avc_sparse_publication_scratch",
    "allocate_avc_sparse_sample_workspace",
    "bind_avc_sparse_publication_workspace",
    "decode_avc_sparse_coefficients_out",
    "publish_avc_sparse_coefficients_from_samples_out",
    "prepare_avc_sparse_reference_program_out",
    "reconstruct_avc_sparse_sample_program_out",
]
