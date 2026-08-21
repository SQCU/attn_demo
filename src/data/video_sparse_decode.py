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
from .video_sparse_coefficient_publication import (
    AvcSparseCoefficientPublicationContinuation,
    AvcSparseCoefficientPublicationOperands,
    publish_avc_sparse_coefficients,
)


class AvcSparseDecodeWorkspace(NamedTuple):
    """Caller-owned storage for all six device functionals."""

    references: AvcReferenceProgramRelation
    direct_prediction_status: torch.Tensor
    color: AvcDocumentColorWorkspace
    dependencies: AvcPredictionDependencyState
    schedule: AvcSampleScheduleRelation
    residuals: AvcMacroblockResidualRelation
    samples: AvcMacroblockSampleRelation
    moments: AvcQueryChildMomentWorkspace
    publication: AvcSparseCoefficientPublicationOperands
    haar: PackedSparseHaarWorkspace
    rejection: CompiledCoefficientRejection
    rejection_arena: SampledEpsilonPublicationArena


class AvcSparseDecodeResult(NamedTuple):
    coefficients: PackedSparseHaarCoefficients
    continuation: AvcSparseCoefficientPublicationContinuation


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
    """Allocate the one caller-owned workspace used by all six leaves."""

    references = allocate_avc_reference_program(
        program, demand_capacity=demand_capacity
    )
    return AvcSparseDecodeWorkspace(
        references=references,
        direct_prediction_status=torch.empty(
            (), dtype=torch.int32, device=queries.relation.status.device
        ),
        color=allocate_avc_document_color_workspace(
            queries.relation.status,
            packet_capacity=packet_capacity,
            document_capacity=queries.document_capacity,
            unspecified_matrix_coefficients=(
                unspecified_matrix_coefficients
            ),
            unspecified_full_range=unspecified_full_range,
        ),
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
        moments=allocate_avc_query_child_moment_workspace(queries),
        publication=publication,
        haar=haar,
        rejection=rejection,
        rejection_arena=rejection_arena,
    )


def decode_avc_sparse_coefficients_out(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    packet_image_sizes: torch.Tensor,
    document_packet_ids: torch.Tensor,
    active_document_count: torch.Tensor,
    picture_parameter_sets: torch.Tensor,
    workspace: AvcSparseDecodeWorkspace,
) -> AvcSparseDecodeResult:
    """Execute the singular sparse AVC decode and publication composition."""

    references = resolve_avc_reference_program_out(
        program, workspace.references
    )
    resolve_avc_direct_predictions_out(
        program, references, workspace.direct_prediction_status
    )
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
        queries,
        workspace.schedule,
        references,
        residuals,
        packet_image_sizes,
        picture_parameter_sets,
        workspace.samples,
    )
    color_transform = compile_avc_document_color_transforms_out(
        program.decoded,
        document_packet_ids,
        active_document_count,
        workspace.color,
    )
    moments = avc_query_child_moments_out(
        queries,
        workspace.schedule,
        samples,
        packet_image_sizes,
        workspace.publication.work_group_ids,
        workspace.publication.active_scale_count,
        color_transform,
        workspace.moments,
    )
    coefficients, continuation = publish_avc_sparse_coefficients(
        moments,
        workspace.publication,
        workspace.haar,
        workspace.rejection,
        workspace.rejection_arena,
    )
    return AvcSparseDecodeResult(
        coefficients=coefficients,
        continuation=continuation,
    )


__all__ = [
    "AvcSparseDecodeResult",
    "AvcSparseDecodeWorkspace",
    "allocate_avc_sparse_decode_workspace",
    "decode_avc_sparse_coefficients_out",
]
