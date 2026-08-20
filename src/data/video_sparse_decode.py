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
from .video_macroblock_residual import (
    AvcMacroblockResidualRelation,
    assemble_avc_macroblock_residuals_out,
)
from .video_moment_query import (
    AvcMomentQueryWorkspace,
    resolve_avc_moment_queries_out,
)
from .video_prediction_dependency import (
    AvcPredictionDependencyState,
    expand_avc_prediction_dependencies_out,
)
from .video_query_child_moments import (
    AvcQueryChildMomentWorkspace,
    avc_query_child_moments_out,
)
from .video_reference_program import (
    AvcReferenceProgramRelation,
    resolve_avc_reference_program_out,
)
from .video_sample_reconstruction import (
    AvcMacroblockSampleRelation,
    reconstruct_avc_macroblock_samples_out,
)
from .video_sample_schedule import (
    AvcSampleScheduleRelation,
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


def decode_avc_sparse_coefficients_out(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    packet_image_sizes: torch.Tensor,
    picture_parameter_sets: torch.Tensor,
    color_transform: torch.Tensor,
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
        program.demand_access_unit_offsets,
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
    moments = avc_query_child_moments_out(
        queries,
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
    "decode_avc_sparse_coefficients_out",
]
