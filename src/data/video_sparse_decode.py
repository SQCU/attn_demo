"""One bounded AVC byte-program to sparse-coefficient execution."""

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
from .video_moment_query import (
    AvcMomentQueryWorkspace,
    resolve_avc_moment_queries_out,
)
from .video_query_child_moments import (
    AvcQueryChildMomentWorkspace,
    allocate_avc_query_child_moment_workspace,
)
from .video_reference_program import (
    AvcReferenceProgramRelation,
    allocate_avc_reference_program,
    resolve_avc_reference_program_out,
)
from .video_serial_ring import AvcScheduledVideoProgram
from .video_sparse_coefficient_publication import (
    AvcSparseCoefficientPublicationContinuation,
    AvcSparseCoefficientPublicationOperands,
    publish_avc_sparse_coefficients,
)
from .video_streaming_reconstruction import (
    AvcStreamingMomentWorkspace,
    reconstruct_avc_streaming_moments_out,
)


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


class AvcSparseDecodeResult(NamedTuple):
    coefficients: PackedSparseHaarCoefficients
    continuation: AvcSparseCoefficientPublicationContinuation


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


def decode_avc_sparse_coefficients_out(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    demand_begins: torch.Tensor,
    demand_terminals: torch.Tensor,
    active_demand_count: torch.Tensor,
    packet_image_sizes: torch.Tensor,
    document_packet_ids: torch.Tensor,
    active_document_count: torch.Tensor,
    pictures: torch.Tensor,
    references: AvcReferenceProgramRelation,
    streaming: AvcStreamingMomentWorkspace,
    workspace: AvcSparsePublicationWorkspace,
) -> AvcSparseDecodeResult:
    """Stream referenced samples directly into Haar/ZTC publication."""

    resolve_avc_moment_queries_out(queries)
    scratch = workspace.scratch
    output = workspace.output
    color_transform = compile_avc_document_color_transforms_out(
        program.decoded,
        document_packet_ids,
        active_document_count,
        scratch.color,
    )
    moments = reconstruct_avc_streaming_moments_out(
        program,
        queries,
        demand_begins,
        demand_terminals,
        active_demand_count,
        packet_image_sizes,
        pictures,
        references,
        color_transform,
        output.publication.work_group_ids,
        output.publication.active_scale_count,
        scratch.moments,
        streaming,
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
    "AvcSparsePublicationOutput",
    "AvcSparsePublicationScratch",
    "AvcSparsePublicationWorkspace",
    "AvcSparseReferenceWorkspace",
    "allocate_avc_sparse_publication_workspace",
    "allocate_avc_sparse_reference_workspace",
    "allocate_avc_sparse_publication_scratch",
    "bind_avc_sparse_publication_workspace",
    "decode_avc_sparse_coefficients_out",
    "prepare_avc_sparse_reference_program_out",
]
