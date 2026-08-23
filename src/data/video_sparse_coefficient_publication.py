"""Compose decoded video moments into the shared sparse coefficient stream."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedSparseHaarCoefficients,
    PackedSparseHaarWorkspace,
)
from .sparse_coefficient_rejection import (
    CompiledCoefficientRejection,
    SparseCoefficientRejectionContinuation,
    reject_sparse_coefficients,
)
from .sparse_coefficient_rejection_kernels import (
    SampledEpsilonPublicationArena,
)
from .sparse_frame_transcoder import (
    MomentSparseHaarTransformOperands,
    produce_moment_sparse_haar_candidates,
)
from .sparse_haar_moment_relation import HaarCoefficientMomentRelation
from .sparse_haar_ztc_stream import (
    CompiledSparseHaarTransform,
    SparseHaarZTCContinuation,
    SparseHaarZTCInputStream,
    stream_sparse_haar_ground_truth_ztc,
)


class AvcSparseCoefficientPublicationOperands(NamedTuple):
    """Device relations shared by moment publication and sparse rejection."""

    geometry: PackedAnalyticFieldGeometry
    output: PackedSparseHaarCoefficients
    document_count: torch.Tensor
    active_scale_count: torch.Tensor
    work_group_ids: torch.Tensor
    work_local_units: torch.Tensor
    work_group_offsets: torch.Tensor
    scalar_order: str


class AvcSparseCoefficientPublicationContinuation(NamedTuple):
    """Zero-copy continuations retained by the next coefficient consumer."""

    haar: SparseHaarZTCContinuation
    rejection: SparseCoefficientRejectionContinuation


def publish_avc_sparse_coefficients(
    moments: HaarCoefficientMomentRelation,
    operands: AvcSparseCoefficientPublicationOperands,
    workspace: PackedSparseHaarWorkspace,
    rejection: CompiledCoefficientRejection,
    rejection_arena: SampledEpsilonPublicationArena,
) -> tuple[
    PackedSparseHaarCoefficients,
    AvcSparseCoefficientPublicationContinuation,
]:
    """Apply the ordinary moment→Haar→ZTC→rejection composition to video."""

    geometry = operands.geometry
    transform = MomentSparseHaarTransformOperands(
        image_sizes=geometry.image_sizes,
        levels=geometry.levels,
        document_count=operands.document_count,
        active_scale_count=operands.active_scale_count,
        analysis_relative_epsilon=geometry.analysis_relative_epsilon,
        work_group_ids=operands.work_group_ids,
        work_local_units=operands.work_local_units,
        work_group_offsets=operands.work_group_offsets,
        coefficient_relation=moments,
        maximum_scale_count=geometry.maximum_scale_count,
        scalar_order=operands.scalar_order,
    )
    coefficients, haar_continuation = stream_sparse_haar_ground_truth_ztc(
        SparseHaarZTCInputStream(
            transform=CompiledSparseHaarTransform(
                function=produce_moment_sparse_haar_candidates,
                operands=transform,
            ),
            geometry=geometry,
            output=operands.output,
        ),
        workspace,
    )
    selected, rejection_continuation = reject_sparse_coefficients(
        coefficients,
        rejection,
        rejection_arena,
    )
    return selected, AvcSparseCoefficientPublicationContinuation(
        haar=haar_continuation,
        rejection=rejection_continuation,
    )


__all__ = [
    "AvcSparseCoefficientPublicationContinuation",
    "AvcSparseCoefficientPublicationOperands",
    "publish_avc_sparse_coefficients",
]
