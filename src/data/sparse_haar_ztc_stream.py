"""One streaming transform from image operands to ground-truth Haar/ZTC rows.

Source programs supply only a compiled coefficient transform and tensor
operands.  This module alone owns the common ground-truth support threshold,
ancestor closure, continuous critical-epsilon field, and counted publication.
The returned carrier and continuation are non-owning views over caller-owned
arenas, so rejection, embedding, or a later source append can continue without
copying the coefficient relation through host or Python storage.
"""

from collections.abc import Callable
from typing import NamedTuple

import torch

from .analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedSparseHaarCoefficients,
    PackedSparseHaarWorkspace,
)
from .sparse_haar_functional import (
    epsilon_support_from_sparse_coefficients,
    finalize_sparse_ztc_rows,
    initialize_sparse_keyed_rows,
    scatter_sparse_ztc_closure,
    stable_reduce_sparse_keyed_sums,
)
from .sparse_ztc_field_statistics import measure_sparse_ztc_critical_edges


class CompiledSparseHaarTransform(NamedTuple):
    """A compiled source-to-candidate transform plus opaque tensor operands."""

    function: Callable[[object, PackedSparseHaarWorkspace], None]
    operands: object


class SparseHaarZTCInputStream(NamedTuple):
    """The full operand stream for one ground-truth transform call."""

    transform: CompiledSparseHaarTransform
    geometry: PackedAnalyticFieldGeometry
    output: PackedSparseHaarCoefficients


class SparseHaarZTCContinuation(NamedTuple):
    """Device-live state needed to extend or consume the same stream."""

    input_stream: SparseHaarZTCInputStream
    logical_row_count: torch.Tensor
    status: torch.Tensor
    required_row_capacity: torch.Tensor
    required_work_capacity: torch.Tensor


def publish_ground_truth_ztc(
    geometry: PackedAnalyticFieldGeometry,
    workspace: PackedSparseHaarWorkspace,
) -> torch.Tensor:
    """Map exact sparse candidates to the shared ground-truth ZTC relation."""

    epsilon_support_from_sparse_coefficients(
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_values,
        workspace.candidate_count,
        workspace.document_rms,
        geometry.analysis_relative_epsilon,
        workspace.candidate_significant,
    )
    initialize_sparse_keyed_rows(
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.route_mask_bits,
        workspace.contribution_count,
    )
    scatter_sparse_ztc_closure(
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_ordinals,
        workspace.candidate_significant,
        workspace.candidate_count,
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.route_mask_bits,
        workspace.contribution_count,
        workspace.required_work_capacity,
        workspace.status,
        scale_capacity=geometry.maximum_scale_count,
    )
    stable_reduce_sparse_keyed_sums(
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.route_mask_bits,
        workspace.document_ids,
        workspace.scale_ids,
        workspace.ordinals,
        workspace.reduced_route_mask_bits,
        workspace.logical_row_count,
        workspace.radix_workspace,
        workspace.required_row_capacity,
        workspace.status,
    )
    measured = measure_sparse_ztc_critical_edges(
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_ordinals,
        workspace.candidate_values,
        workspace.candidate_count,
        workspace.document_ids,
        workspace.scale_ids,
        workspace.ordinals,
        workspace.logical_row_count,
        workspace.document_rms,
        workspace.log_critical_epsilon,
        scale_capacity=geometry.maximum_scale_count,
    )
    critical_field = (
        workspace.log_critical_epsilon if measured is None else measured[0]
    )
    finalize_sparse_ztc_rows(
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_ordinals,
        workspace.candidate_values,
        workspace.candidate_significant,
        workspace.candidate_count,
        workspace.document_ids,
        workspace.scale_ids,
        workspace.ordinals,
        workspace.reduced_route_mask_bits,
        workspace.logical_row_count,
        geometry.image_sizes,
        geometry.levels,
        workspace.values,
        workspace.valid_counts,
        workspace.significant,
        workspace.successor_masks,
        workspace.metadata_counts,
        workspace.metadata_prefix,
        workspace.scale_offsets,
        workspace.scale_document_offsets,
        workspace.scale_capacities,
        workspace.document_scale_counts,
        workspace.field_geometry,
        workspace.coefficient_layout_geometry,
        workspace.ground_truth_scale_squared_sums,
        workspace.ground_truth_scale_valid_counts,
        workspace.ground_truth_scale_nonzero_counts,
        scale_count=geometry.maximum_scale_count,
        cells_per_brick=geometry.cells_per_brick,
        channels=geometry.channels,
    )
    return critical_field


def stream_sparse_haar_ground_truth_ztc(
    input_stream: SparseHaarZTCInputStream,
    workspace: PackedSparseHaarWorkspace,
) -> tuple[PackedSparseHaarCoefficients, SparseHaarZTCContinuation]:
    """Transform one input span and return its zero-copy counted continuation."""

    input_stream.transform.function(input_stream.transform.operands, workspace)
    critical_field = publish_ground_truth_ztc(input_stream.geometry, workspace)
    output = input_stream.output._replace(
        log_critical_epsilon=critical_field,
    )
    return output, SparseHaarZTCContinuation(
        input_stream=input_stream,
        logical_row_count=workspace.logical_row_count,
        status=workspace.status,
        required_row_capacity=workspace.required_row_capacity,
        required_work_capacity=workspace.required_work_capacity,
    )


__all__ = [
    "CompiledSparseHaarTransform",
    "SparseHaarZTCContinuation",
    "SparseHaarZTCInputStream",
    "publish_ground_truth_ztc",
    "stream_sparse_haar_ground_truth_ztc",
]
