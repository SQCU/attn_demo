"""One streaming transform from image operands to ground-truth Haar/ZTC rows.

Source programs supply only a compiled coefficient transform and tensor
operands.  This module alone owns the common ground-truth support threshold,
ancestor closure, continuous critical-epsilon field, and counted publication.
The returned carrier and continuation are non-owning views over caller-owned
arenas, so rejection, embedding, or a later source append can continue without
copying the coefficient relation through host or Python storage.
"""

import torch

from src.representation_functionals import BoundProducer, produce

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


type SparseHaarTransform = BoundProducer[object, PackedSparseHaarWorkspace]
type SparseHaarZTCInputStream = tuple[
    SparseHaarTransform,
    PackedAnalyticFieldGeometry,
    PackedSparseHaarCoefficients,
]
type SparseHaarZTCContinuation = tuple[
    SparseHaarZTCInputStream,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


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
    match measured:
        case None:
            critical_field = workspace.log_critical_epsilon
        case (value,):
            critical_field = value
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

    match input_stream:
        case transform, geometry, output:
            produce(transform, workspace)
            critical_field = publish_ground_truth_ztc(geometry, workspace)
            published = output._replace(
                log_critical_epsilon=critical_field,
            )
    return published, (
        input_stream,
        workspace.logical_row_count,
        workspace.status,
        workspace.required_row_capacity,
        workspace.required_work_capacity,
    )


__all__ = [
    "SparseHaarTransform",
    "SparseHaarZTCContinuation",
    "SparseHaarZTCInputStream",
    "publish_ground_truth_ztc",
    "stream_sparse_haar_ground_truth_ztc",
]
