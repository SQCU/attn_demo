"""The coefficient header's explicit-request boundary for source domain lowering."""

import torch

from .document_lowering import CompleteTaskBasisDocumentLayout
from .haar_task_basis import HaarTaskBasisSourcePlan
from .haar_coefficient_source import _lower_requested_haar_rows
from .finite_product_chirplet_documents import (
    FiniteProductSourcePlan,
    _lower_requested_finite_product_rows,
)


def lower_task_basis_source_rows(
    planned: HaarTaskBasisSourcePlan | FiniteProductSourcePlan,
    source_row_positions: torch.Tensor,
) -> CompleteTaskBasisDocumentLayout:
    """Realize exactly a document-grouped request and its occupied ancestors.

    Source ordinals are positions in the compact source plan, not indices into
    an eagerly constructed address table. The returned serialization maps index
    the request; the caller retains source_row_positions as its source foreign
    keys. Empty and rejected source intervals are never enumerated here.
    """

    match planned:
        case HaarTaskBasisSourcePlan() as plan:
            return _lower_requested_haar_rows(
                plan.coefficient_layout, plan.descriptor_width, source_row_positions,
            )
        case FiniteProductSourcePlan() as plan:
            return _lower_requested_finite_product_rows(
                *plan.task_basis, source_row_positions,
            )
        case unsupported:
            raise TypeError(f"unsupported coefficient domain {unsupported!r}")


__all__ = ["lower_task_basis_source_rows"]
