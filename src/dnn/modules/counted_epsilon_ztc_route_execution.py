"""Initialize, advance, and finalize one counted epsilon-ZTC route."""

from __future__ import annotations

import triton

from .counted_epsilon_ztc_route_workspace import (
    CountedEpsilonZTCRouteWorkspace,
)
from .counted_epsilon_ztc_route_layout import (
    _document_offsets_kernel,
    _document_scale_prefixes_kernel,
    _final_layout_kernel,
)

def finalize_counted_route(
    workspace: CountedEpsilonZTCRouteWorkspace,
    *,
    document_count: int,
    scale_count: int,
) -> None:
    """Derive document-major sequence placement from counted scale rows."""

    _document_scale_prefixes_kernel[(document_count,)](
        scale_count,
        workspace.scale_document_offsets,
        workspace.document_scale_prefixes,
        workspace.next_document_counts,
        DOCUMENTS=document_count,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        SCALE_BLOCK=triton.next_power_of_2(workspace.scale_capacity),
    )
    _document_offsets_kernel[(1,)](
        workspace.next_document_counts,
        workspace.content_document_offsets,
        DOCUMENTS=document_count,
        BLOCK=triton.next_power_of_2(workspace.document_capacity),
    )
    row_programs = triton.cdiv(workspace.row_capacity, 128)
    _final_layout_kernel[(row_programs,)](
        workspace.route_document_ids,
        workspace.route_scale_ids,
        workspace.route_ordinals,
        workspace.logical_row_count,
        workspace.scale_document_offsets,
        workspace.document_scale_prefixes,
        workspace.content_document_offsets,
        workspace.source_to_sequence,
        workspace.sequence_scale_ids,
        workspace.sequence_ordinals,
        DOCUMENTS=document_count,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        ROW_CAPACITY=workspace.row_capacity,
        BLOCK=128,
    )



__all__ = [
    "finalize_counted_route",
]
