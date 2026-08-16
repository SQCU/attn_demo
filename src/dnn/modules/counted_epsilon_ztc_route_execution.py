"""Initialize, advance, and finalize one counted epsilon-ZTC route."""

from __future__ import annotations

import torch
import triton

from quack.sparse_tree_frontier import sparse_tree_frontier_out
from .counted_epsilon_ztc_route_workspace import (
    CountedEpsilonZTCRouteWorkspace,
    counted_route_index_wave,
)
from .counted_epsilon_ztc_route_supervision_primitives import (
    _fill_roots_kernel,
    _initialize_kernel,
)
from .counted_epsilon_ztc_route_selection import (
    _finish_scale_kernel,
    _next_offsets_kernel,
    _select_publish_count_kernel,
)
from .counted_epsilon_ztc_route_layout import (
    _document_offsets_kernel,
    _document_scale_prefixes_kernel,
    _final_layout_kernel,
)

def initialize_counted_route(
    workspace: CountedEpsilonZTCRouteWorkspace,
    field_geometry: torch.Tensor,
    *,
    document_count: int,
    scale_count: int,
) -> None:
    """Initialize root addresses and all device-owned route metadata."""

    _initialize_kernel[(1,)](
        scale_count,
        field_geometry,
        workspace.current_count,
        workspace.current_document_offsets,
        workspace.root_capacities,
        workspace.scale_offsets,
        workspace.scale_document_offsets,
        workspace.next_document_counts,
        workspace.status,
        workspace.required_row_capacity,
        DOCUMENTS=document_count,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        BLOCK=triton.next_power_of_2(max(
            workspace.document_capacity,
            workspace.scale_capacity + 1,
        )),
    )
    root_programs = triton.cdiv(workspace.row_capacity, 128)
    _fill_roots_kernel[(root_programs,)](
        workspace.current_document_offsets,
        workspace.current_count,
        workspace.current_document_ids,
        workspace.current_ordinals,
        workspace.status,
        DOCUMENTS=document_count,
        ROW_CAPACITY=workspace.row_capacity,
        SEARCH_STEPS=max(1, document_count.bit_length()),
        BLOCK=128,
    )


def advance_counted_route(
    workspace: CountedEpsilonZTCRouteWorkspace,
    selected_masks: torch.Tensor,
    field_geometry: torch.Tensor,
    minimum_stream_scale: torch.Tensor,
    avoided_row_threshold: torch.Tensor,
    *,
    scale: int,
    scale_count: int,
    document_count: int,
) -> None:
    """Publish one address wave and compact selected child addresses."""

    row_capacity = workspace.row_capacity
    frontier_tile_count = (row_capacity + 255) // 256
    if scale & 1:
        current_documents = workspace.next_document_ids
        current_ordinals = workspace.next_ordinals
        current_count = workspace.next_count
        next_documents = workspace.current_document_ids
        next_ordinals = workspace.current_ordinals
        next_count = workspace.current_count
    else:
        current_documents = workspace.current_document_ids
        current_ordinals = workspace.current_ordinals
        current_count = workspace.current_count
        next_documents = workspace.next_document_ids
        next_ordinals = workspace.next_ordinals
        next_count = workspace.next_count
    row_programs = triton.cdiv(row_capacity, 128)
    _select_publish_count_kernel[(row_programs,)](
        scale,
        scale_count,
        workspace.current_scale,
        current_documents,
        current_ordinals,
        current_count,
        workspace.current_document_offsets,
        selected_masks,
        field_geometry,
        workspace.scale_offsets,
        workspace.route_document_ids,
        workspace.route_scale_ids,
        workspace.route_ordinals,
        workspace.route_successor_masks,
        workspace.child_capacities,
        workspace.status,
        workspace.required_row_capacity,
        DOCUMENTS=document_count,
        ROW_CAPACITY=row_capacity,
        BLOCK=128,
    )
    sparse_tree_frontier_out(
        current_ordinals,
        current_documents,
        current_count,
        selected_masks,
        workspace.child_capacities,
        workspace.current_scale,
        minimum_stream_scale,
        avoided_row_threshold,
        workspace.route_successor_masks,
        workspace.scale_offsets[scale : scale + 1],
        next_ordinals,
        next_documents,
        workspace.next_document_counts,
        next_count,
        workspace.candidate_row_count,
        workspace.selected_row_count,
        workspace.avoided_row_count,
        workspace.overflow_count,
        workspace.use_streaming,
        workspace.publication_tile_counts[:frontier_tile_count],
        workspace.publication_tile_offsets[:frontier_tile_count],
    )
    _finish_scale_kernel[(1,)](
        scale,
        current_count,
        next_count,
        workspace.overflow_count,
        workspace.scale_offsets,
        workspace.logical_row_count,
        workspace.status,
        workspace.required_row_capacity,
        ROW_CAPACITY=row_capacity,
    )
    if scale + 1 < scale_count:
        _next_offsets_kernel[(1,)](
            scale + 1,
            workspace.next_document_counts,
            workspace.current_document_offsets,
            workspace.scale_offsets,
            workspace.scale_document_offsets,
            DOCUMENTS=document_count,
            DOCUMENT_CAPACITY=workspace.document_capacity,
            BLOCK=triton.next_power_of_2(workspace.document_capacity),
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
    "advance_counted_route",
    "finalize_counted_route",
    "initialize_counted_route",
]
