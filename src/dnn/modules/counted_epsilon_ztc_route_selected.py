"""Publish an already-selected counted sparse route in one compaction."""

from __future__ import annotations

import torch

from quack.sparse_tree_publication import (
    sparse_tree_compact_out,
    sparse_tree_tile_counts_out,
)
from .counted_epsilon_ztc_route_workspace import CountedEpsilonZTCRouteWorkspace
from .counted_epsilon_ztc_route_execution import finalize_counted_route

def publish_counted_selected_route(
    workspace: CountedEpsilonZTCRouteWorkspace,
    *,
    source_document_ids: torch.Tensor,
    source_scale_ids: torch.Tensor,
    source_ordinals: torch.Tensor,
    source_logical_row_count: torch.Tensor,
    selected_successor_masks: torch.Tensor,
    document_count: int,
    scale_count: int,
) -> None:
    """Publish all selected carrier rows in one scale-parallel transaction."""

    sparse_tree_tile_counts_out(
        source_scale_ids,
        source_document_ids,
        source_ordinals,
        source_logical_row_count,
        selected_successor_masks,
        workspace.selected_scale_major_masks[: source_scale_ids.shape[0]],
        workspace.publication_tile_counts,
    )
    torch.cumsum(
        workspace.publication_tile_counts,
        0,
        out=workspace.publication_tile_offsets,
    )
    workspace.publication_tile_offsets.sub_(
        workspace.publication_tile_counts
    )
    group_counts = workspace.publication_scale_document_counts
    group_counts.zero_()
    sparse_tree_compact_out(
        source_scale_ids,
        source_document_ids,
        source_ordinals,
        source_logical_row_count,
        selected_successor_masks,
        workspace.selected_scale_major_masks[: source_scale_ids.shape[0]],
        workspace.publication_tile_counts,
        workspace.publication_tile_offsets,
        workspace.route_scale_ids,
        workspace.route_document_ids,
        workspace.route_ordinals,
        workspace.route_successor_masks,
        group_counts,
        workspace.logical_row_count,
        workspace.status,
        workspace.required_row_capacity,
        document_capacity=workspace.document_capacity,
    )
    counts = group_counts.view(
        workspace.scale_capacity, workspace.document_capacity
    )
    inclusive_groups = group_counts.cumsum(0).view_as(counts)
    exclusive_groups = inclusive_groups - counts
    workspace.scale_document_offsets[
        :scale_count, :document_count
    ].copy_(exclusive_groups[:scale_count, :document_count])
    workspace.scale_document_offsets[
        :scale_count, document_count
    ].copy_(inclusive_groups[:scale_count, document_count - 1])
    workspace.scale_offsets[:scale_count].copy_(
        exclusive_groups[:scale_count, 0]
    )
    terminal = inclusive_groups[scale_count - 1, document_count - 1]
    workspace.scale_offsets[scale_count].copy_(terminal)
    workspace.root_capacities[:document_count].copy_(
        counts[0, :document_count]
    )
    finalize_counted_route(
        workspace,
        document_count=document_count,
        scale_count=scale_count,
    )



__all__ = ["publish_counted_selected_route"]
