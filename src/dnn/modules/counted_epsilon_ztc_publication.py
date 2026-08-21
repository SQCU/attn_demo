"""Device-controlled publication of one compact epsilon-ZTC field program."""

from __future__ import annotations

import os

import torch
from de_fault_transformer.cuda_graph_control import cuda_graph_device_if
from quack.sparse_tree_frontier import sparse_tree_frontier_out
from quack.sparse_tree_policy import sample_sparse_tree_policy_masks_out
from quack.sparse_tree_program_publication import (
    sparse_tree_program_finish_out,
    sparse_tree_program_initialize_out,
    sparse_tree_program_prepare_out,
)

from .counted_epsilon_ztc_route_execution import finalize_counted_route
from .counted_epsilon_ztc_route_selected import publish_counted_selected_route
from .counted_epsilon_ztc_route_workspace import (
    CountedEpsilonZTCRouteWorkspace,
)
from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
)
from .epsilon_ztc_field_rvq import EpsilonZTCFieldRVQ
from .epsilon_ztc_field_types import EpsilonZTCFieldRVQCode
from .epsilon_ztc_sample_weighting import EpsilonZTCSampleWeighting


def _stage_publication_operands(
    workspace: CountedEpsilonZTCRouteWorkspace,
    code: EpsilonZTCFieldRVQCode,
    log_relative_epsilon: torch.Tensor,
    field_geometry: torch.Tensor,
    rejection_w_own: torch.Tensor,
    rejection_w_sibling_deviation: torch.Tensor,
    rejection_w_concentration: torch.Tensor,
    rejection_budget: torch.Tensor,
    route_rng_state: torch.Tensor,
    *,
    minimum_threshold_scale: int,
    budget_minimum_scale: int,
    scale_count: int,
) -> None:
    """Asynchronously stage varying operands into graph-stable device slots."""

    public = workspace.publication
    document_count = field_geometry.shape[0]
    public.code_token_ids.zero_()
    public.code_token_ids[: code.token_ids.shape[0]].copy_(code.token_ids)
    public.code_token_document_offsets.zero_()
    public.code_token_document_offsets[
        : code.token_document_offsets.shape[0]
    ].copy_(code.token_document_offsets)
    public.code_active_stage_counts.zero_()
    public.code_active_stage_counts[
        : code.active_stage_counts.shape[0]
    ].copy_(code.active_stage_counts)
    public.field_geometry.zero_()
    public.field_geometry[:document_count].copy_(field_geometry)
    public.log_relative_epsilon.zero_()
    public.log_relative_epsilon[:document_count].copy_(log_relative_epsilon)
    public.rejection_w_own.zero_()
    public.rejection_w_own[:document_count].copy_(rejection_w_own)
    public.rejection_w_sibling_deviation.zero_()
    public.rejection_w_sibling_deviation[:document_count].copy_(
        rejection_w_sibling_deviation
    )
    public.rejection_w_concentration.zero_()
    public.rejection_w_concentration[:document_count].copy_(
        rejection_w_concentration
    )
    public.rejection_budget.fill_(-1)
    public.rejection_budget[:document_count].copy_(rejection_budget)
    public.route_rng_state.copy_(route_rng_state)
    public.active_document_count.fill_(document_count)
    public.active_scale_count.fill_(scale_count)
    public.minimum_threshold_scale.fill_(minimum_threshold_scale)
    public.budget_minimum_scale.fill_(budget_minimum_scale)


def _initialize_publication(
    workspace: CountedEpsilonZTCRouteWorkspace,
    sample_weighting: EpsilonZTCSampleWeighting,
) -> None:
    public = workspace.publication
    sparse_tree_program_initialize_out(
        public.field_geometry,
        public.active_document_count,
        public.active_scale_count,
        public.rejection_budget,
        workspace.current_document_ids,
        workspace.current_ordinals,
        workspace.current_count,
        workspace.current_document_offsets,
        workspace.root_capacities,
        workspace.next_document_counts,
        workspace.scale_offsets,
        workspace.scale_counts,
        workspace.scale_document_offsets,
        public.active_documents,
        public.remaining_budgets,
        public.loop_predicate,
        workspace.current_scale,
        public.route_base,
        public.zero,
        workspace.status,
        workspace.required_row_capacity,
    )
    sample_weighting.publish_document_budgets(
        active_documents=public.active_documents,
        supplied_budgets=public.rejection_budget,
        minimum_scale=public.budget_minimum_scale,
        root_capacities=workspace.root_capacities,
        document_count=public.active_document_count,
        rng_state=public.route_rng_state,
        output_budgets=public.remaining_budgets,
    )
    # Lattice state: scale ids poisoned so the closure's address check
    # rejects unwritten rows; budgets effectively unbounded so the lattice
    # build reaches every admitted scale regardless of the sampling budget.
    public.lattice_scale_ids.fill_(-1)
    public.lattice_valid_masks.zero_()
    public.lattice_budgets.fill_(1 << 60)
    workspace.selected_scale_major_masks.zero_()


def _publication_wave(
    workspace: CountedEpsilonZTCRouteWorkspace,
    field_decode_workspace: CountedEpsilonZTCFieldRVQWorkspace,
    rvq: EpsilonZTCFieldRVQ,
    sample_weighting: EpsilonZTCSampleWeighting,
) -> None:
    public = workspace.publication
    frontier_tile_count = (workspace.row_capacity + 255) // 256
    valid_successor_masks = workspace.mask.selected_masks[
        : workspace.row_capacity
    ]
    selected_successor_masks = workspace.selected_scale_major_masks[
        : workspace.row_capacity
    ]
    sparse_tree_program_prepare_out(
        public.field_geometry,
        public.active_scale_count,
        workspace.current_document_ids,
        workspace.current_ordinals,
        workspace.current_count,
        workspace.current_document_offsets,
        workspace.current_scale,
        workspace.scale_offsets,
        workspace.scale_counts,
        workspace.scale_document_offsets,
        workspace.source_to_sequence,
        workspace.sequence_scale_ids,
        workspace.route_document_ids,
        workspace.route_scale_ids,
        workspace.route_ordinals,
        valid_successor_masks,
        workspace.child_capacities,
        public.route_base,
        workspace.status,
        workspace.required_row_capacity,
    )
    decoded_field = rvq.decode_counted(
        public.code_token_ids,
        public.code_token_document_offsets,
        public.code_active_stage_counts,
        workspace.current_document_ids,
        workspace.current_document_offsets,
        (workspace.sequence_scale_ids, workspace.current_ordinals),
        public.zero,
        workspace.current_count,
        field_decode_workspace,
    )
    sample_sparse_tree_policy_masks_out(
        sample_weighting.tree_function,
        sample_weighting.tree_operands(
            field=decoded_field,
            source_to_sequence=workspace.source_to_sequence,
            estimator_selections=public.active_documents,
            active_documents=public.active_documents,
            document_log_epsilon=public.log_relative_epsilon,
            w_own=public.rejection_w_own,
            w_sibling_deviation=public.rejection_w_sibling_deviation,
            w_concentration=public.rejection_w_concentration,
            minimum_threshold_scale=public.minimum_threshold_scale,
            published_budgets=public.remaining_budgets,
            budget_minimum_scale=public.budget_minimum_scale,
        ),
        workspace.sequence_scale_ids,
        workspace.current_document_ids,
        workspace.current_ordinals,
        valid_successor_masks,
        workspace.current_count,
        workspace.document_capacity,
        public.route_rng_state,
        public.active_scale_count,
        selected_successor_masks,
        workspace.rejection_candidate_counts,
    )
    sparse_tree_frontier_out(
        workspace.current_ordinals,
        workspace.current_document_ids,
        workspace.current_count,
        selected_successor_masks,
        workspace.child_capacities,
        workspace.current_scale,
        public.zero,
        public.zero,
        workspace.route_successor_masks,
        public.route_base,
        workspace.next_ordinals,
        workspace.next_document_ids,
        workspace.next_document_counts,
        workspace.next_count,
        workspace.candidate_row_count,
        workspace.selected_row_count,
        workspace.avoided_row_count,
        workspace.overflow_count,
        workspace.use_streaming,
        workspace.publication_tile_counts[:frontier_tile_count],
        workspace.publication_tile_offsets[:frontier_tile_count],
    )
    sparse_tree_program_finish_out(
        workspace.next_document_ids,
        workspace.next_ordinals,
        workspace.next_count,
        workspace.next_document_counts,
        workspace.current_document_ids,
        workspace.current_ordinals,
        workspace.current_count,
        workspace.current_document_offsets,
        workspace.current_scale,
        public.active_scale_count,
        workspace.scale_offsets,
        workspace.scale_document_offsets,
        workspace.logical_row_count,
        public.active_documents,
        public.remaining_budgets,
        public.budget_minimum_scale,
        workspace.overflow_count,
        public.loop_predicate,
        workspace.status,
        workspace.required_row_capacity,
    )


def _lattice_wave(
    workspace: CountedEpsilonZTCRouteWorkspace,
) -> None:
    """Register one full scale of the address lattice and expand ALL valid
    children (breadth-complete build; no selection happens here)."""

    public = workspace.publication
    frontier_tile_count = (workspace.row_capacity + 255) // 256
    valid_successor_masks = workspace.mask.selected_masks[
        : workspace.row_capacity
    ]
    sparse_tree_program_prepare_out(
        public.field_geometry,
        public.active_scale_count,
        workspace.current_document_ids,
        workspace.current_ordinals,
        workspace.current_count,
        workspace.current_document_offsets,
        workspace.current_scale,
        workspace.scale_offsets,
        workspace.scale_counts,
        workspace.scale_document_offsets,
        workspace.source_to_sequence,
        workspace.sequence_scale_ids,
        public.lattice_document_ids,
        public.lattice_scale_ids,
        public.lattice_ordinals,
        valid_successor_masks,
        workspace.child_capacities,
        public.route_base,
        workspace.status,
        workspace.required_row_capacity,
    )
    sparse_tree_frontier_out(
        workspace.current_ordinals,
        workspace.current_document_ids,
        workspace.current_count,
        valid_successor_masks,
        workspace.child_capacities,
        workspace.current_scale,
        public.zero,
        public.zero,
        public.lattice_valid_masks,
        public.route_base,
        workspace.next_ordinals,
        workspace.next_document_ids,
        workspace.next_document_counts,
        workspace.next_count,
        workspace.candidate_row_count,
        workspace.selected_row_count,
        workspace.avoided_row_count,
        workspace.overflow_count,
        workspace.use_streaming,
        workspace.publication_tile_counts[:frontier_tile_count],
        workspace.publication_tile_offsets[:frontier_tile_count],
    )
    sparse_tree_program_finish_out(
        workspace.next_document_ids,
        workspace.next_ordinals,
        workspace.next_count,
        workspace.next_document_counts,
        workspace.current_document_ids,
        workspace.current_ordinals,
        workspace.current_count,
        workspace.current_document_offsets,
        workspace.current_scale,
        public.active_scale_count,
        workspace.scale_offsets,
        workspace.scale_document_offsets,
        workspace.logical_row_count,
        public.active_documents,
        public.lattice_budgets,
        public.budget_minimum_scale,
        workspace.overflow_count,
        public.loop_predicate,
        workspace.status,
        workspace.required_row_capacity,
    )


def _closure_leaf_to_trunk(
    workspace: CountedEpsilonZTCRouteWorkspace,
) -> None:
    """Set every parent edge bit whose child row selected anything.

    Membership in compaction is an AND over ancestor edge bits, so without
    this scan a rejected parent silently deletes descendants the field
    accepted.  The scan is the leaf-to-trunk OR closure from
    docs/eps-ztc-field-algorithms.md; each iteration is a full-parallel
    gather with a self-verifying address check, and (scale_capacity - 1)
    iterations reach the trunk from the deepest admitted scale.
    """

    public = workspace.publication
    capacity = workspace.row_capacity
    documents = public.lattice_document_ids[:capacity]
    scales = public.lattice_scale_ids[:capacity]
    ordinals = public.lattice_ordinals[:capacity]
    valid = public.lattice_valid_masks[:capacity]
    selected = workspace.selected_scale_major_masks[:capacity]
    offsets = workspace.scale_document_offsets
    flat_offsets = offsets.reshape(-1)
    stride = offsets.shape[-1]
    child_scale = scales + 1
    offset_index = (
        child_scale.clamp(0, offsets.shape[0] - 1) * stride
        + documents.clamp(0, stride - 1)
    ).clamp(0, flat_offsets.numel() - 1)
    child_base = flat_offsets.gather(0, offset_index)
    for _ in range(max(int(workspace.scale_capacity) - 1, 1)):
        additions = torch.zeros_like(selected)
        for slot in range(4):
            child_ordinal = 4 * ordinals + slot
            index = (child_base + child_ordinal).clamp(0, capacity - 1)
            addressed = (
                scales.gather(0, index).eq(child_scale)
                & documents.gather(0, index).eq(documents)
                & ordinals.gather(0, index).eq(child_ordinal)
                & valid.bitwise_and(1 << slot).ne(0)
            )
            child_selected = selected.gather(0, index).ne(0) & addressed
            additions = additions.bitwise_or(
                child_selected.to(torch.uint8) << slot
            )
        selected.bitwise_or_(additions)
    if os.environ.get("RVQ_LATTICE_DEBUG") and not (
        torch.cuda.is_current_stream_capturing()
    ):
        live = scales.ge(0)
        print(
            "RVQ_LATTICE_DEBUG "
            f"lattice_rows={int(live.sum())} "
            f"selected_rows={int((selected.ne(0) & live).sum())} "
            f"addressed_hits={int((addressed & live).sum())}",
            flush=True,
        )


def _breadth_sample_and_publish(
    workspace: CountedEpsilonZTCRouteWorkspace,
    field_decode_workspace: CountedEpsilonZTCFieldRVQWorkspace,
    rvq: EpsilonZTCFieldRVQ,
    sample_weighting: EpsilonZTCSampleWeighting,
) -> None:
    """Decode the field over the whole lattice, sample every edge in one
    flat parallel draw (training parity), close leaf-to-trunk, compact."""

    public = workspace.publication
    capacity = workspace.row_capacity
    public.lattice_count.copy_(workspace.logical_row_count.reshape(1))
    decoded_field = rvq.decode_counted(
        public.code_token_ids,
        public.code_token_document_offsets,
        public.code_active_stage_counts,
        public.lattice_document_ids,
        workspace.current_document_offsets,
        (public.lattice_scale_ids, public.lattice_ordinals),
        public.zero,
        public.lattice_count,
        field_decode_workspace,
    )
    sample_sparse_tree_policy_masks_out(
        sample_weighting.tree_function,
        sample_weighting.tree_operands(
            field=decoded_field,
            source_to_sequence=public.identity_sequence,
            estimator_selections=public.active_documents,
            active_documents=public.active_documents,
            document_log_epsilon=public.log_relative_epsilon,
            w_own=public.rejection_w_own,
            w_sibling_deviation=public.rejection_w_sibling_deviation,
            w_concentration=public.rejection_w_concentration,
            minimum_threshold_scale=public.minimum_threshold_scale,
            published_budgets=public.remaining_budgets,
            budget_minimum_scale=public.budget_minimum_scale,
        ),
        public.lattice_scale_ids,
        public.lattice_document_ids,
        public.lattice_ordinals,
        public.lattice_valid_masks[:capacity],
        public.lattice_count,
        workspace.document_capacity,
        public.route_rng_state,
        public.active_scale_count,
        workspace.selected_scale_major_masks[:capacity],
        workspace.rejection_candidate_counts,
    )
    _closure_leaf_to_trunk(workspace)
    publish_counted_selected_route(
        workspace,
        source_document_ids=public.lattice_document_ids,
        source_scale_ids=public.lattice_scale_ids,
        source_ordinals=public.lattice_ordinals,
        source_logical_row_count=public.lattice_count,
        selected_successor_masks=(
            workspace.selected_scale_major_masks[:capacity]
        ),
        document_count=workspace.document_capacity,
        scale_count=workspace.scale_capacity,
    )


def capture_counted_epsilon_ztc_program(
    workspace: CountedEpsilonZTCRouteWorkspace,
    field_decode_workspace: CountedEpsilonZTCFieldRVQWorkspace,
    rvq: EpsilonZTCFieldRVQ,
    sample_weighting: EpsilonZTCSampleWeighting,
) -> None:
    """Capture the workspace-owned program once during workspace setup."""

    with torch.no_grad():
        _initialize_publication(workspace, sample_weighting)
        _lattice_wave(workspace)
        _breadth_sample_and_publish(
            workspace, field_decode_workspace, rvq, sample_weighting
        )
        graph = workspace.publication.graph_program.graph
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            _initialize_publication(workspace, sample_weighting)
            torch.not_equal(
                workspace.publication.loop_predicate,
                0,
                out=workspace.publication.graph_predicate,
            )
            for _ in range(workspace.scale_capacity):
                with cuda_graph_device_if(
                    workspace.publication.graph_predicate
                ):
                    _lattice_wave(workspace)
                    torch.not_equal(
                        workspace.publication.loop_predicate,
                        0,
                        out=workspace.publication.graph_predicate,
                    )
            _breadth_sample_and_publish(
                workspace,
                field_decode_workspace,
                rvq,
                sample_weighting,
            )


def publish_counted_epsilon_ztc_program(
    *,
    workspace: CountedEpsilonZTCRouteWorkspace,
    field_decode_workspace: CountedEpsilonZTCFieldRVQWorkspace,
    rvq: EpsilonZTCFieldRVQ,
    code: EpsilonZTCFieldRVQCode,
    log_relative_epsilon: torch.Tensor,
    field_geometry: torch.Tensor,
    rejection_w_own: torch.Tensor,
    rejection_w_sibling_deviation: torch.Tensor,
    rejection_w_concentration: torch.Tensor,
    rejection_budget: torch.Tensor,
    route_rng_state: torch.Tensor,
    rejection_minimum_threshold_scale: int,
    rejection_budget_minimum_scale: int,
    scale_count: int,
) -> None:
    """Stage one encoding and replay its workspace-owned publication graph.

    Runtime performs no capture and no depth-dependent host work.  Capacity-
    static device IF nodes expose only the live parent-to-child dependencies;
    every row inside a live frontier is processed in parallel by the shared
    RVQ, policy, and frontier modules.  The encoding contains no row-address
    carrier.
    """

    with torch.no_grad():
        _stage_publication_operands(
            workspace,
            code,
            log_relative_epsilon,
            field_geometry,
            rejection_w_own,
            rejection_w_sibling_deviation,
            rejection_w_concentration,
            rejection_budget,
            route_rng_state,
            minimum_threshold_scale=rejection_minimum_threshold_scale,
            budget_minimum_scale=rejection_budget_minimum_scale,
            scale_count=scale_count,
        )
        workspace.publication.graph_program.graph.replay()


__all__ = [
    "capture_counted_epsilon_ztc_program",
    "publish_counted_epsilon_ztc_program",
]
