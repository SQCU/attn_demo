"""Device-controlled publication of one compact epsilon-ZTC field program."""

from __future__ import annotations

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
        public.estimator_selections,
        public.remaining_budgets,
        public.loop_predicate,
        workspace.current_scale,
        public.route_base,
        public.zero,
        workspace.status,
        workspace.required_row_capacity,
    )
    sample_weighting.publish_document_budgets(
        estimator_selections=sample_weighting.select_budget_documents(
            public.estimator_selections,
            public.estimator_selections,
        ),
        supplied_budgets=public.rejection_budget,
        minimum_scale=public.budget_minimum_scale,
        root_capacities=workspace.root_capacities,
        document_count=public.active_document_count,
        rng_state=public.route_rng_state,
        output_budgets=public.remaining_budgets,
    )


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
            estimator_selections=public.estimator_selections,
            budget_selections=sample_weighting.select_budget_documents(
                public.estimator_selections,
                public.estimator_selections,
            ),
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
        public.estimator_selections,
        public.remaining_budgets,
        public.budget_minimum_scale,
        workspace.overflow_count,
        public.loop_predicate,
        workspace.status,
        workspace.required_row_capacity,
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
        _publication_wave(
            workspace, field_decode_workspace, rvq, sample_weighting
        )
        finalize_counted_route(
            workspace,
            document_count=workspace.document_capacity,
            scale_count=workspace.scale_capacity,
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
                    _publication_wave(
                        workspace,
                        field_decode_workspace,
                        rvq,
                        sample_weighting,
                    )
                    torch.not_equal(
                        workspace.publication.loop_predicate,
                        0,
                        out=workspace.publication.graph_predicate,
                    )
            finalize_counted_route(
                workspace,
                document_count=workspace.document_capacity,
                scale_count=workspace.scale_capacity,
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
