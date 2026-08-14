"""One counted epsilon-ZTC route operation for training and public decode."""

from __future__ import annotations

from typing import NamedTuple

import torch

from src.data.ztc_publication import apply_counted_rejection_budget

from src.data.sparse_multilod import (
    SparseTreeExecution,
    SparseTreeRoute,
)

from .epsilon_ztc_field import EpsilonZTCFieldRVQ, EpsilonZTCFieldRVQCode
from .counted_epsilon_ztc_route import (
    CountedEpsilonZTCRouteWorkspace,
    advance_counted_route,
    finalize_counted_route,
    initialize_counted_route,
    counted_route_supervision,
    publish_counted_route_index_wave,
)
from .epsilon_ztc_mask_logits_triton import fill_counted_epsilon_ztc_argmax_masks


class CountedEpsilonZTCRoute(NamedTuple):
    """The complete bounded route result used by every decode site."""

    route: SparseTreeRoute
    execution: SparseTreeExecution
    nll_sum: torch.Tensor | None
    correct_count: torch.Tensor | None
    supervised_count: torch.Tensor | None


def execute_stable_counted_epsilon_ztc_route(
    *,
    workspace: CountedEpsilonZTCRouteWorkspace,
    rvq: EpsilonZTCFieldRVQ,
    code: EpsilonZTCFieldRVQCode,
    log_relative_epsilon: torch.Tensor,
    field_geometry: torch.Tensor,
    target_route: SparseTreeRoute | None,
    target_log_critical_epsilon: torch.Tensor | None,
    estimator_selections: torch.Tensor | None,
    rejection_w_own: torch.Tensor,
    rejection_w_sibling_deviation: torch.Tensor,
    rejection_w_concentration: torch.Tensor,
    rejection_budget: torch.Tensor,
    rejection_tiebreak_seed: torch.Tensor,
    minimum_stream_scale: torch.Tensor,
    avoided_row_threshold: torch.Tensor,
    rejection_minimum_threshold_scale: int,
    rejection_budget_minimum_scale: int,
    scale_count: int,
) -> CountedEpsilonZTCRoute:
    """Lower one shared A/B tree through reusable Kcap device state."""

    document_count = field_geometry.shape[0]
    if scale_count > workspace.scale_capacity:
        raise ValueError("active route depth exceeds the allocated scale arena")
    training = target_route is not None
    if training:
        target_documents = target_route.document_ids
        target_scales = target_route.scale_ids
        target_ordinals = target_route.ordinals
        target_successor_masks = target_route.successor_masks
        if target_log_critical_epsilon is None:
            raise ValueError("training routes require the authoritative field")
        target_count = target_route.logical_row_count
    def closure() -> None:
        initialize_counted_route(
            workspace,
            field_geometry,
            document_count=document_count,
            scale_count=scale_count,
        )
        # Tree support advances by depth, while every Morton address within a
        # wave is independent. The loop authors one fixed CUDA graph once;
        # steady execution is a single graph replay and never re-enters Python.
        for scale in range(scale_count):
            (
                documents,
                ordinals,
                logical_count,
                row_base,
                document_offsets,
            ) = publish_counted_route_index_wave(
                workspace,
                scale=scale,
                document_count=document_count,
            )
            with torch.no_grad():
                decoded_field = rvq.decode_counted(
                    code.token_ids,
                    code.token_document_offsets,
                    code.active_stage_counts,
                    documents,
                    document_offsets,
                    (workspace.route_scale_ids, ordinals),
                    row_base,
                    logical_count,
                    workspace.field_decode,
                )
                if training:
                    selected_masks = counted_route_supervision(
                        decoded_field.log_critical_epsilon,
                        decoded_field.precision,
                        workspace.route_scale_ids,
                        documents,
                        ordinals,
                        row_base,
                        logical_count,
                        log_relative_epsilon,
                        field_geometry,
                        rejection_w_own,
                        rejection_w_sibling_deviation,
                        rejection_w_concentration,
                        rejection_minimum_threshold_scale,
                        scale_count,
                        target_documents,
                        target_scales,
                        target_ordinals,
                        target_successor_masks,
                        target_log_critical_epsilon,
                        target_count,
                        estimator_selections,
                        workspace.mask,
                    )[0]
                else:
                    selected_masks = workspace.mask.selected_masks
                    fill_counted_epsilon_ztc_argmax_masks(
                        decoded_field.log_critical_epsilon,
                        decoded_field.precision,
                        workspace.route_scale_ids,
                        documents,
                        ordinals,
                        row_base,
                        logical_count,
                        log_relative_epsilon,
                        field_geometry,
                        rejection_w_own,
                        rejection_w_sibling_deviation,
                        rejection_w_concentration,
                        rejection_minimum_threshold_scale,
                        scale_count,
                        selected_masks,
                    )
                apply_counted_rejection_budget(
                    selected_masks=selected_masks,
                    document_ids=documents,
                    scale_ids=workspace.route_scale_ids,
                    ordinals=ordinals,
                    row_base=row_base,
                    logical_row_count=logical_count,
                    budgets=rejection_budget,
                    tiebreak_seeds=rejection_tiebreak_seed,
                    candidate_counts=workspace.rejection_candidate_counts,
                    budget_minimum_scale=rejection_budget_minimum_scale,
                )
            advance_counted_route(
                workspace,
                selected_masks,
                field_geometry,
                minimum_stream_scale,
                avoided_row_threshold,
                scale=scale,
                scale_count=scale_count,
                document_count=document_count,
            )
        finalize_counted_route(
            workspace,
            document_count=document_count,
            scale_count=scale_count,
        )

    graph_tensors = [
        code.token_ids,
        code.token_document_offsets,
        code.active_stage_counts,
        log_relative_epsilon,
        field_geometry,
        rejection_w_own,
        rejection_w_sibling_deviation,
        rejection_w_concentration,
        rejection_budget,
        rejection_tiebreak_seed,
        minimum_stream_scale,
        avoided_row_threshold,
    ]
    if training:
        graph_tensors.extend((
            target_documents,
            target_scales,
            target_ordinals,
            target_successor_masks,
            target_log_critical_epsilon,
            target_count,
            estimator_selections,
        ))
    graph_key = (
        int(training),
        document_count,
        scale_count,
        *(tensor.data_ptr() for tensor in graph_tensors),
    )
    if workspace.captured_route_scale_count != scale_count:
        workspace.captured_route_graphs.clear()
        workspace.captured_route_scale_count = scale_count
    graph = workspace.captured_route_graphs.get(graph_key)
    if graph is None:
        current_stream = torch.cuda.current_stream(field_geometry.device)
        capture_stream = torch.cuda.Stream(device=field_geometry.device)
        capture_stream.wait_stream(current_stream)
        with torch.cuda.stream(capture_stream):
            closure()
        capture_stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            closure()
        current_stream.wait_stream(capture_stream)
        workspace.captured_route_graphs[graph_key] = graph
    else:
        graph.replay()

    nll_sum = None
    correct_count = None
    supervised_count = None
    if training:
        field = rvq.decode_counted_sequence(
            code.token_ids,
            code.token_document_offsets,
            code.active_stage_counts,
            workspace.content_document_offsets[: document_count + 1],
            (workspace.sequence_scale_ids, workspace.sequence_ordinals),
            workspace.logical_row_count,
            workspace.field_decode,
        )
        zero = workspace.scale_offsets[:1]
        documents = workspace.field_decode.document_ids
        _, nll_sum, correct_count, supervised_count = counted_route_supervision(
            field.log_critical_epsilon,
            field.precision,
            workspace.sequence_scale_ids,
            documents,
            workspace.sequence_ordinals,
            zero,
            workspace.logical_row_count,
            log_relative_epsilon,
            field_geometry,
            rejection_w_own,
            rejection_w_sibling_deviation,
            rejection_w_concentration,
            rejection_minimum_threshold_scale,
            scale_count,
            target_documents,
            target_scales,
            target_ordinals,
            target_successor_masks,
            target_log_critical_epsilon,
            target_count,
            estimator_selections,
            workspace.mask,
        )
    route = SparseTreeRoute(
        successor_masks=workspace.route_successor_masks,
        document_ids=workspace.route_document_ids,
        scale_ids=workspace.route_scale_ids,
        ordinals=workspace.route_ordinals,
        logical_row_count=workspace.logical_row_count,
        scale_offsets=workspace.scale_offsets[: scale_count + 1],
        scale_document_offsets=workspace.scale_document_offsets[
            :scale_count, : document_count + 1
        ],
        root_capacities=workspace.root_capacities[:document_count],
    )
    execution = SparseTreeExecution(
        document_ids=workspace.route_document_ids,
        scale_ids=workspace.route_scale_ids,
        ordinals=workspace.route_ordinals,
        logical_row_count=workspace.logical_row_count,
        scale_offsets=workspace.scale_offsets[: scale_count + 1],
        scale_document_offsets=workspace.scale_document_offsets[
            :scale_count, : document_count + 1
        ],
        content_document_offsets=workspace.content_document_offsets[
            : document_count + 1
        ],
        source_to_sequence=workspace.source_to_sequence,
        sequence_index_base=0,
        sequence_scale_ids=workspace.sequence_scale_ids,
        sequence_ordinals=workspace.sequence_ordinals,
    )
    return CountedEpsilonZTCRoute(
        route=route,
        execution=execution,
        nll_sum=nll_sum,
        correct_count=correct_count,
        supervised_count=supervised_count,
    )


def epsilon_ztc_field_positions(
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact scale/Morton coordinates independent of route density.

    Keeping the two integer coordinates separate is collision-free across the
    complete signed-int64 address domain.  In particular, scale depth consumes
    no Morton-ordinal bits and no high ordinal bits are silently truncated.
    """

    return scale_ids, ordinals


__all__ = [
    "CountedEpsilonZTCRoute",
    "epsilon_ztc_field_positions",
    "execute_stable_counted_epsilon_ztc_route",
]
