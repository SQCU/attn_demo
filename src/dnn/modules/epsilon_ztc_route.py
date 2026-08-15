"""One counted epsilon-ZTC route operation for training and public decode."""

from __future__ import annotations

from typing import NamedTuple

import torch
from de_fault_transformer.counted_terminal import counted_gather_rows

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
    publish_counted_selected_route,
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
    target_execution: SparseTreeExecution | None,
    target_execution_logical_terminal: torch.Tensor | None,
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
        if (
            target_execution is None
            or target_execution_logical_terminal is None
        ):
            raise ValueError("training routes require a resident execution")
        target_documents = target_route.document_ids
        target_scales = target_route.scale_ids
        target_ordinals = target_route.ordinals
        target_successor_masks = target_route.successor_masks
        if target_log_critical_epsilon is None:
            raise ValueError("training routes require the authoritative field")
        target_count = target_route.logical_row_count
        field = rvq.decode_counted_sequence(
            code.token_ids,
            code.token_document_offsets,
            code.active_stage_counts,
            target_execution.content_document_offsets,
            (
                target_execution.sequence_scale_ids,
                target_execution.sequence_ordinals,
            ),
            target_execution_logical_terminal,
            workspace.field_decode,
        )
        sequence_documents = workspace.field_decode.document_ids
        (
            selected_sequence_masks,
            nll_sum,
            correct_count,
            supervised_count,
        ) = counted_route_supervision(
            field.log_critical_epsilon,
            field.precision,
            target_execution.sequence_scale_ids,
            sequence_documents,
            target_execution.sequence_ordinals,
            target_execution.scale_offsets[:1],
            target_execution_logical_terminal,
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
        selected_scale_major_masks = counted_gather_rows(
            selected_sequence_masks[:, None],
            target_execution.source_to_sequence,
            target_execution_logical_terminal,
            target_execution_logical_terminal,
        )[:, 0]
        selected_scale_major_masks.bitwise_and_(target_successor_masks)
        with torch.no_grad():
            apply_counted_rejection_budget(
                selected_masks=selected_scale_major_masks,
                document_ids=target_documents,
                scale_ids=target_scales,
                ordinals=target_ordinals,
                row_base=target_execution.scale_offsets[:1],
                logical_row_count=target_count,
                budgets=rejection_budget,
                tiebreak_seeds=rejection_tiebreak_seed,
                candidate_counts=workspace.rejection_candidate_counts,
                budget_minimum_scale=rejection_budget_minimum_scale,
            )
            publish_counted_selected_route(
                workspace,
                source_document_ids=target_documents,
                source_scale_ids=target_scales,
                source_ordinals=target_ordinals,
                source_logical_row_count=target_count,
                selected_successor_masks=selected_scale_major_masks,
                document_count=document_count,
                scale_count=scale_count,
            )
    else:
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

        nll_sum = None
        correct_count = None
        supervised_count = None
    route = SparseTreeRoute(
        successor_masks=(
            workspace.route_successor_masks[: workspace.row_capacity]
        ),
        document_ids=workspace.route_document_ids[: workspace.row_capacity],
        scale_ids=workspace.route_scale_ids[: workspace.row_capacity],
        ordinals=workspace.route_ordinals[: workspace.row_capacity],
        logical_row_count=workspace.logical_row_count,
        scale_offsets=workspace.scale_offsets[: scale_count + 1],
        scale_document_offsets=workspace.scale_document_offsets[
            :scale_count, : document_count + 1
        ],
        root_capacities=workspace.root_capacities[:document_count],
    )
    execution = SparseTreeExecution(
        document_ids=workspace.route_document_ids[: workspace.row_capacity],
        scale_ids=workspace.route_scale_ids[: workspace.row_capacity],
        ordinals=workspace.route_ordinals[: workspace.row_capacity],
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
