"""One counted epsilon-ZTC route operation for training and public decode."""

from __future__ import annotations

from typing import NamedTuple

import torch

from src.data.sparse_multilod import (
    SparseTreeExecution,
    SparseTreeRoute,
)

from .epsilon_ztc_field import (
    ContinuousEpsilonZTCField,
    EpsilonZTCFieldRVQ,
    EpsilonZTCFieldRVQCode,
)
from .counted_epsilon_ztc_route import (
    CountedEpsilonZTCRouteWorkspace,
    advance_counted_route,
    finalize_counted_route,
    initialize_counted_route,
    counted_route_supervision,
    publish_counted_route_frontier,
)
from .epsilon_ztc_mask_logits_triton import counted_epsilon_ztc_mask_logits
from .sparse_route_join_triton import sparse_route_address_select_join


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
    document_scale_capacities: torch.Tensor,
    target_route: SparseTreeRoute | None,
    straight_through_field: ContinuousEpsilonZTCField | None,
    straight_through_execution: SparseTreeExecution | None,
    estimator_selections: torch.Tensor | None,
) -> CountedEpsilonZTCRoute:
    """Lower one complete B tree through reusable Kcap device state."""

    document_count = document_scale_capacities.shape[0]
    scale_count = document_scale_capacities.shape[1]
    if scale_count < 1:
        raise ValueError("epsilon-ZTC routing requires at least one scale")
    if document_count > workspace.document_capacity:
        raise ValueError(
            "route document count exceeds the caller-owned workspace"
        )
    if scale_count > workspace.scale_capacity:
        raise ValueError("route scale count exceeds the caller-owned workspace")
    training = target_route is not None
    training_operands = (
        straight_through_field,
        straight_through_execution,
        estimator_selections,
    )
    if training != all(operand is not None for operand in training_operands):
        raise ValueError(
            "GT supervision, straight-through field, and sampling controls "
            "must be supplied together"
        )
    if training:
        if estimator_selections.shape != (document_count,):
            raise ValueError(
                "estimator selections must contain one value per document"
            )
    initialize_counted_route(
        workspace,
        document_scale_capacities[:, 0],
        document_count=document_count,
        scale_count=scale_count,
    )
    if training:
        target_documents = target_route.document_ids
        target_scales = target_route.scale_ids
        target_ordinals = target_route.ordinals
        target_masks = target_route.successor_masks
        target_count = target_route.logical_row_count
    else:
        # Valid pointers; unsupervised public lowering compiles out GT reads.
        target_documents = workspace.route_document_ids
        target_scales = workspace.route_scale_ids
        target_ordinals = workspace.route_ordinals
        target_masks = workspace.route_successor_masks
        target_count = workspace.logical_row_count
        estimator_selections = workspace.route_successor_masks
    nll_sum = None
    correct_count = None
    supervised_count = None
    for scale in range(scale_count):
        (
            documents,
            ordinals,
            logical_count,
            row_base,
            document_offsets,
        ) = publish_counted_route_frontier(
            workspace,
            scale=scale,
            document_count=document_count,
        )
        field = rvq.decode_counted(
            code.token_ids,
            code.token_document_offsets,
            documents,
            document_offsets,
            scale,
            ordinals,
            row_base,
            logical_count,
        )
        if training:
            locations = sparse_route_address_select_join(
                query_scale=scale,
                query_documents=documents,
                query_ordinals=ordinals,
                query_row_base=row_base,
                logical_query_count=logical_count,
                source_scales=straight_through_execution.scale_ids,
                source_documents=straight_through_execution.document_ids,
                source_ordinals=straight_through_execution.ordinals,
                logical_source_count=straight_through_execution.logical_row_count,
                source_to_sequence=straight_through_execution.source_to_sequence,
                query_values=field.log_critical_epsilon,
                source_values=straight_through_field.log_critical_epsilon,
                source_index_base=straight_through_execution.sequence_index_base,
                workspace=workspace.location_address_joins[scale],
            )
            precisions = sparse_route_address_select_join(
                query_scale=scale,
                query_documents=documents,
                query_ordinals=ordinals,
                query_row_base=row_base,
                logical_query_count=logical_count,
                source_scales=straight_through_execution.scale_ids,
                source_documents=straight_through_execution.document_ids,
                source_ordinals=straight_through_execution.ordinals,
                logical_source_count=straight_through_execution.logical_row_count,
                source_to_sequence=straight_through_execution.source_to_sequence,
                query_values=field.precision,
                source_values=straight_through_field.precision,
                source_index_base=straight_through_execution.sequence_index_base,
                workspace=workspace.precision_address_joins[scale],
            )
            field = ContinuousEpsilonZTCField(locations, precisions)
        logits = counted_epsilon_ztc_mask_logits(
            field.log_critical_epsilon,
            field.precision,
            documents,
            row_base,
            logical_count,
            log_relative_epsilon,
        )
        if training:
            scale_nll, scale_correct, scale_supervised = counted_route_supervision(
                logits,
                documents,
                ordinals,
                row_base,
                logical_count,
                target_documents,
                target_scales,
                target_ordinals,
                target_masks,
                target_count,
                scale=scale,
            )
            if scale == 0:
                nll_sum = scale_nll
                correct_count = scale_correct
                supervised_count = scale_supervised
            else:
                nll_sum = nll_sum + scale_nll
                correct_count = correct_count + scale_correct
                supervised_count = supervised_count + scale_supervised
        advance_counted_route(
            workspace,
            logits,
            target_documents,
            target_scales,
            target_ordinals,
            target_masks,
            target_count,
            estimator_selections,
            document_scale_capacities,
            supervised=training,
            scale=scale,
            scale_count=scale_count,
            document_count=document_count,
        )
    finalize_counted_route(
        workspace,
        document_count=document_count,
        scale_count=scale_count,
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
        root_capacities=document_scale_capacities[:, 0],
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

    if scale_ids.dtype != torch.int64 or ordinals.dtype != torch.int64:
        raise TypeError("epsilon-ZTC coordinates must already be exact int64 tensors")
    return scale_ids, ordinals


__all__ = [
    "CountedEpsilonZTCRoute",
    "epsilon_ztc_field_positions",
    "execute_stable_counted_epsilon_ztc_route",
]
