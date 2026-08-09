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
    nll_sum: torch.Tensor
    correct_count: torch.Tensor
    supervised_count: torch.Tensor


def execute_stable_counted_epsilon_ztc_route(
    *,
    workspace: CountedEpsilonZTCRouteWorkspace,
    rvq: EpsilonZTCFieldRVQ,
    code: EpsilonZTCFieldRVQCode,
    log_relative_epsilon: torch.Tensor,
    document_scale_capacities: torch.Tensor,
    target_route: SparseTreeRoute,
    straight_through_field: ContinuousEpsilonZTCField,
    straight_through_execution: SparseTreeExecution,
    estimator_selections: torch.Tensor,
    rng_keys: torch.Tensor,
    rng_counter: torch.Tensor,
    sampling_temperatures: torch.Tensor,
) -> CountedEpsilonZTCRoute:
    """Lower one complete B tree through reusable Kcap device state."""

    document_count = document_scale_capacities.shape[0]
    scale_count = document_scale_capacities.shape[1]
    initialize_counted_route(
        workspace,
        document_scale_capacities[:, 0],
        document_count=document_count,
        scale_count=scale_count,
    )
    target_documents = target_route.document_ids
    target_scales = target_route.scale_ids
    target_ordinals = target_route.ordinals
    target_masks = target_route.successor_masks
    target_count = target_route.logical_row_count
    nll_sums = []
    correct_counts = []
    supervised_counts = []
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
        nll_sum, correct_count, supervised_count = counted_route_supervision(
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
        nll_sums.append(nll_sum)
        correct_counts.append(correct_count)
        supervised_counts.append(supervised_count)
        advance_counted_route(
            workspace,
            logits,
            target_documents,
            target_scales,
            target_ordinals,
            target_masks,
            target_count,
            estimator_selections,
            rng_keys,
            rng_counter,
            sampling_temperatures,
            document_scale_capacities,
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
        nll_sum=torch.stack(tuple(nll_sums)).sum(),
        correct_count=torch.stack(tuple(correct_counts)).sum(),
        supervised_count=torch.stack(tuple(supervised_counts)).sum(),
    )


def epsilon_ztc_field_positions(
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
) -> torch.Tensor:
    """Return exact scale/Morton coordinates independent of route density.

    Keeping the two integer coordinates separate is collision-free across the
    complete signed-int64 address domain.  In particular, scale depth consumes
    no Morton-ordinal bits and no high ordinal bits are silently truncated.
    """

    return torch.stack((
        scale_ids.to(torch.int64),
        ordinals.to(torch.int64),
    ), dim=-1)


__all__ = [
    "CountedEpsilonZTCRoute",
    "epsilon_ztc_field_positions",
    "execute_stable_counted_epsilon_ztc_route",
]
