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
    publish_counted_route_index_wave,
)
from .epsilon_ztc_mask_logits_triton import fill_counted_epsilon_ztc_argmax_masks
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
    field_geometry: torch.Tensor,
    target_route: SparseTreeRoute | None,
    target_log_critical_epsilon: torch.Tensor | None,
    straight_through_field: ContinuousEpsilonZTCField | None,
    straight_through_execution: SparseTreeExecution | None,
    estimator_selections: torch.Tensor | None,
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
                    locations = sparse_route_address_select_join(
                        query_scales=workspace.route_scale_ids,
                        query_documents=documents,
                        query_ordinals=ordinals,
                        query_row_base=row_base,
                        logical_query_count=logical_count,
                        source_scales=straight_through_execution.scale_ids,
                        source_documents=straight_through_execution.document_ids,
                        source_ordinals=straight_through_execution.ordinals,
                        logical_source_count=straight_through_execution.logical_row_count,
                        source_to_sequence=straight_through_execution.source_to_sequence,
                        query_values=decoded_field.log_critical_epsilon,
                        source_values=straight_through_field.log_critical_epsilon,
                        source_index_base=straight_through_execution.sequence_index_base,
                        workspace=workspace.location_address_join,
                    )
                    precisions = sparse_route_address_select_join(
                        query_scales=workspace.route_scale_ids,
                        query_documents=documents,
                        query_ordinals=ordinals,
                        query_row_base=row_base,
                        logical_query_count=logical_count,
                        source_scales=straight_through_execution.scale_ids,
                        source_documents=straight_through_execution.document_ids,
                        source_ordinals=straight_through_execution.ordinals,
                        logical_source_count=straight_through_execution.logical_row_count,
                        source_to_sequence=straight_through_execution.source_to_sequence,
                        query_values=decoded_field.precision,
                        source_values=straight_through_field.precision,
                        source_index_base=straight_through_execution.sequence_index_base,
                        workspace=workspace.precision_address_join,
                    )
                    selected_masks = counted_route_supervision(
                        locations,
                        precisions,
                        workspace.route_scale_ids,
                        documents,
                        ordinals,
                        row_base,
                        logical_count,
                        log_relative_epsilon,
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
                        documents,
                        row_base,
                        logical_count,
                        log_relative_epsilon,
                        selected_masks,
                    )
            advance_counted_route(
                workspace,
                selected_masks,
                field_geometry,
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
    ]
    if training:
        graph_tensors.extend((
            target_documents,
            target_scales,
            target_ordinals,
            target_successor_masks,
            target_log_critical_epsilon,
            target_count,
            straight_through_field.log_critical_epsilon,
            straight_through_field.precision,
            straight_through_execution.scale_ids,
            straight_through_execution.document_ids,
            straight_through_execution.ordinals,
            straight_through_execution.logical_row_count,
            straight_through_execution.source_to_sequence,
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
        locations = sparse_route_address_select_join(
            query_scales=workspace.sequence_scale_ids,
            query_documents=documents,
            query_ordinals=workspace.sequence_ordinals,
            query_row_base=zero,
            logical_query_count=workspace.logical_row_count,
            source_scales=straight_through_execution.scale_ids,
            source_documents=straight_through_execution.document_ids,
            source_ordinals=straight_through_execution.ordinals,
            logical_source_count=straight_through_execution.logical_row_count,
            source_to_sequence=straight_through_execution.source_to_sequence,
            query_values=field.log_critical_epsilon,
            source_values=straight_through_field.log_critical_epsilon,
            source_index_base=straight_through_execution.sequence_index_base,
            workspace=workspace.location_address_join,
        )
        precisions = sparse_route_address_select_join(
            query_scales=workspace.sequence_scale_ids,
            query_documents=documents,
            query_ordinals=workspace.sequence_ordinals,
            query_row_base=zero,
            logical_query_count=workspace.logical_row_count,
            source_scales=straight_through_execution.scale_ids,
            source_documents=straight_through_execution.document_ids,
            source_ordinals=straight_through_execution.ordinals,
            logical_source_count=straight_through_execution.logical_row_count,
            source_to_sequence=straight_through_execution.source_to_sequence,
            query_values=field.precision,
            source_values=straight_through_field.precision,
            source_index_base=straight_through_execution.sequence_index_base,
            workspace=workspace.precision_address_join,
        )
        _, nll_sum, correct_count, supervised_count = counted_route_supervision(
            locations,
            precisions,
            workspace.sequence_scale_ids,
            documents,
            workspace.sequence_ordinals,
            zero,
            workspace.logical_row_count,
            log_relative_epsilon,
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
