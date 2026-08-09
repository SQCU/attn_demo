"""One counted epsilon-ZTC route operation for training and public decode."""

from __future__ import annotations

from typing import NamedTuple

import torch

from src.data.sparse_multilod import (
    SparseTreeExecution,
    SparseTreeRoute,
)
from src.data.sparse_ordered_lookup import sparse_ordered_lookup

from .epsilon_ztc_field import (
    ContinuousEpsilonZTCField,
    EpsilonZTCFieldRVQ,
    EpsilonZTCFieldRVQCode,
    epsilon_ztc_mask_logits,
)
from .counted_epsilon_ztc_route import (
    CountedEpsilonZTCRouteWorkspace,
    advance_counted_route,
    counted_route_frontier,
    finalize_counted_route,
    initialize_counted_route,
)
from .epsilon_ztc_mask_logits_triton import counted_epsilon_ztc_mask_logits
from .sparse_route_join_triton import sparse_route_select_join


class CountedEpsilonZTCRoute(NamedTuple):
    """The complete bounded route result used by every decode site."""

    route: SparseTreeRoute
    execution: SparseTreeExecution
    successor_logits: torch.Tensor
    successor_targets: torch.Tensor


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
    estimator_selections: torch.Tensor,
    categorical_uniforms: torch.Tensor,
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
    if target_route is None:
        target_documents = workspace.route_document_ids
        target_scales = workspace.route_scale_ids
        target_ordinals = workspace.route_ordinals
        target_masks = workspace.route_target_masks
        target_count = workspace.scale_offsets[:1]
    else:
        target_documents = target_route.document_ids
        target_scales = target_route.scale_ids
        target_ordinals = target_route.ordinals
        target_masks = target_route.successor_masks
        target_count = target_route.logical_row_count
    source_keys = (
        None
        if straight_through_execution is None
        else straight_through_execution.scale_ids * document_count
        + straight_through_execution.document_ids
    )
    for scale in range(scale_count):
        documents, ordinals, logical_count = counted_route_frontier(
            workspace, scale
        )
        positions = epsilon_ztc_field_positions(
            torch.full_like(ordinals, scale), ordinals
        )
        field = rvq.decode_counted(
            code.token_ids,
            code.token_document_offsets,
            documents,
            workspace.current_document_offsets,
            positions,
            logical_count,
        )
        if straight_through_field is not None:
            query_keys = scale * document_count + documents
            locations = sparse_route_select_join(
                query_keys=query_keys,
                query_ordinals=ordinals,
                logical_query_count=logical_count,
                source_keys=source_keys,
                source_ordinals=straight_through_execution.ordinals,
                logical_source_count=(
                    straight_through_execution.logical_row_count
                ),
                source_to_sequence=(
                    straight_through_execution.source_to_sequence
                ),
                query_values=field.log_critical_epsilon,
                source_values=straight_through_field.log_critical_epsilon,
                source_index_base=(
                    straight_through_execution.sequence_index_base
                ),
            )
            precisions = sparse_route_select_join(
                query_keys=query_keys,
                query_ordinals=ordinals,
                logical_query_count=logical_count,
                source_keys=source_keys,
                source_ordinals=straight_through_execution.ordinals,
                logical_source_count=(
                    straight_through_execution.logical_row_count
                ),
                source_to_sequence=(
                    straight_through_execution.source_to_sequence
                ),
                query_values=field.precision,
                source_values=straight_through_field.precision,
                source_index_base=(
                    straight_through_execution.sequence_index_base
                ),
            )
            field = ContinuousEpsilonZTCField(locations, precisions)
        logits = counted_epsilon_ztc_mask_logits(
            field.log_critical_epsilon,
            field.precision,
            documents,
            logical_count,
            log_relative_epsilon,
        )
        advance_counted_route(
            workspace,
            logits,
            target_documents,
            target_scales,
            target_ordinals,
            target_masks,
            target_count,
            estimator_selections,
            categorical_uniforms[scale],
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
        successor_logits=workspace.route_logits,
        successor_targets=workspace.route_target_masks.to(torch.int64),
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


def execute_counted_epsilon_ztc_route(
    *,
    rvq: EpsilonZTCFieldRVQ,
    code: EpsilonZTCFieldRVQCode,
    log_relative_epsilon: torch.Tensor,
    document_scale_capacities: torch.Tensor,
    target_route: SparseTreeRoute | None,
    straight_through_field: ContinuousEpsilonZTCField | None,
    straight_through_execution: SparseTreeExecution | None,
    estimator_selections: torch.Tensor | None,
    sampling_temperature: torch.Tensor,
) -> CountedEpsilonZTCRoute:
    """Decode one field program into its exact sparse selected-row sequence.

    Training may supply target masks for on-policy meta-sampling and the
    replacement-gradient field over A-observed rows. Its forward value is the
    public RVQ reconstruction, so B always executes the same raw sampled tree
    as public decode; only its gradient is replaced by the direct estimator
    gradient. Rows outside A use the RVQ field counterfactual and receive the
    formal additive-identity latent at the caller; no exception or post-route
    repair changes B's decision.
    """

    document_count = document_scale_capacities.shape[0]
    scale_count = document_scale_capacities.shape[1]
    root_capacities = document_scale_capacities[:, 0].to(torch.int64)
    document_ids = torch.repeat_interleave(
        torch.arange(
            document_count,
            dtype=torch.int64,
            device=document_scale_capacities.device,
        ),
        root_capacities,
    )
    root_offsets = torch.cat((
        root_capacities.new_zeros(1),
        root_capacities.cumsum(0),
    ))
    ordinals = torch.arange(
        document_ids.shape[0],
        dtype=torch.int64,
        device=document_scale_capacities.device,
    ) - root_offsets[:-1].index_select(0, document_ids)
    document_row_counts = root_capacities
    masks_by_scale = []
    offsets_by_scale = []
    ordinals_by_scale = []
    documents_by_scale = []
    logits_by_scale = []
    targets_by_scale = []
    document_log_epsilon = log_relative_epsilon.reshape(-1).expand(
        document_count
    )
    target_keys = (
        None
        if target_route is None
        else target_route.scale_ids * document_count + target_route.document_ids
    )
    straight_through_keys = (
        None
        if straight_through_execution is None
        else straight_through_execution.scale_ids * document_count
        + straight_through_execution.document_ids
    )
    for scale in range(scale_count):
        ordinals_by_scale.append(ordinals)
        documents_by_scale.append(document_ids)
        offsets = torch.cat((
            document_row_counts.new_zeros(1),
            document_row_counts.cumsum(0),
        ))
        field = rvq.decode(
            code.token_ids,
            code.token_document_offsets,
            offsets,
            epsilon_ztc_field_positions(
                torch.full_like(ordinals, scale),
                ordinals,
            ),
        )

        if straight_through_field is not None:
            source_indices, source_present = sparse_ordered_lookup(
                torch.full_like(document_ids, scale) * document_count
                + document_ids,
                ordinals,
                straight_through_keys,
                straight_through_execution.ordinals,
                logical_query_count=ordinals.new_full(
                    (), ordinals.shape[0]
                ),
                logical_source_count=(
                    straight_through_execution.logical_row_count
                ),
            )
            source_sequence_indices = (
                straight_through_execution.source_to_sequence.index_select(
                    0, source_indices
                )
                - straight_through_execution.sequence_index_base
            )
            source_sequence_indices = torch.where(
                source_present,
                source_sequence_indices,
                torch.zeros_like(source_sequence_indices),
            )
            source_field = straight_through_field.index_select(
                source_sequence_indices
            )
            field = ContinuousEpsilonZTCField(
                log_critical_epsilon=torch.where(
                    source_present[:, None],
                    source_field.log_critical_epsilon,
                    field.log_critical_epsilon,
                ),
                precision=torch.where(
                    source_present[:, None],
                    source_field.precision,
                    field.precision,
                ),
            )

        logits = epsilon_ztc_mask_logits(
            field,
            document_log_epsilon.index_select(0, document_ids),
        )
        logits_by_scale.append(logits)
        if target_route is None:
            targets = torch.zeros_like(ordinals, dtype=torch.int64)
            selected_masks = logits.argmax(dim=-1).to(torch.uint8)
        else:
            target_indices, target_present = sparse_ordered_lookup(
                torch.full_like(document_ids, scale) * document_count
                + document_ids,
                ordinals,
                target_keys,
                target_route.ordinals,
                logical_query_count=ordinals.new_full((), ordinals.shape[0]),
                logical_source_count=target_route.logical_row_count,
            )
            gathered = target_route.successor_masks.index_select(
                0, target_indices
            )
            targets = torch.where(
                target_present, gathered, torch.zeros_like(gathered)
            ).to(torch.int64)
            if estimator_selections is None:
                selected_masks = logits.argmax(dim=-1).to(torch.uint8)
            else:
                row_temperature = sampling_temperature.reshape(-1).index_select(
                    0, document_ids
                )
                learned_masks = (
                    logits.float() / row_temperature[:, None]
                ).argmax(dim=-1).to(torch.uint8)
                use_estimator = estimator_selections.reshape(-1).index_select(
                    0, document_ids
                ).to(torch.bool)
                selected_masks = torch.where(
                    use_estimator,
                    learned_masks,
                    targets.to(torch.uint8),
                )
        targets_by_scale.append(targets)
        if scale + 1 == scale_count:
            selected_masks = torch.zeros_like(selected_masks)
        else:
            child_capacities = document_scale_capacities[
                :, scale + 1
            ].index_select(0, document_ids)
            if scale == 0:
                selected_masks = selected_masks.bitwise_and(1).bitwise_and(
                    ordinals.lt(child_capacities).to(selected_masks.dtype)
                )
            else:
                slots = torch.arange(
                    4, dtype=torch.int64, device=ordinals.device
                )
                children = ordinals[:, None] * 4 + slots[None, :]
                valid_bits = (
                    children.lt(child_capacities[:, None]).to(torch.int64)
                    * (torch.ones_like(slots) << slots)[None, :]
                ).sum(dim=-1)
                selected_masks = selected_masks.to(torch.int64).bitwise_and(
                    valid_bits
                ).to(torch.uint8)
        masks_by_scale.append(selected_masks)
        offsets_by_scale.append(offsets)
        if scale + 1 == scale_count:
            continue
        if scale == 0:
            live = selected_masks.bitwise_and(1).ne(0)
            next_ordinals = ordinals[live]
            next_documents = document_ids[live]
        else:
            slots = torch.arange(4, dtype=torch.int64, device=ordinals.device)
            live = selected_masks[:, None].bitwise_and(
                torch.ones_like(slots)[None, :] << slots
            ).ne(0)
            next_ordinals = (ordinals[:, None] * 4 + slots[None, :])[live]
            next_documents = document_ids[:, None].expand(-1, 4)[live]
        ordinals = next_ordinals
        document_ids = next_documents
        document_row_counts = torch.bincount(
            document_ids, minlength=document_count
        )

    counts_by_scale = torch.stack(tuple(
        offsets.diff().to(torch.int64) for offsets in offsets_by_scale
    ))
    document_counts = counts_by_scale.sum(dim=0)
    content_document_offsets = torch.cat((
        document_counts.new_zeros(1), document_counts.cumsum(0)
    ))
    scale_prefixes = counts_by_scale.cumsum(dim=0) - counts_by_scale
    scale_sequence_indices = []
    for scale, (scale_ordinals, scale_documents, offsets) in enumerate(zip(
        ordinals_by_scale,
        documents_by_scale,
        offsets_by_scale,
        strict=True,
    )):
        local_rows = torch.arange(
            scale_ordinals.shape[0],
            dtype=torch.int64,
            device=scale_ordinals.device,
        ) - offsets[:-1].index_select(0, scale_documents)
        scale_sequence_indices.append(
            content_document_offsets.index_select(0, scale_documents)
            + scale_prefixes[scale].index_select(0, scale_documents)
            + local_rows
        )
    scale_major_ordinals = torch.cat(tuple(ordinals_by_scale))
    scale_major_documents = torch.cat(tuple(documents_by_scale))
    source_to_sequence = torch.cat(tuple(scale_sequence_indices))
    sequence_ordinals = scale_major_ordinals.new_empty(
        scale_major_ordinals.shape
    ).index_copy(0, source_to_sequence, scale_major_ordinals)
    scale_ids = torch.cat(tuple(
        torch.full_like(scale_ordinals, scale)
        for scale, scale_ordinals in enumerate(ordinals_by_scale)
    ))
    sequence_scale_ids = scale_ids.new_empty(scale_ids.shape).index_copy(
        0, source_to_sequence, scale_ids
    )
    scale_row_counts = counts_by_scale.sum(1)
    scale_offsets = torch.cat((
        scale_row_counts.new_zeros(1), scale_row_counts.cumsum(0)
    ))
    scale_document_offsets = torch.stack(tuple(offsets_by_scale)) + (
        scale_offsets[:-1, None]
    )
    flat_masks = torch.cat(tuple(masks_by_scale))
    route = SparseTreeRoute(
        successor_masks=flat_masks,
        document_ids=scale_major_documents,
        scale_ids=scale_ids,
        ordinals=scale_major_ordinals,
        logical_row_count=scale_offsets[-1],
        scale_offsets=scale_offsets,
        scale_document_offsets=scale_document_offsets,
        root_capacities=root_capacities,
    )
    execution = SparseTreeExecution(
        document_ids=scale_major_documents,
        scale_ids=scale_ids,
        ordinals=scale_major_ordinals,
        logical_row_count=scale_offsets[-1],
        scale_offsets=scale_offsets,
        scale_document_offsets=scale_document_offsets,
        content_document_offsets=content_document_offsets,
        source_to_sequence=source_to_sequence,
        sequence_index_base=0,
        sequence_scale_ids=sequence_scale_ids,
        sequence_ordinals=sequence_ordinals,
    )
    return CountedEpsilonZTCRoute(
        route=route,
        execution=execution,
        successor_logits=torch.cat(tuple(logits_by_scale)),
        successor_targets=torch.cat(tuple(targets_by_scale)),
    )


__all__ = [
    "CountedEpsilonZTCRoute",
    "epsilon_ztc_field_positions",
    "execute_counted_epsilon_ztc_route",
    "execute_stable_counted_epsilon_ztc_route",
]
