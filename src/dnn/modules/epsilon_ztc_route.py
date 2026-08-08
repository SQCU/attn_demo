"""One counted epsilon-ZTC route operation for training and public decode."""

from __future__ import annotations

from typing import NamedTuple

import torch

from src.data.sparse_multilod import (
    SparseTreeExecution,
    SparseTreeRoute,
    SparseTreeTraversalState,
    advance_sparse_tree_traversal,
)
from src.data.sparse_ordered_lookup import sparse_ordered_lookup
from src.data.sparse_route_lowering import lower_counted_sparse_route

from .epsilon_ztc_field import (
    ContinuousEpsilonZTCField,
    EpsilonZTCFieldRVQ,
    EpsilonZTCFieldRVQCode,
    epsilon_ztc_mask_logits,
)


class CountedEpsilonZTCRoute(NamedTuple):
    """The complete bounded route result used by every decode site."""

    route: SparseTreeRoute
    execution: SparseTreeExecution
    scale_document_ids: tuple[torch.Tensor, ...]
    successor_logits: torch.Tensor
    successor_targets: torch.Tensor
    successor_active: torch.Tensor


def epsilon_ztc_field_positions(
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
) -> torch.Tensor:
    """Encode stable scale/Morton addresses independent of route density."""

    return scale_ids.to(torch.int64).bitwise_left_shift(57).bitwise_or(
        ordinals.to(torch.int64).bitwise_and((1 << 57) - 1)
    )


def _row_document_ids(offsets: torch.Tensor, row_count: int) -> torch.Tensor:
    counts = offsets.diff().to(torch.int64)
    return torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=offsets.device,
        ),
        counts,
        output_size=row_count,
    )


def execute_counted_epsilon_ztc_route(
    *,
    rvq: EpsilonZTCFieldRVQ,
    code: EpsilonZTCFieldRVQCode,
    log_relative_epsilon: torch.Tensor,
    traversal_root: SparseTreeTraversalState,
    target_route: SparseTreeRoute | None,
    target_execution: SparseTreeExecution | None,
    straight_through_field: ContinuousEpsilonZTCField | None,
    estimator_probability: float | None,
    temperature: float,
    generator: torch.Generator | None,
) -> CountedEpsilonZTCRoute:
    """Decode one field program through one bounded sparse-tree executor.

    Training and public decoding differ only in operands: training may supply
    target masks for on-policy meta-sampling and a numerically identical
    straight-through field view for gradients.  Neither operand changes the
    public field function or repairs a selected route after the fact.
    """

    if (target_route is None) != (target_execution is None):
        raise ValueError("target route and execution must be supplied together")
    state = traversal_root
    masks_by_scale = []
    offsets_by_scale = []
    ordinals_by_scale = []
    documents_by_scale = []
    logits_by_scale = []
    targets_by_scale = []
    active_by_scale = []
    active_counts_by_scale = []
    overflow_counts_by_scale = []
    document_log_epsilon = log_relative_epsilon.reshape(-1).expand(
        state.document_scale_capacities.shape[0]
    )
    while state.scale < state.scale_count:
        scale = state.scale
        ordinals_by_scale.append(state.ordinals)
        documents_by_scale.append(state.document_ids)
        active = torch.arange(
            state.ordinals.shape[0],
            dtype=torch.int64,
            device=state.ordinals.device,
        ).lt(state.row_count)
        active_by_scale.append(active)
        active_counts_by_scale.append(state.row_count)
        offsets = torch.cat((
            state.document_row_counts.new_zeros(1),
            state.document_row_counts.cumsum(0),
        ))
        capacity_offsets = offsets.clone()
        capacity_offsets[-1].fill_(state.ordinals.shape[0])
        field = rvq.decode(
            code.token_ids,
            code.token_document_offsets,
            capacity_offsets,
            epsilon_ztc_field_positions(
                torch.full_like(state.ordinals, scale),
                state.ordinals,
            ),
        )

        aligned_target_indices = None
        aligned_target_present = None
        if straight_through_field is not None:
            source_ordinals = target_execution.scale_ordinals[scale]
            source_offsets = target_execution.scale_document_offsets[scale]
            source_documents = _row_document_ids(
                source_offsets,
                source_ordinals.shape[0],
            )
            if source_ordinals.shape[0] != 0:
                source_indices, source_present = sparse_ordered_lookup(
                    state.document_ids,
                    state.ordinals,
                    source_documents,
                    source_ordinals,
                )
                source_present = source_present & active
                aligned_target_indices = source_indices
                aligned_target_present = source_present
                source_sequence_indices = (
                    target_execution.scale_sequence_indices[scale]
                    .index_select(0, source_indices)
                    - target_execution.sequence_index_base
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
            document_log_epsilon.index_select(0, state.document_ids),
        )
        logits_by_scale.append(logits)
        if target_route is None:
            targets = torch.zeros_like(state.ordinals, dtype=torch.int64)
            selected_masks = logits.argmax(dim=-1).to(torch.uint8)
        else:
            target_ordinals = target_execution.scale_ordinals[scale]
            if target_ordinals.shape[0] == 0:
                targets = torch.zeros_like(state.ordinals, dtype=torch.int64)
            else:
                if aligned_target_indices is None:
                    target_offsets = target_route.scale_document_offsets[scale]
                    target_documents = _row_document_ids(
                        target_offsets,
                        target_ordinals.shape[0],
                    )
                    target_indices, target_present = sparse_ordered_lookup(
                        state.document_ids,
                        state.ordinals,
                        target_documents,
                        target_ordinals,
                    )
                    target_present = target_present & active
                else:
                    target_indices = aligned_target_indices
                    target_present = aligned_target_present
                gathered = target_route.scale_successor_masks[
                    scale
                ].index_select(0, target_indices)
                targets = torch.where(
                    target_present,
                    gathered,
                    torch.zeros_like(gathered),
                ).to(torch.int64)
            if estimator_probability is None:
                selected_masks = logits.argmax(dim=-1).to(torch.uint8)
            else:
                learned_masks = torch.multinomial(
                    (logits.float() / temperature).softmax(dim=-1),
                    1,
                    generator=generator,
                )[:, 0].to(torch.uint8)
                use_estimator = torch.rand(
                    state.ordinals.shape[0],
                    device=state.ordinals.device,
                    generator=generator,
                ).lt(estimator_probability)
                selected_masks = torch.where(
                    use_estimator,
                    learned_masks,
                    targets.to(torch.uint8),
                )
        targets_by_scale.append(targets)
        decoded, state = advance_sparse_tree_traversal(state, selected_masks)
        masks_by_scale.append(decoded.successor_masks)
        offsets_by_scale.append(decoded.document_offsets)
        overflow_counts_by_scale.append(decoded.overflow_count)

    route = SparseTreeRoute(
        scale_successor_masks=tuple(masks_by_scale),
        scale_document_offsets=tuple(offsets_by_scale),
        root_capacities=state.root_capacities,
        scale_active_row_counts=tuple(active_counts_by_scale),
        scale_overflow_counts=tuple(overflow_counts_by_scale),
    )
    execution = lower_counted_sparse_route(
        route,
        tuple(ordinals_by_scale),
        tuple(documents_by_scale),
    )
    return CountedEpsilonZTCRoute(
        route=route,
        execution=execution,
        scale_document_ids=tuple(documents_by_scale),
        successor_logits=torch.cat(tuple(logits_by_scale)),
        successor_targets=torch.cat(tuple(targets_by_scale)),
        successor_active=torch.cat(tuple(active_by_scale)),
    )


__all__ = [
    "CountedEpsilonZTCRoute",
    "epsilon_ztc_field_positions",
    "execute_counted_epsilon_ztc_route",
]
