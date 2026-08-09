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


class CountedEpsilonZTCRoute(NamedTuple):
    """The complete bounded route result used by every decode site."""

    route: SparseTreeRoute
    execution: SparseTreeExecution
    scale_document_ids: tuple[torch.Tensor, ...]
    successor_logits: torch.Tensor
    successor_targets: torch.Tensor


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
    document_scale_capacities: torch.Tensor,
    target_route: SparseTreeRoute | None,
    target_scale_ordinals: tuple[torch.Tensor, ...] | None,
    execution_support_route: SparseTreeRoute | None,
    execution_support: SparseTreeExecution | None,
    straight_through_field: ContinuousEpsilonZTCField | None,
    straight_through_execution: SparseTreeExecution | None,
    estimator_probability: float | None,
    temperature: float,
    generator: torch.Generator | None,
) -> CountedEpsilonZTCRoute:
    """Decode one field program into its exact sparse selected-row sequence.

    Training may supply target masks for on-policy meta-sampling, an A-support
    domain, and a numerically identical straight-through field for gradients.
    Raw B decisions and their GT targets are recorded before intersecting the
    execution with A support.  An unavailable latent is therefore never
    materialized, repaired, or assigned a synthetic value.
    """

    document_count = document_scale_capacities.shape[0]
    scale_count = document_scale_capacities.shape[1]
    if execution_support is None:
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
    else:
        root_offsets = execution_support.scale_document_offsets[0]
        root_capacities = root_offsets.diff().to(torch.int64)
        ordinals = execution_support.scale_ordinals[0]
        document_ids = _row_document_ids(
            root_offsets,
            ordinals.shape[0],
        )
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
            source_ordinals = straight_through_execution.scale_ordinals[scale]
            source_offsets = (
                straight_through_execution.scale_document_offsets[scale]
            )
            source_documents = _row_document_ids(
                source_offsets,
                source_ordinals.shape[0],
            )
            source_indices, _ = sparse_ordered_lookup(
                document_ids,
                ordinals,
                source_documents,
                source_ordinals,
            )
            source_sequence_indices = (
                straight_through_execution.scale_sequence_indices[scale]
                .index_select(0, source_indices)
                - straight_through_execution.sequence_index_base
            )
            field = straight_through_field.index_select(
                source_sequence_indices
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
            target_ordinals = target_scale_ordinals[scale]
            if target_ordinals.shape[0] == 0:
                targets = torch.zeros_like(ordinals, dtype=torch.int64)
            else:
                target_offsets = target_route.scale_document_offsets[scale]
                target_documents = _row_document_ids(
                    target_offsets,
                    target_ordinals.shape[0],
                )
                target_indices, target_present = sparse_ordered_lookup(
                    document_ids,
                    ordinals,
                    target_documents,
                    target_ordinals,
                )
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
            elif logits.shape[0] == 0:
                selected_masks = torch.empty_like(
                    targets,
                    dtype=torch.uint8,
                )
            else:
                learned_masks = torch.multinomial(
                    (logits.float() / temperature).softmax(dim=-1),
                    1,
                    generator=generator,
                )[:, 0].to(torch.uint8)
                use_estimator = torch.rand(
                    ordinals.shape[0],
                    device=ordinals.device,
                    generator=generator,
                ).lt(estimator_probability)
                selected_masks = torch.where(
                    use_estimator,
                    learned_masks,
                    targets.to(torch.uint8),
                )
        targets_by_scale.append(targets)
        if execution_support_route is not None:
            support_ordinals = execution_support.scale_ordinals[scale]
            support_offsets = execution_support.scale_document_offsets[scale]
            support_documents = _row_document_ids(
                support_offsets,
                support_ordinals.shape[0],
            )
            support_indices, _ = sparse_ordered_lookup(
                document_ids,
                ordinals,
                support_documents,
                support_ordinals,
            )
            support_masks = execution_support_route.scale_successor_masks[
                scale
            ].index_select(0, support_indices)
            selected_masks = selected_masks.bitwise_and(
                support_masks.to(selected_masks.dtype)
            )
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

    route = SparseTreeRoute(
        scale_successor_masks=tuple(masks_by_scale),
        scale_document_offsets=tuple(offsets_by_scale),
        root_capacities=root_capacities,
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
    flat_indices = torch.cat(tuple(scale_sequence_indices))
    sequence_ordinals = scale_major_ordinals.new_empty(
        scale_major_ordinals.shape
    ).index_copy(0, flat_indices, scale_major_ordinals)
    scale_ids = torch.cat(tuple(
        torch.full_like(scale_ordinals, scale)
        for scale, scale_ordinals in enumerate(ordinals_by_scale)
    ))
    sequence_scale_ids = scale_ids.new_empty(scale_ids.shape).index_copy(
        0, flat_indices, scale_ids
    )
    execution = SparseTreeExecution(
        scale_ordinals=tuple(ordinals_by_scale),
        scale_document_offsets=tuple(offsets_by_scale),
        content_document_offsets=content_document_offsets,
        scale_sequence_indices=tuple(scale_sequence_indices),
        sequence_index_base=0,
        sequence_scale_ids=sequence_scale_ids,
        sequence_ordinals=sequence_ordinals,
    )
    return CountedEpsilonZTCRoute(
        route=route,
        execution=execution,
        scale_document_ids=tuple(documents_by_scale),
        successor_logits=torch.cat(tuple(logits_by_scale)),
        successor_targets=torch.cat(tuple(targets_by_scale)),
    )


__all__ = [
    "CountedEpsilonZTCRoute",
    "epsilon_ztc_field_positions",
    "execute_counted_epsilon_ztc_route",
]
