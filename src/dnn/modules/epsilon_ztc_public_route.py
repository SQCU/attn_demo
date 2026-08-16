"""Public reconstruction of an implicit sparse route from its field code."""

from __future__ import annotations

import torch

from src.data.ztc_publication import apply_counted_rejection_budget

from .counted_epsilon_ztc_route_execution import (
    advance_counted_route,
    finalize_counted_route,
    initialize_counted_route,
)
from .counted_epsilon_ztc_route_index_wave import publish_counted_route_index_wave
from .counted_epsilon_ztc_route_workspace import CountedEpsilonZTCRouteWorkspace
from .counted_epsilon_ztc_rvq_workspace import CountedEpsilonZTCFieldRVQWorkspace
from .epsilon_ztc_field_rvq import EpsilonZTCFieldRVQ
from .epsilon_ztc_field_types import EpsilonZTCFieldRVQCode
from .epsilon_ztc_mask_logits_triton import fill_counted_epsilon_ztc_argmax_masks
from .epsilon_ztc_route import CountedEpsilonZTCRoute, counted_route_from_workspace


def decode_counted_epsilon_ztc_public_route(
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
    rejection_tiebreak_seed: torch.Tensor,
    minimum_stream_scale: torch.Tensor,
    avoided_row_threshold: torch.Tensor,
    rejection_minimum_threshold_scale: int,
    rejection_budget_minimum_scale: int,
    scale_count: int,
) -> CountedEpsilonZTCRoute:
    """Reconstruct the topology omitted from a public compact bitstream.

    Unlike A and B training, public decoding has no existing address carrier to
    filter.  Its implicit-tree publication is therefore kept outside the shared
    estimator/sampler operation rather than changing that operation's type.
    """

    document_count = field_geometry.shape[0]
    initialize_counted_route(
        workspace,
        field_geometry,
        document_count=document_count,
        scale_count=scale_count,
    )
    for scale in range(scale_count):
        documents, ordinals, logical_count, row_base, document_offsets = (
            publish_counted_route_index_wave(
                workspace,
                scale=scale,
                document_count=document_count,
            )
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
                field_decode_workspace,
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
    return counted_route_from_workspace(
        workspace,
        document_count=document_count,
        scale_count=scale_count,
        nll_sum=None,
        correct_count=None,
        supervised_count=None,
    )


__all__ = ["decode_counted_epsilon_ztc_public_route"]
