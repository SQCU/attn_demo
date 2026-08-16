"""Public reconstruction of an implicit sparse route from its field code."""

from __future__ import annotations

import torch

from .counted_epsilon_ztc_publication import (
    publish_counted_epsilon_ztc_program,
)
from .counted_epsilon_ztc_route_workspace import CountedEpsilonZTCRouteWorkspace
from .counted_epsilon_ztc_rvq_workspace import CountedEpsilonZTCFieldRVQWorkspace
from .epsilon_ztc_field_rvq import EpsilonZTCFieldRVQ
from .epsilon_ztc_field_types import EpsilonZTCFieldRVQCode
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
    route_rng_state: torch.Tensor,
    rejection_minimum_threshold_scale: int,
    rejection_budget_minimum_scale: int,
    scale_count: int,
) -> CountedEpsilonZTCRoute:
    """Publish topology omitted from the compact field/RNG representation.

    Training A and B filter an existing carrier.  Public decoding instead
    elaborates the transmitted RVQ field program on-device and therefore owns
    the sole parent-to-child frontier dependency.  The estimator, sampler, and
    frontier operations themselves are the same public modules training uses.
    """

    publish_counted_epsilon_ztc_program(
        workspace=workspace,
        field_decode_workspace=field_decode_workspace,
        rvq=rvq,
        code=code,
        log_relative_epsilon=log_relative_epsilon,
        field_geometry=field_geometry,
        rejection_w_own=rejection_w_own,
        rejection_w_sibling_deviation=rejection_w_sibling_deviation,
        rejection_w_concentration=rejection_w_concentration,
        rejection_budget=rejection_budget,
        route_rng_state=route_rng_state,
        rejection_minimum_threshold_scale=(
            rejection_minimum_threshold_scale
        ),
        rejection_budget_minimum_scale=rejection_budget_minimum_scale,
        scale_count=scale_count,
    )
    document_count = field_geometry.shape[0]
    return counted_route_from_workspace(
        workspace,
        document_count=document_count,
        scale_count=scale_count,
        nll_sum=None,
        correct_count=None,
        supervised_count=None,
    )


__all__ = ["decode_counted_epsilon_ztc_public_route"]
