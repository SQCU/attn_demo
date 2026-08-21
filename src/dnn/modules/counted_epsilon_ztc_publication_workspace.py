"""Stable operands and one captured public sparse-tree program."""

from __future__ import annotations

from typing import NamedTuple

import torch


class CountedEpsilonZTCPublicationGraph:
    """One CUDA graph executable bound to one stable workspace."""

    __slots__ = ("graph",)

    def __init__(self) -> None:
        self.graph = torch.cuda.CUDAGraph()


class CountedEpsilonZTCPublicationWorkspace(NamedTuple):
    """Capacity-static inputs, state, and executable for public decode."""

    code_token_ids: torch.Tensor
    code_token_document_offsets: torch.Tensor
    code_active_stage_counts: torch.Tensor
    field_geometry: torch.Tensor
    log_relative_epsilon: torch.Tensor
    rejection_w_own: torch.Tensor
    rejection_w_sibling_deviation: torch.Tensor
    rejection_w_concentration: torch.Tensor
    rejection_budget: torch.Tensor
    route_rng_state: torch.Tensor
    active_document_count: torch.Tensor
    active_scale_count: torch.Tensor
    minimum_threshold_scale: torch.Tensor
    budget_minimum_scale: torch.Tensor
    active_documents: torch.Tensor
    remaining_budgets: torch.Tensor
    loop_predicate: torch.Tensor
    graph_predicate: torch.Tensor
    route_base: torch.Tensor
    zero: torch.Tensor
    lattice_document_ids: torch.Tensor
    lattice_scale_ids: torch.Tensor
    lattice_ordinals: torch.Tensor
    lattice_valid_masks: torch.Tensor
    lattice_budgets: torch.Tensor
    lattice_count: torch.Tensor
    identity_sequence: torch.Tensor
    graph_program: CountedEpsilonZTCPublicationGraph


def allocate_counted_epsilon_ztc_publication_workspace(
    reference: torch.Tensor,
    *,
    document_capacity: int,
    stage_count: int,
    row_capacity: int,
) -> CountedEpsilonZTCPublicationWorkspace:
    """Allocate stable graph inputs without allocating any tree-domain mask."""

    device = reference.device
    def document_float() -> torch.Tensor:
        return torch.zeros(
            document_capacity, dtype=torch.float32, device=device
        )

    def document_integer() -> torch.Tensor:
        return torch.zeros(
            document_capacity, dtype=torch.int64, device=device
        )

    def scalar_integer() -> torch.Tensor:
        return torch.zeros(1, dtype=torch.int64, device=device)

    return CountedEpsilonZTCPublicationWorkspace(
        code_token_ids=torch.zeros(
            document_capacity * stage_count,
            dtype=torch.int64,
            device=device,
        ),
        code_token_document_offsets=torch.zeros(
            document_capacity + 1,
            dtype=torch.int64,
            device=device,
        ),
        code_active_stage_counts=torch.zeros(
            document_capacity,
            dtype=torch.int32,
            device=device,
        ),
        field_geometry=torch.zeros(
            document_capacity,
            5,
            dtype=torch.int64,
            device=device,
        ),
        log_relative_epsilon=document_float(),
        rejection_w_own=document_float(),
        rejection_w_sibling_deviation=document_float(),
        rejection_w_concentration=document_float(),
        rejection_budget=torch.full(
            (document_capacity,), -1, dtype=torch.int64, device=device
        ),
        route_rng_state=torch.zeros(2, dtype=torch.int64, device=device),
        active_document_count=scalar_integer(),
        active_scale_count=scalar_integer(),
        minimum_threshold_scale=scalar_integer(),
        budget_minimum_scale=scalar_integer(),
        active_documents=torch.ones(
            document_capacity, dtype=torch.uint8, device=device
        ),
        remaining_budgets=document_integer(),
        loop_predicate=torch.zeros(1, dtype=torch.uint8, device=device),
        graph_predicate=torch.zeros(1, dtype=torch.bool, device=device),
        route_base=scalar_integer(),
        zero=torch.zeros(1, dtype=torch.int64, device=device),
        lattice_document_ids=torch.zeros(
            row_capacity, dtype=torch.int64, device=device
        ),
        lattice_scale_ids=torch.full(
            (row_capacity,), -1, dtype=torch.int64, device=device
        ),
        lattice_ordinals=torch.zeros(
            row_capacity, dtype=torch.int64, device=device
        ),
        lattice_valid_masks=torch.zeros(
            row_capacity, dtype=torch.uint8, device=device
        ),
        lattice_budgets=document_integer(),
        lattice_count=scalar_integer(),
        identity_sequence=torch.arange(
            row_capacity, dtype=torch.int64, device=device
        ),
        graph_program=CountedEpsilonZTCPublicationGraph(),
    )


__all__ = [
    "CountedEpsilonZTCPublicationGraph",
    "CountedEpsilonZTCPublicationWorkspace",
    "allocate_counted_epsilon_ztc_publication_workspace",
]
