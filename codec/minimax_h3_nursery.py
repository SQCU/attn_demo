"""Monotone residual-subspace migration into unused H3 expert referents."""

from __future__ import annotations

from typing import NamedTuple

import torch

from codec.minimax_h3_sparse_compiler import H3CompiledRoutes, H3SparseFFNWeights


FREE_EXPERT = 0
NURSERY_EXPERT = 1
COMMITTED_EXPERT = 2
SHARED_EXPERT = 3


class H3ExpertLifecycle(NamedTuple):
    """One tensor-owned lifecycle row per physical expert."""

    state: torch.Tensor
    condition_owner: torch.Tensor
    generation: torch.Tensor


class H3BlockOMPResult(NamedTuple):
    """Fixed-width block-OMP selection with explicit no-op slots."""

    selected_candidates: torch.Tensor
    active_mask: torch.Tensor
    coefficients: torch.Tensor
    residual_energy: torch.Tensor
    block_coherence: torch.Tensor


class H3NurseryInstallation(NamedTuple):
    """Nursery replacement preserving the analytical all-expert aggregate."""

    weights: H3SparseFFNWeights
    lifecycle: H3ExpertLifecycle


class H3NurseryProgram(NamedTuple):
    """Fixed candidate ownership and support budget for one residual migration."""

    candidate_experts: torch.Tensor
    anchor_experts: torch.Tensor
    condition_owner: torch.Tensor
    generation: torch.Tensor
    selection_steps: int
    minimum_gain: torch.Tensor


def construct_h3_expert_lifecycle(
    routes: H3CompiledRoutes,
    generation: torch.Tensor,
) -> H3ExpertLifecycle:
    """Derive committed, shared, and genuinely unused capacity from birth routes."""

    expert_count = routes.utility.shape[1]
    state = torch.full(
        (expert_count,),
        FREE_EXPERT,
        device=routes.utility.device,
        dtype=torch.int64,
    )
    committed = torch.unique(routes.routed_experts)
    state = state.index_fill(0, committed, COMMITTED_EXPERT)
    state = state.index_fill(0, routes.shared_experts, SHARED_EXPERT)
    best_condition = routes.utility.transpose(0, 1).argsort(
        dim=1,
        descending=True,
        stable=True,
    )[:, 0]
    condition_owner = torch.where(
        state == FREE_EXPERT,
        torch.full_like(best_condition, -1),
        best_condition,
    )
    generations = torch.where(
        state == FREE_EXPERT,
        torch.full_like(state, -1),
        generation.to(torch.int64).expand_as(state),
    )
    return H3ExpertLifecycle(state, condition_owner, generations)


def _joint_block_refit(
    candidate_features: torch.Tensor,
    selected: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    selected_features = candidate_features.index_select(1, selected)
    design = selected_features.reshape(candidate_features.shape[0], -1)
    coefficients = torch.linalg.lstsq(design.float(), target.float()).solution.to(
        target.dtype
    )
    residual = target - design @ coefficients
    return coefficients, residual, design


def block_orthogonal_matching_pursuit(
    candidate_features: torch.Tensor,
    target_residual: torch.Tensor,
    selection_steps: int,
    minimum_gain: torch.Tensor,
) -> H3BlockOMPResult:
    """Select nonlinear feature blocks with a joint refit after every addition.

    A zero feature block is appended as the explicit no-op candidate.  The
    least-squares residual is recomputed from every previously selected block
    after each fixed iteration, yielding a monotone unquantized residual
    sequence.  Standard block-OMP coherence/RIP guarantees apply only when the
    returned dictionary measurements satisfy their hypotheses.
    """

    rows, candidate_count, block_width = candidate_features.shape
    no_op = torch.zeros(
        rows,
        1,
        block_width,
        device=candidate_features.device,
        dtype=candidate_features.dtype,
    )
    dictionary = torch.cat((candidate_features, no_op), dim=1)
    no_op_index = torch.tensor(
        candidate_count,
        device=candidate_features.device,
        dtype=torch.int64,
    )
    residual = target_residual
    selected = []
    residual_energy = [residual.float().square().sum()]
    available = torch.ones(
        candidate_count + 1,
        device=candidate_features.device,
        dtype=torch.bool,
    )
    for _iteration in range(selection_steps):
        correlation = torch.einsum("new,no->ewo", dictionary, residual)
        block_gram = torch.einsum("new,nev->ewv", dictionary, dictionary)
        normalized_score = correlation.float().square().sum(dim=(1, 2)) / torch.diagonal(
            block_gram.float(),
            dim1=1,
            dim2=2,
        ).sum(dim=1).clamp_min(torch.finfo(torch.float32).tiny)
        normalized_score = normalized_score.masked_fill(~available, -torch.inf)
        normalized_score = normalized_score.index_copy(
            0,
            no_op_index[None],
            minimum_gain.reshape(1).to(normalized_score.dtype),
        )
        choice = torch.argsort(
            normalized_score,
            descending=True,
            stable=True,
        )[0]
        selected.append(choice)
        available = available.index_fill(0, choice[None], False)
        selected_tensor = torch.stack(selected)
        coefficients, residual, _ = _joint_block_refit(
            dictionary,
            selected_tensor,
            target_residual,
        )
        residual_energy.append(residual.float().square().sum())

    selected_tensor = torch.stack(selected)
    selected_dictionary = dictionary.index_select(1, selected_tensor)
    normalized_dictionary = selected_dictionary / selected_dictionary.float().square().sum(
        dim=(0, 2),
        keepdim=True,
    ).clamp_min(torch.finfo(torch.float32).tiny).sqrt().to(selected_dictionary.dtype)
    block_inner = torch.einsum(
        "nkw,njv->kjwv",
        normalized_dictionary,
        normalized_dictionary,
    )
    identity = torch.eye(
        selection_steps,
        device=block_inner.device,
        dtype=torch.bool,
    )[:, :, None, None]
    block_coherence = block_inner.masked_fill(identity, 0.0).flatten(2).norm(dim=2).amax()
    return H3BlockOMPResult(
        selected_candidates=selected_tensor,
        active_mask=selected_tensor != no_op_index,
        coefficients=coefficients.reshape(
            selection_steps,
            block_width,
            target_residual.shape[1],
        ).permute(0, 2, 1),
        residual_energy=torch.stack(residual_energy),
        block_coherence=block_coherence,
    )


def install_zero_sum_nursery_down(
    weights: H3SparseFFNWeights,
    lifecycle: H3ExpertLifecycle,
    candidate_experts: torch.Tensor,
    anchor_experts: torch.Tensor,
    condition_owner: torch.Tensor,
    generation: torch.Tensor,
    omp: H3BlockOMPResult,
) -> H3NurseryInstallation:
    """Install OMP blocks while preserving the analytical aggregate identity."""

    chosen = candidate_experts.index_select(
        0,
        omp.selected_candidates.clamp_max(candidate_experts.shape[0] - 1),
    )
    live_choice = torch.where(omp.active_mask, chosen, anchor_experts)
    old_nursery = weights.down.index_select(0, live_choice)
    delta = (omp.coefficients - old_nursery) * omp.active_mask[:, None, None]
    replacement = old_nursery + delta
    next_down = weights.down.index_copy(0, live_choice, replacement)
    next_down = next_down.index_add(0, anchor_experts, -delta)

    state_values = torch.where(
        omp.active_mask,
        torch.full_like(live_choice, NURSERY_EXPERT),
        lifecycle.state.index_select(0, live_choice),
    )
    owner_values = torch.where(
        omp.active_mask,
        condition_owner,
        lifecycle.condition_owner.index_select(0, live_choice),
    )
    generation_values = torch.where(
        omp.active_mask,
        generation.expand_as(live_choice),
        lifecycle.generation.index_select(0, live_choice),
    )
    next_state = lifecycle.state.index_copy(0, live_choice, state_values)
    next_owner = lifecycle.condition_owner.index_copy(
        0,
        live_choice,
        owner_values,
    )
    next_generation = lifecycle.generation.index_copy(
        0,
        live_choice,
        generation_values,
    )
    return H3NurseryInstallation(
        H3SparseFFNWeights(
            weights.gate,
            weights.up,
            weights.gate_bias,
            weights.up_bias,
            next_down,
            weights.atom_order,
            weights.routed_copies_per_atom,
        ),
        H3ExpertLifecycle(next_state, next_owner, next_generation),
    )


def migrate_h3_residual_to_nursery(
    candidate_features: torch.Tensor,
    target_residual: torch.Tensor,
    weights: H3SparseFFNWeights,
    lifecycle: H3ExpertLifecycle,
    program: H3NurseryProgram,
) -> H3NurseryInstallation:
    """Jointly refit a fixed support and install it through a zero-sum birth."""

    omp = block_orthogonal_matching_pursuit(
        candidate_features,
        target_residual,
        program.selection_steps,
        program.minimum_gain,
    )
    return install_zero_sum_nursery_down(
        weights,
        lifecycle,
        program.candidate_experts,
        program.anchor_experts,
        program.condition_owner,
        program.generation,
        omp,
    )


__all__ = [
    "COMMITTED_EXPERT",
    "FREE_EXPERT",
    "H3BlockOMPResult",
    "H3ExpertLifecycle",
    "H3NurseryInstallation",
    "H3NurseryProgram",
    "NURSERY_EXPERT",
    "SHARED_EXPERT",
    "block_orthogonal_matching_pursuit",
    "construct_h3_expert_lifecycle",
    "install_zero_sum_nursery_down",
    "migrate_h3_residual_to_nursery",
]
