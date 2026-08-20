"""Observation-to-repack composition for sparse H3 numerical warmup."""

from __future__ import annotations

from typing import NamedTuple

import torch

from codec.minimax_h3_trainer import (
    H3WarmupObservation,
    H3WarmupProgram,
    H3WarmupRoleBatch,
    H3WarmupRuntime,
    H3WarmupStep,
    run_h3_warmup_step,
)
from codec.minimax_h3_warmup import (
    h3_retained_behavior_objective,
    retained_matrix_gradient_rows,
)


class H3WarmupBehavior(NamedTuple):
    """Whole-policy values used by the retained behavior objective."""

    student_value: torch.Tensor
    teacher_value: torch.Tensor
    student_jvp: torch.Tensor
    teacher_jvp: torch.Tensor
    student_perturbation: torch.Tensor
    teacher_perturbation: torch.Tensor
    route_logits: torch.Tensor
    route_utility: torch.Tensor
    indexer_shadow_objective: torch.Tensor
    evidence: tuple[torch.Tensor, ...]


class H3WarmupObjectiveProgram(NamedTuple):
    """Fixed retained spaces and scalar weights for every warmup draw."""

    value_projection: torch.Tensor
    tangent_projection: torch.Tensor
    value_weight: torch.Tensor
    jvp_weight: torch.Tensor
    dispersion_weight: torch.Tensor
    route_weight: torch.Tensor
    indexer_weight: torch.Tensor
    dispersion_slack: torch.Tensor


class H3WarmupRoleObservation(NamedTuple):
    """One semantic role's forward rows and loss cotangents."""

    input_rows: torch.Tensor
    output_cotangents: torch.Tensor
    task_rows: torch.Tensor
    fit_mass: torch.Tensor


def construct_h3_warmup_observation(
    behavior: H3WarmupBehavior,
    role_observations: tuple[H3WarmupRoleObservation, ...],
    objective: H3WarmupObjectiveProgram,
    program: H3WarmupProgram,
) -> H3WarmupObservation:
    """Project behavior and matrix cotangents into one update observation."""

    losses = h3_retained_behavior_objective(
        behavior.student_value,
        behavior.teacher_value,
        behavior.student_jvp,
        behavior.teacher_jvp,
        behavior.student_perturbation,
        behavior.teacher_perturbation,
        behavior.route_logits,
        behavior.route_utility,
        behavior.indexer_shadow_objective,
        objective.value_projection,
        objective.tangent_projection,
        objective.value_weight,
        objective.jvp_weight,
        objective.dispersion_weight,
        objective.route_weight,
        objective.indexer_weight,
        objective.dispersion_slack,
    )
    roles = tuple(
        H3WarmupRoleBatch(
            retained_matrix_gradient_rows(
                observation.input_rows,
                observation.output_cotangents,
                role.input_projection,
                role.output_projection,
            ),
            observation.input_rows,
            observation.output_cotangents,
            observation.task_rows,
            observation.fit_mass,
        )
        for observation, role in zip(
            role_observations,
            program.roles,
            strict=True,
        )
    )
    evidence = behavior.evidence + tuple(losses)
    return H3WarmupObservation(losses.total, evidence, roles)


def observe_and_run_h3_warmup(
    behavior: H3WarmupBehavior,
    role_observations: tuple[H3WarmupRoleObservation, ...],
    objective: H3WarmupObjectiveProgram,
    program: H3WarmupProgram,
    runtime: H3WarmupRuntime,
) -> H3WarmupStep:
    """Construct the observation and apply every factorized role update once."""

    observation = construct_h3_warmup_observation(
        behavior,
        role_observations,
        objective,
        program,
    )
    return run_h3_warmup_step(observation, program, runtime)


__all__ = [
    "H3WarmupBehavior",
    "H3WarmupObjectiveProgram",
    "H3WarmupRoleObservation",
    "construct_h3_warmup_observation",
    "observe_and_run_h3_warmup",
]
