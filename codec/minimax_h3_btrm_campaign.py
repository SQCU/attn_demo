"""Fully online masked-trajectory recovery for the sparse H3 campaign."""

from __future__ import annotations

from typing import NamedTuple

import torch

from codec.minimax_h3_btrm import (
    H3BTRMArchive,
    H3DenoisingContext,
    H3FlowTransition,
    H3MaskedTrajectoryProgram,
    construct_masked_h3_trajectory_program,
)
from codec.minimax_h3_humansand import ArtifactHumanSandH3SparseSwiGLU
from codec.minimax_h3_humansand_linear import ArtifactHumanSandH3Linear
from codec.minimax_h3_trainer import (
    H3BTRMProgram,
    H3BTRMRuntime,
    H3BTRMStep,
    run_h3_btrm_step,
)


class H3BTRMArchiveMeasure(NamedTuple):
    """Fixed off-policy mass over workflow partitions and student generations."""

    partition_mass: torch.Tensor
    generation_mass: torch.Tensor


class H3BTRMTrainingProgram(NamedTuple):
    """One optimizer and explicit low-precision publication schedule."""

    game: H3BTRMProgram
    archive_measure: H3BTRMArchiveMeasure
    archive_sample_count: int
    optimizer: torch.optim.Optimizer
    expert_modules: tuple[ArtifactHumanSandH3SparseSwiGLU, ...]
    linear_modules: tuple[ArtifactHumanSandH3Linear, ...]


class H3BTRMTrainingStep(NamedTuple):
    """Joint game result and the student objective consumed by the optimizer."""

    game: H3BTRMStep
    student_objective: torch.Tensor


def construct_h3_masked_interval(
    transitions: tuple[H3FlowTransition, ...],
    window_start: int,
    window_length: int,
    *,
    device: torch.device,
) -> H3MaskedTrajectoryProgram:
    """Split one ordinary solver schedule into teacher/mixed/teacher regions."""

    window_end = window_start + window_length
    return construct_masked_h3_trajectory_program(
        transitions[:window_start],
        transitions[window_start:window_end],
        transitions[window_end:],
        device=device,
    )


def h3_btrm_archive_probabilities(
    archive: H3BTRMArchive,
    measure: H3BTRMArchiveMeasure,
) -> torch.Tensor:
    """Evaluate the declared, current-policy-independent historical measure."""

    archive_slots = torch.arange(
        archive.features.shape[0],
        device=archive.features.device,
        dtype=torch.int64,
    )
    live = archive_slots < archive.logical_count
    cell = (
        archive.partitions * measure.generation_mass.shape[0]
        + archive.generations
    )
    cell_count = torch.bincount(
        cell,
        weights=live.to(measure.partition_mass.dtype),
        minlength=(
            measure.partition_mass.shape[0]
            * measure.generation_mass.shape[0]
        ),
    )
    mass = live * measure.partition_mass.index_select(
        0,
        archive.partitions,
    ) * measure.generation_mass.index_select(
        0,
        archive.generations,
    )
    mass = mass / cell_count.index_select(0, cell).to(mass.dtype).clamp_min(1.0)
    return mass / mass.sum().clamp_min(torch.finfo(mass.dtype).tiny)


def sample_h3_btrm_archive(
    archive: H3BTRMArchive,
    measure: H3BTRMArchiveMeasure,
    sample_count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sample history only from the fixed partition-by-generation measure."""

    return torch.multinomial(
        h3_btrm_archive_probabilities(archive, measure),
        sample_count,
        replacement=True,
        generator=generator,
    )


def run_h3_btrm_training_step(
    initial_state: torch.Tensor,
    context: H3DenoisingContext,
    student_policy: torch.nn.Module,
    partitions: torch.Tensor,
    generations: torch.Tensor,
    student_anchor: torch.Tensor,
    student_anchor_weight: torch.Tensor,
    archive_slots: torch.Tensor,
    generator: torch.Generator,
    program: H3BTRMTrainingProgram,
    runtime: H3BTRMRuntime,
) -> H3BTRMTrainingStep:
    """Update online heads and student, then republish every W4 training shadow."""

    archive_indices = sample_h3_btrm_archive(
        runtime.archive,
        program.archive_measure,
        program.archive_sample_count,
        generator,
    )
    program.optimizer.zero_grad(set_to_none=True)
    game = run_h3_btrm_step(
        initial_state,
        context,
        student_policy,
        partitions,
        generations,
        archive_indices,
        archive_slots,
        program.game,
        runtime,
    )
    student_objective = (
        game.objectives.student + student_anchor_weight * student_anchor
    )
    student_objective.backward()
    program.optimizer.step()
    tuple(
        map(
            ArtifactHumanSandH3SparseSwiGLU.refresh_low_precision_training_state_,
            program.expert_modules,
        )
    )
    tuple(
        map(
            ArtifactHumanSandH3Linear.refresh_low_precision_training_state_,
            program.linear_modules,
        )
    )
    return H3BTRMTrainingStep(game, student_objective.detach())


__all__ = [
    "H3BTRMArchiveMeasure",
    "H3BTRMTrainingProgram",
    "H3BTRMTrainingStep",
    "construct_h3_masked_interval",
    "h3_btrm_archive_probabilities",
    "run_h3_btrm_training_step",
    "sample_h3_btrm_archive",
]
