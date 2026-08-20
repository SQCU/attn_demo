"""Complete-mask contiguous-trajectory BTRM game for sparse H3 recovery."""

from __future__ import annotations

from typing import NamedTuple

import torch

from src.dnn.modules.minimax_h3_sparse_model import H3PackedExecutionLayout


class H3FlowTransition(NamedTuple):
    """One declared solver edge in an ordinary denoising schedule."""

    timestep: torch.Tensor
    next_timestep: torch.Tensor
    state_scale: torch.Tensor
    prediction_scale: torch.Tensor


class H3DenoisingContext(NamedTuple):
    """Conditioning inputs and the one packed-layout authority."""

    audio_hidden: torch.Tensor
    text_hidden: torch.Tensor
    layout: H3PackedExecutionLayout


class H3BTRMPairProgram(NamedTuple):
    """Complete mask cube and its ordinal and edge comparison relations."""

    masks: torch.Tensor
    ordinals: torch.Tensor
    preferred: torch.Tensor
    dispreferred: torch.Tensor
    edge_teacher: torch.Tensor
    edge_student: torch.Tensor


class H3MaskedTrajectoryProgram(NamedTuple):
    """Construction-authored prefix, mixed window, and teacher suffix."""

    prefix: tuple[H3FlowTransition, ...]
    window: tuple[H3FlowTransition, ...]
    suffix: tuple[H3FlowTransition, ...]
    pairs: H3BTRMPairProgram


class H3MaskedTrajectoryRollout(NamedTuple):
    """Every mixed-window state and every completed teacher-suffix result."""

    window_states: torch.Tensor
    final_states: torch.Tensor


class H3BTRMArchive(NamedTuple):
    """Permanent matched-group history under a caller-authored sample measure."""

    features: torch.Tensor
    partitions: torch.Tensor
    generations: torch.Tensor

    @staticmethod
    def empty(
        mask_count: int,
        feature_width: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "H3BTRMArchive":
        return H3BTRMArchive(
            features=torch.empty(
                0,
                mask_count,
                feature_width,
                device=device,
                dtype=dtype,
            ),
            partitions=torch.empty(0, device=device, dtype=torch.int64),
            generations=torch.empty(0, device=device, dtype=torch.int64),
        )


class H3BTRMObjectives(NamedTuple):
    """Separated simultaneous-game objectives and next permanent archive."""

    head: torch.Tensor
    student: torch.Tensor
    head_accuracy: torch.Tensor
    maximum_edge_advantage: torch.Tensor
    archive: H3BTRMArchive


class H3BTRMHeadUpdate(NamedTuple):
    """One online-Newton head update and its local quadratic evidence."""

    gradient_norm: torch.Tensor
    direction_norm: torch.Tensor
    minimum_hessian_eigenvalue: torch.Tensor


def construct_btrm_pair_program(
    window_length: int,
    *,
    device: torch.device,
) -> H3BTRMPairProgram:
    """Enumerate all masks, unequal-ordinal pairs, and one-bit cube edges."""

    mask_ids = torch.arange(1 << window_length, device=device, dtype=torch.int64)
    bit_ids = torch.arange(window_length, device=device, dtype=torch.int64)
    masks = ((mask_ids[:, None] >> bit_ids[None, :]) & 1).to(torch.bool)
    ordinals = masks.sum(dim=1)
    preferred, dispreferred = torch.where(
        ordinals[:, None] > ordinals[None, :]
    )
    student_mask, edge_bit = torch.where(~masks)
    teacher_mask = student_mask | (1 << edge_bit)
    return H3BTRMPairProgram(
        masks,
        ordinals,
        preferred,
        dispreferred,
        teacher_mask,
        student_mask,
    )


def construct_masked_h3_trajectory_program(
    prefix: tuple[H3FlowTransition, ...],
    window: tuple[H3FlowTransition, ...],
    suffix: tuple[H3FlowTransition, ...],
    *,
    device: torch.device,
) -> H3MaskedTrajectoryProgram:
    """Bind schedule edges and the complete mask cube from one window owner."""

    return H3MaskedTrajectoryProgram(
        prefix,
        window,
        suffix,
        construct_btrm_pair_program(len(window), device=device),
    )


def run_masked_h3_trajectory(
    initial_state: torch.Tensor,
    context: H3DenoisingContext,
    program: H3MaskedTrajectoryProgram,
    teacher_policy: torch.nn.Module,
    student_policy: torch.nn.Module,
) -> H3MaskedTrajectoryRollout:
    """Execute the complete short mask hypercube inside one ordinary trajectory."""

    prefix_state = initial_state
    for step in program.prefix:
        prefix_state = teacher_policy(prefix_state, context, step)

    mask_count = program.pairs.masks.shape[0]
    state = prefix_state[:, None].expand(
        prefix_state.shape[0],
        mask_count,
        *prefix_state.shape[1:],
    )
    states = [state]
    state_tail = (1,) * (state.ndim - 2)
    for ordinal, step in enumerate(program.window):
        teacher_state = teacher_policy(state, context, step)
        student_state = student_policy(state, context, step)
        teacher_bit = program.pairs.masks[:, ordinal].reshape(
            1,
            mask_count,
            *state_tail,
        )
        state = torch.where(teacher_bit, teacher_state, student_state)
        states.append(state)

    for step in program.suffix:
        state = teacher_policy(state, context, step)
    return H3MaskedTrajectoryRollout(torch.stack(states, dim=0), state)


def append_btrm_archive(
    archive: H3BTRMArchive,
    features: torch.Tensor,
    partitions: torch.Tensor,
    generations: torch.Tensor,
) -> H3BTRMArchive:
    """Append every new student mask group without current-policy resampling bias."""

    return H3BTRMArchive(
        features=torch.cat((archive.features, features.detach()), dim=0),
        partitions=torch.cat((archive.partitions, partitions.detach()), dim=0),
        generations=torch.cat((archive.generations, generations.detach()), dim=0),
    )


class LinearH3BTRMHeads(torch.nn.Module):
    """Norm-bounded linear preference heads over behavior-only features."""

    def __init__(self, head_count: int, feature_width: int, radius: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(head_count, feature_width))
        self.bias = torch.nn.Parameter(torch.zeros(head_count))
        self.register_buffer("radius", torch.tensor(float(radius)))

    def bounded_weight(self) -> torch.Tensor:
        norm = self.weight.norm(dim=1, keepdim=True)
        scale = (self.radius / norm.clamp_min(torch.finfo(norm.dtype).tiny)).clamp_max(1.0)
        return self.weight * scale

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.einsum("...f,hf->...h", features, self.bounded_weight()) + self.bias


class H3BTRMFeatureMap(torch.nn.Module):
    """Bounded trajectory-only features with no mask or checkpoint side channel."""

    def __init__(
        self,
        state_width: int,
        retained_width: int,
        trajectory: H3MaskedTrajectoryProgram,
        feature_radius: float,
    ) -> None:
        super().__init__()
        self.window_length = len(trajectory.window)
        projection = torch.empty(state_width, retained_width)
        torch.nn.init.orthogonal_(projection)
        self.register_buffer("projection", projection)
        self.register_buffer("feature_radius", torch.tensor(float(feature_radius)))

    def forward(self, rollout: H3MaskedTrajectoryRollout) -> torch.Tensor:
        window = torch.einsum(
            "tbm...h,hr->tbm...r",
            rollout.window_states,
            self.projection,
        )
        final = torch.einsum(
            "bm...h,hr->bm...r",
            rollout.final_states,
            self.projection,
        )
        window_reduce_dims = tuple(range(3, window.ndim - 1))
        final_reduce_dims = tuple(range(2, final.ndim - 1))
        pooled_window = window.mean(dim=window_reduce_dims)
        pooled_final = final.mean(dim=final_reduce_dims)
        increments = pooled_window[1:] - pooled_window[:-1]
        start = pooled_window[0]
        features = torch.cat(
            (
                start,
                pooled_final,
                increments.permute(1, 2, 0, 3).reshape(
                    start.shape[0],
                    start.shape[1],
                    self.window_length * increments.shape[-1],
                ),
            ),
            dim=-1,
        )
        norm = features.norm(dim=-1, keepdim=True)
        scale = (
            self.feature_radius
            / norm.clamp_min(torch.finfo(norm.dtype).tiny)
        ).clamp_max(1.0)
        return features * scale


def _weighted_pair_loss(
    scores: torch.Tensor,
    pair_program: H3BTRMPairProgram,
    group_head_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    preferred = scores.index_select(1, pair_program.preferred)
    dispreferred = scores.index_select(1, pair_program.dispreferred)
    difference = preferred - dispreferred
    weights = group_head_weights[:, None, :]
    objective = (
        torch.nn.functional.softplus(-difference) * weights
    ).sum() / weights.expand_as(difference).sum().clamp_min(1.0)
    accuracy = (
        (difference > 0.0).to(scores.dtype) * weights
    ).sum() / weights.expand_as(difference).sum().clamp_min(1.0)
    return objective, accuracy


def online_h3_btrm_objectives(
    current_features: torch.Tensor,
    current_partitions: torch.Tensor,
    current_generations: torch.Tensor,
    archive_indices: torch.Tensor,
    archive: H3BTRMArchive,
    heads: LinearH3BTRMHeads,
    partition_head_weights: torch.Tensor,
    pair_program: H3BTRMPairProgram,
    student_head_weights: torch.Tensor,
) -> H3BTRMObjectives:
    """Produce simultaneous head and student losses with explicit ownership."""

    historical_features = archive.features.index_select(0, archive_indices)
    historical_partitions = archive.partitions.index_select(0, archive_indices)
    head_features = torch.cat(
        (historical_features, current_features.detach()),
        dim=0,
    )
    head_partitions = torch.cat(
        (historical_partitions, current_partitions),
        dim=0,
    )
    head_scores = heads(head_features.float())
    head_group_weights = partition_head_weights.index_select(0, head_partitions)
    head_objective, head_accuracy = _weighted_pair_loss(
        head_scores,
        pair_program,
        head_group_weights,
    )

    detached_weight = heads.bounded_weight().detach()
    student_scores = torch.einsum(
        "gmf,hf->gmh",
        current_features.float(),
        detached_weight,
    ) + heads.bias.detach()
    teacher_edge = student_scores.index_select(1, pair_program.edge_teacher)
    student_edge = student_scores.index_select(1, pair_program.edge_student)
    positive_advantage = (teacher_edge - student_edge).clamp_min(0.0)
    edge_weights = student_head_weights[None, None, :]
    student_objective = (
        positive_advantage.square() * edge_weights
    ).sum() / edge_weights.expand_as(positive_advantage).sum().clamp_min(1.0)
    next_archive = append_btrm_archive(
        archive,
        current_features,
        current_partitions,
        current_generations,
    )
    return H3BTRMObjectives(
        head_objective,
        student_objective,
        head_accuracy,
        positive_advantage.amax(),
        next_archive,
    )


def online_newton_btrm_head_step(
    features: torch.Tensor,
    partitions: torch.Tensor,
    heads: LinearH3BTRMHeads,
    partition_head_weights: torch.Tensor,
    pair_program: H3BTRMPairProgram,
    ridge: torch.Tensor,
    learning_rate: torch.Tensor,
) -> H3BTRMHeadUpdate:
    """Update every convex linear head from the same fixed-mixture pair batch."""

    detached = features.detach().float()
    preferred = detached.index_select(1, pair_program.preferred)
    dispreferred = detached.index_select(1, pair_program.dispreferred)
    difference = preferred - dispreferred
    head_weights = partition_head_weights.index_select(0, partitions)
    pair_weights = head_weights[:, None, :].expand(
        difference.shape[0],
        difference.shape[1],
        heads.weight.shape[0],
    )
    bounded = heads.bounded_weight().detach()
    logits = torch.einsum("gpf,hf->gph", difference, bounded)
    probability = torch.sigmoid(logits)
    mass = pair_weights.sum(dim=(0, 1)).clamp_min(1.0)
    gradient = torch.einsum(
        "gph,gph,gpf->hf",
        pair_weights,
        probability - 1.0,
        difference,
    ) / mass[:, None] + ridge * bounded
    curvature_weight = pair_weights * probability * (1.0 - probability)
    hessian = torch.einsum(
        "gph,gpf,gpd->hfd",
        curvature_weight,
        difference,
        difference,
    ) / mass[:, None, None]
    identity = torch.eye(
        difference.shape[-1],
        device=difference.device,
        dtype=difference.dtype,
    )
    hessian = hessian + ridge * identity[None, :, :]
    direction = torch.linalg.solve(hessian, gradient[:, :, None]).squeeze(-1)
    next_weight = bounded - learning_rate * direction
    next_norm = next_weight.norm(dim=1, keepdim=True)
    next_scale = (
        heads.radius / next_norm.clamp_min(torch.finfo(next_norm.dtype).tiny)
    ).clamp_max(1.0)
    with torch.no_grad():
        heads.weight.copy_(next_weight * next_scale)
    minimum_eigenvalue = torch.linalg.eigvalsh(hessian).amin(dim=1)
    return H3BTRMHeadUpdate(
        gradient.norm(dim=1),
        direction.norm(dim=1),
        minimum_eigenvalue,
    )


__all__ = [
    "H3BTRMArchive",
    "H3BTRMObjectives",
    "H3BTRMHeadUpdate",
    "H3BTRMPairProgram",
    "H3DenoisingContext",
    "H3FlowTransition",
    "H3MaskedTrajectoryProgram",
    "H3MaskedTrajectoryRollout",
    "H3BTRMFeatureMap",
    "LinearH3BTRMHeads",
    "append_btrm_archive",
    "construct_btrm_pair_program",
    "construct_masked_h3_trajectory_program",
    "online_h3_btrm_objectives",
    "online_newton_btrm_head_step",
    "run_masked_h3_trajectory",
]
