"""One sparse SIT model/loss/backward tensor program."""

from __future__ import annotations

from typing import NamedTuple

import torch
from de_fault_transformer.model_execution import (
    detach_execution_observation,
    join_model_execution_gradients,
)

from src.losses import (
    counted_epsilon_successor_losses,
    sample_epsilon_ztc_log_epsilon_schedule,
    sparse_multilod_losses,
)
from codec.sit_sparse_training_observations import sparse_training_observations


class SparseTrainingUpdate(NamedTuple):
    observations: object
    optimization_objective: torch.Tensor


def sparse_training_forward_backward(
    operands,
    *,
    model,
    model_workspace,
    loss_workspace,
    loss_configuration,
    field_log_epsilon_anchors: torch.Tensor,
    accumulation_dtype: torch.dtype,
    successor_configuration,
    successor_log_epsilons,
    synchronizer,
) -> SparseTrainingUpdate:
    """Execute the ordinary sparse model and its configured losses once."""

    prepared, policy_operands = operands
    model_forward = model(
        prepared,
        workspace=model_workspace,
        sparsity_operands=policy_operands,
    )
    field_loss = loss_configuration["epsilon_ztc_field"]
    field_log_epsilon = sample_epsilon_ztc_log_epsilon_schedule(
        field_log_epsilon_anchors,
        continuous_samples=int(field_loss["continuous_samples_per_step"]),
    )
    losses = sparse_multilod_losses(
        model_forward,
        prepared,
        configuration=loss_configuration,
        workspace=loss_workspace,
        metadata_rvq_weight=model.config.metadata_rvq_fit_loss_weight,
        field_log_epsilon=field_log_epsilon,
        accumulation_dtype=accumulation_dtype,
    )
    successor_losses = None
    if successor_configuration is not None:
        successor_predictions = model.predict_epsilon_successors(
            model_forward,
            successor_log_epsilons,
        )
        successor_losses = counted_epsilon_successor_losses(
            successor_predictions,
            model_forward.auxiliary_states,
            successor_log_epsilons,
            teacher_weight=float(successor_configuration["teacher_weight"]),
            student_weight=float(successor_configuration["student_weight"]),
            decoder_weight=float(successor_configuration["decoder_weight"]),
            information_gap_weight=float(
                successor_configuration["information_gap_weight"]
            ),
            workspace=loss_workspace,
        )
    optimization_objective = losses.total + (
        0.0 if successor_losses is None else successor_losses.total
    )
    synchronizer.zero()
    gradients = torch.autograd.grad(
        optimization_objective,
        synchronizer.parameters,
        allow_unused=True,
    )
    join_model_execution_gradients(model)
    synchronizer.accumulate_gradients(gradients, final=True)
    synchronizer.finish()
    observations = sparse_training_observations(
        coefficients=prepared.ground_truth_coefficients,
        prepared=prepared,
        model_forward=model_forward,
        policy_operands=policy_operands,
        losses=losses,
        successor_losses=successor_losses,
        loss_workspace=loss_workspace,
        model_workspace=model_workspace,
        documents=prepared.ground_truth_coefficients.document_scale_counts.shape[0],
        scales=prepared.ground_truth_coefficients.scale_capacities.shape[1],
    )
    return detach_execution_observation(
        SparseTrainingUpdate(
            observations,
            optimization_objective,
        )
    )


__all__ = ["SparseTrainingUpdate", "sparse_training_forward_backward"]
