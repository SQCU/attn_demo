"""Observable rate and support objectives for stochastic SIT routing."""

from typing import NamedTuple, TYPE_CHECKING

import torch
import torch.nn.functional as F

from src.data.epsilon_successor import EpsilonSuccessorTargets

if TYPE_CHECKING:
    from src.dnn.modules.stochastic_sit_routing import StochasticSITRouting


class StochasticSITRoutingLosses(NamedTuple):
    """Separate support calibration and information-price terms."""

    total: torch.Tensor
    coefficient_support_nll: torch.Tensor
    coefficient_expected_retention: torch.Tensor
    coefficient_sampled_retention: torch.Tensor
    latent_expected_retention: torch.Tensor
    latent_sampled_retention: torch.Tensor


def stochastic_sit_routing_losses(
    routing: "StochasticSITRouting",
    targets: EpsilonSuccessorTargets,
    *,
    coefficient_target_epsilon_index: int,
    coefficient_support_nll_weight: float,
    coefficient_compute_price: float,
    latent_rate_price: float,
    accumulation_dtype: torch.dtype,
) -> StochasticSITRoutingLosses:
    """Price sampled information support without a load-balancing target."""

    zero = targets.conditions.new_zeros((), dtype=accumulation_dtype)
    coefficient_support_nll = zero
    coefficient_expected_retention = zero
    coefficient_sampled_retention = zero
    if routing.coefficient_support is not None:
        coefficient = routing.coefficient_support
        logits = coefficient.logits.to(accumulation_dtype)
        target_masks = targets.mask_ids[
            :,
            coefficient_target_epsilon_index,
        ].to(torch.int64)
        validity = targets.validity[
            :,
            coefficient_target_epsilon_index,
        ].to(accumulation_dtype)
        row_nll = F.cross_entropy(
            logits,
            target_masks,
            reduction="none",
        )
        coefficient_support_nll = (
            row_nll * validity
        ).sum() / validity.sum()
        coefficient_expected_retention = (
            coefficient.expected_child_retention.to(accumulation_dtype)
        )
        coefficient_sampled_retention = (
            coefficient.sampled_child_retention.to(accumulation_dtype)
        )
    latent_expected_retention = zero
    latent_sampled_retention = zero
    if routing.latent_emission is not None:
        latent_expected_retention = (
            routing.latent_emission.expected_retention.to(
                accumulation_dtype
            )
        )
        latent_sampled_retention = (
            routing.latent_emission.sampled_retention.to(
                accumulation_dtype
            )
        )
    total = (
        coefficient_support_nll_weight * coefficient_support_nll
        + coefficient_compute_price * coefficient_expected_retention
        + latent_rate_price * latent_expected_retention
    )
    return StochasticSITRoutingLosses(
        total=total,
        coefficient_support_nll=coefficient_support_nll,
        coefficient_expected_retention=coefficient_expected_retention,
        coefficient_sampled_retention=coefficient_sampled_retention,
        latent_expected_retention=latent_expected_retention,
        latent_sampled_retention=latent_sampled_retention,
    )


__all__ = [
    "StochasticSITRoutingLosses",
    "stochastic_sit_routing_losses",
]
