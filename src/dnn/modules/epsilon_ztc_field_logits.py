"""Evaluate continuous epsilon-ZTC fields as successor-mask logits."""

from __future__ import annotations

import torch

from .epsilon_ztc_field_types import ContinuousEpsilonZTCField

def epsilon_ztc_mask_logits(
    field: ContinuousEpsilonZTCField,
    row_log_epsilon: torch.Tensor,
) -> torch.Tensor:
    """Evaluate four survival fields as one 16-way successor-mask law."""

    edge_logits = (
        field.log_critical_epsilon
        - row_log_epsilon.to(field.log_critical_epsilon)[:, None]
    ) * field.precision
    mask_ids = torch.arange(16, dtype=torch.int64, device=edge_logits.device)
    bits = mask_ids[:, None].bitwise_right_shift(
        torch.arange(4, dtype=torch.int64, device=edge_logits.device)[None]
    ).bitwise_and(1).bool()
    live = functional.logsigmoid(edge_logits)[:, None, :]
    dead = functional.logsigmoid(-edge_logits)[:, None, :]
    return torch.where(bits[None], live, dead).sum(dim=-1)


__all__ = [
    "CountedEpsilonZTCFieldRVQWorkspace",
    "ContinuousEpsilonZTCField",
    "EpsilonZTCDocumentQuantization",
    "EpsilonZTCFieldEstimate",
    "EpsilonZTCFieldEstimator",
    "EpsilonZTCFieldEstimatorConfig",
    "EpsilonZTCFieldRVQ",
    "EpsilonZTCFieldRVQCode",
    "EpsilonZTCFieldRVQEncoding",
    "EpsilonZTCFieldSample",
    "PackedEpsilonZTCSequence",
    "allocate_counted_epsilon_ztc_field_rvq_workspace",
    "epsilon_ztc_mask_logits",
]

__all__ = ["epsilon_ztc_mask_logits"]
