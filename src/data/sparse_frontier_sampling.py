"""Causal GT/estimator meta-sampling contracts for sparse tensor programs."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import torch

from .sparse_multilod import (
    SparseCoefficientRows,
    SparseCoefficientTokenLayout,
    SparseMultiLODBatch,
)


@dataclass(slots=True)
class SparseFrontierEstimatorSequence:
    """Document-major causal coefficient prefix and current-row queries."""

    row_groups: tuple[SparseCoefficientRows, ...]
    row_group_sequence_indices: tuple[torch.Tensor, ...]
    row_group_scales: tuple[int, ...]
    geometry_headers: torch.Tensor
    scale_ids: torch.Tensor
    sequence_ordinals: torch.Tensor
    input_scales: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    query_indices: torch.Tensor
    conditions: torch.Tensor

    @property
    def row_count(self) -> int:
        return self.scale_ids.shape[0]


class SparseFrontierEstimatorStep(NamedTuple):
    """One no-grad causal query and its tensor-only continuation state."""

    logits: torch.Tensor
    state: object


class SparseFrontierEstimator(NamedTuple):
    """Sampling and teacher forcing through one parameterized causal head."""

    prefill: Callable[
        [SparseFrontierEstimatorSequence],
        SparseFrontierEstimatorStep,
    ]
    append: Callable[
        [SparseFrontierEstimatorSequence, object],
        SparseFrontierEstimatorStep,
    ]
    teacher: Callable[[SparseFrontierEstimatorSequence], torch.Tensor]


@dataclass(slots=True)
class SparseFrontierSamplingConfig:
    """Policy for progressively exposing one sparse document batch."""

    maximum_scale_count: int
    sampling_temperature: float
    category_count: int = 16


@dataclass(slots=True)
class SparseFrontierSamplingTraceBatch:
    """Scale-packed A-policy supervision and device-resident corpus laws."""

    scale_logits: tuple[torch.Tensor, ...]
    scale_target_masks: tuple[torch.Tensor, ...]
    scale_sampled_masks: tuple[torch.Tensor, ...]
    scale_estimator_selections: tuple[torch.Tensor, ...]
    scale_estimator_probabilities: tuple[float, ...]
    executed_rows: int
    document_scale_executed_row_counts: torch.Tensor
    document_scale_ground_truth_row_counts: torch.Tensor
    document_scale_ground_truth_capacities: torch.Tensor
    document_scale_ground_truth_squared_sums: torch.Tensor
    document_scale_ground_truth_valid_counts: torch.Tensor


@dataclass(slots=True)
class SampledSparseFrontierBatch:
    """One A execution view plus its independent sparse corpus target."""

    execution_coefficients: SparseMultiLODBatch
    ground_truth_coefficients: SparseMultiLODBatch
    token_layout: SparseCoefficientTokenLayout | None
    trace: SparseFrontierSamplingTraceBatch

    @property
    def document_count(self) -> int:
        return self.execution_coefficients.document_count


def estimator_probability_from_perplexity(
    perplexity: float,
    *,
    category_count: int,
) -> float:
    """Map uniform-to-certain estimator quality onto GT-to-model sampling."""

    if category_count <= 1:
        raise ValueError("category_count must exceed one")
    return min(
        1.0,
        max(
            0.0,
            (category_count - float(perplexity)) / (category_count - 1),
        ),
    )


__all__ = [
    "SampledSparseFrontierBatch",
    "SparseFrontierEstimator",
    "SparseFrontierEstimatorSequence",
    "SparseFrontierEstimatorStep",
    "SparseFrontierSamplingConfig",
    "SparseFrontierSamplingTraceBatch",
    "estimator_probability_from_perplexity",
]
