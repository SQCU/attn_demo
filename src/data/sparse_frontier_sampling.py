"""Causal GT/estimator meta-sampling contracts for sparse tensor programs."""

from dataclasses import dataclass
import torch

from .analytic_sparse_haar import PackedSparseHaarCoefficients
from .sparse_multilod import SparseCoefficientTokenLayout


@dataclass(slots=True)
class SparseFrontierEstimatorSequence:
    """Document-major causal coefficient prefix and current-row queries."""

    values: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    source_to_sequence: torch.Tensor
    geometry_headers: torch.Tensor
    input_scales: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    query_indices: torch.Tensor
    conditions: torch.Tensor

    @property
    def row_count(self) -> int:
        return self.scale_ids.shape[0]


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

    execution_coefficients: PackedSparseHaarCoefficients
    ground_truth_coefficients: PackedSparseHaarCoefficients
    token_layout: SparseCoefficientTokenLayout | None
    trace: SparseFrontierSamplingTraceBatch

    @property
    def document_count(self) -> int:
        return self.execution_coefficients.document_scale_counts.shape[0]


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
    "SparseFrontierEstimatorSequence",
    "SparseFrontierSamplingConfig",
    "SparseFrontierSamplingTraceBatch",
    "estimator_probability_from_perplexity",
]
