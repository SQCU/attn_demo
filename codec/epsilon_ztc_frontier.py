"""Application orchestration for causal epsilon-ZTC frontier sampling."""

from collections.abc import Sequence

import torch

from src.data import (
    SampledSparseFrontierBatch,
    PackedSparseHaarCoefficients,
    SparseFrontierSamplingConfig,
    advance_sparse_frontier,
    begin_sparse_frontier,
    finalize_sparse_frontier,
    frontier_query,
    frontier_teacher_sequence,
)
from src.dnn.modules import SparseMultiLODContinuousSpectralImageTokenizer


def sample_sparse_frontier(
    coefficients: PackedSparseHaarCoefficients,
    model: SparseMultiLODContinuousSpectralImageTokenizer,
    sampling: SparseFrontierSamplingConfig,
    *,
    estimator_perplexity: float | Sequence[float],
    generator: torch.Generator | None = None,
) -> SampledSparseFrontierBatch:
    """Compose ordinary A-head calls with the pure sparse frontier program."""

    program = begin_sparse_frontier(
        coefficients,
        sampling,
        estimator_perplexity=estimator_perplexity,
        scale_normalization_fractional_bits=(
            model.sparse_config.scale_normalization_fractional_bits
        ),
    )
    cache = None
    while not program.complete:
        sequence = frontier_query(program)
        prediction = (
            model.sample_frontier_prefill(sequence)
            if cache is None
            else model.sample_frontier_append(sequence, cache)
        )
        cache = prediction.cache
        program = advance_sparse_frontier(
            program,
            prediction.logits,
            generator=generator,
        )
    teacher_logits = model.predict_frontier_successors(
        frontier_teacher_sequence(program)
    )
    return finalize_sparse_frontier(program, teacher_logits)


__all__ = ["sample_sparse_frontier"]
