"""Higher-order rejection over counted sparse coefficient relations.

Python function application is the public composition: a measure maps the
coefficient relation to a measurement, then a predicate consumes that
measurement, its caller-owned arena, and any construction-selected operands.
The ``ParamSpec`` preserves that operand signature without an auxiliary bound-
operation record or an interpreter for function application.
"""

from collections.abc import Callable
from typing import Concatenate

from .analytic_sparse_haar import PackedSparseHaarCoefficients
from .sparse_coefficient_rejection_kernels import (
    SampledEpsilonPublicationArena,
    publish_sampled_epsilon_support,
)


def ground_truth_epsilon_measure(
    coefficients: PackedSparseHaarCoefficients,
) -> PackedSparseHaarCoefficients:
    """Expose the already measured continuous critical-epsilon field."""

    return coefficients


def sampled_epsilon_threshold_predicate(
    coefficients: PackedSparseHaarCoefficients,
    arena: SampledEpsilonPublicationArena,
    *,
    row_count: int,
    document_count: int,
    scale_count: int,
    minimum_threshold_scale: int,
) -> PackedSparseHaarCoefficients:
    """Sample one epsilon operand against a measured ZTC field."""

    return publish_sampled_epsilon_support(
        coefficients,
        arena,
        row_count=row_count,
        document_count=document_count,
        scale_count=scale_count,
        minimum_threshold_scale=minimum_threshold_scale,
    )


def reject_sparse_coefficients[
    Input,
    Measurement,
    Arena,
    Output,
    **PredicateOperands,
](
    coefficients: Input,
    measure: Callable[[Input], Measurement],
    predicate: Callable[
        Concatenate[Measurement, Arena, PredicateOperands],
        Output,
    ],
    arena: Arena,
    *args: PredicateOperands.args,
    **operands: PredicateOperands.kwargs,
) -> Output:
    """Apply ``predicate(measure(coefficients), arena, *operands)`` directly."""

    return predicate(measure(coefficients), arena, *args, **operands)


__all__ = [
    "ground_truth_epsilon_measure",
    "reject_sparse_coefficients",
    "sampled_epsilon_threshold_predicate",
]
