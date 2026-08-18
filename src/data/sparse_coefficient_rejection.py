"""Higher-order rejection sampling over counted sparse coefficient streams.

The public operation is deliberately factored as
``predicate(measure(coefficients, measure_operands), predicate_operands)``.
Both functions are selected at construction and consume tensor operand
relations, so adding a long weighting program changes neither this hardware
ABI nor the Haar/source kernels.  The selected carrier remains a non-owning
view over the caller's publication arena.
"""

from collections.abc import Callable
from typing import NamedTuple

import torch

from .analytic_sparse_haar import PackedSparseHaarCoefficients
from .sparse_coefficient_rejection_kernels import (
    SampledEpsilonPublicationArena,
    publish_sampled_epsilon_support,
)


class CompiledCoefficientMeasure(NamedTuple):
    """A compiled field measure and its opaque tensor operands."""

    function: Callable[[PackedSparseHaarCoefficients, object], object]
    operands: object


class CompiledCoefficientPredicate(NamedTuple):
    """A compiled sampling predicate and its opaque tensor operands."""

    function: Callable[
        [object, object, SampledEpsilonPublicationArena],
        PackedSparseHaarCoefficients,
    ]
    operands: object


class CompiledCoefficientRejection(NamedTuple):
    """One composable ``predicate ∘ measure`` sampling program."""

    measure: CompiledCoefficientMeasure
    predicate: CompiledCoefficientPredicate


class EpsilonThresholdPredicateOperands(NamedTuple):
    """Counted extent and configured coarse-prefix rule for epsilon sampling."""

    row_count: int
    document_count: int
    scale_count: int
    minimum_threshold_scale: int


class SparseCoefficientRejectionContinuation(NamedTuple):
    """Device-live selected stream and arena ownership for its next consumer."""

    source: PackedSparseHaarCoefficients
    selected: PackedSparseHaarCoefficients
    logical_row_count: torch.Tensor
    arena: SampledEpsilonPublicationArena


def ground_truth_epsilon_measure(
    coefficients: PackedSparseHaarCoefficients,
    _operands: object,
) -> PackedSparseHaarCoefficients:
    """Expose the already measured continuous critical-epsilon field."""

    return coefficients


def sampled_epsilon_threshold_predicate(
    measured: object,
    operands: object,
    arena: SampledEpsilonPublicationArena,
) -> PackedSparseHaarCoefficients:
    """Sample the configured epsilon operand against a measured ZTC field."""

    coefficients = measured
    threshold = operands
    return publish_sampled_epsilon_support(
        coefficients,
        arena,
        row_count=threshold.row_count,
        document_count=threshold.document_count,
        scale_count=threshold.scale_count,
        minimum_threshold_scale=threshold.minimum_threshold_scale,
    )


def compile_ground_truth_epsilon_rejection(
    *,
    row_count: int,
    document_count: int,
    scale_count: int,
    minimum_threshold_scale: int,
) -> CompiledCoefficientRejection:
    """Construct the ordinary ground-truth epsilon rejection program."""

    return CompiledCoefficientRejection(
        measure=CompiledCoefficientMeasure(
            function=ground_truth_epsilon_measure,
            operands=(),
        ),
        predicate=CompiledCoefficientPredicate(
            function=sampled_epsilon_threshold_predicate,
            operands=EpsilonThresholdPredicateOperands(
                row_count=row_count,
                document_count=document_count,
                scale_count=scale_count,
                minimum_threshold_scale=minimum_threshold_scale,
            ),
        ),
    )


def reject_sparse_coefficients(
    coefficients: PackedSparseHaarCoefficients,
    rejection: CompiledCoefficientRejection,
    arena: SampledEpsilonPublicationArena,
) -> tuple[
    PackedSparseHaarCoefficients,
    SparseCoefficientRejectionContinuation,
]:
    """Evaluate one compiled measure/predicate composition without copying."""

    measured = rejection.measure.function(
        coefficients,
        rejection.measure.operands,
    )
    selected = rejection.predicate.function(
        measured,
        rejection.predicate.operands,
        arena,
    )
    return selected, SparseCoefficientRejectionContinuation(
        source=coefficients,
        selected=selected,
        logical_row_count=selected.logical_row_count,
        arena=arena,
    )


__all__ = [
    "CompiledCoefficientMeasure",
    "CompiledCoefficientPredicate",
    "CompiledCoefficientRejection",
    "EpsilonThresholdPredicateOperands",
    "SparseCoefficientRejectionContinuation",
    "compile_ground_truth_epsilon_rejection",
    "ground_truth_epsilon_measure",
    "reject_sparse_coefficients",
    "sampled_epsilon_threshold_predicate",
]
