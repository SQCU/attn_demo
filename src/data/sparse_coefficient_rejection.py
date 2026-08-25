"""Higher-order rejection sampling over counted sparse coefficient streams.

The public operation is deliberately factored as
``predicate(measure(coefficients, measure_operands), predicate_operands)``.
Both functions are selected at construction and consume tensor operand
relations, so adding a long weighting program changes neither this hardware
ABI nor the Haar/source kernels.  The selected carrier remains a non-owning
view over the caller's publication arena.
"""

import torch

from src.representation_functionals import (
    BoundMeasure,
    BoundPredicate,
    select,
)

from .analytic_sparse_haar import PackedSparseHaarCoefficients
from .sparse_coefficient_rejection_kernels import (
    SampledEpsilonPublicationArena,
    publish_sampled_epsilon_support,
)


type CoefficientMeasure = BoundMeasure[
    PackedSparseHaarCoefficients,
    object,
    object,
]
type CoefficientPredicate = BoundPredicate[
    object,
    object,
    SampledEpsilonPublicationArena,
    PackedSparseHaarCoefficients,
]
type CoefficientRejection = tuple[CoefficientMeasure, CoefficientPredicate]
type EpsilonThresholdPredicateOperands = tuple[int, int, int, int]
type SparseCoefficientRejectionContinuation = tuple[
    PackedSparseHaarCoefficients,
    PackedSparseHaarCoefficients,
    torch.Tensor,
    SampledEpsilonPublicationArena,
]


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

    match measured, operands:
        case coefficients, (
            row_count,
            document_count,
            scale_count,
            minimum_threshold_scale,
        ):
            return publish_sampled_epsilon_support(
                coefficients,
                arena,
                row_count=row_count,
                document_count=document_count,
                scale_count=scale_count,
                minimum_threshold_scale=minimum_threshold_scale,
            )


def compile_ground_truth_epsilon_rejection(
    *,
    row_count: int,
    document_count: int,
    scale_count: int,
    minimum_threshold_scale: int,
) -> CoefficientRejection:
    """Construct the ordinary ground-truth epsilon rejection program."""

    return (
        (ground_truth_epsilon_measure, ()),
        (
            sampled_epsilon_threshold_predicate,
            (
                row_count,
                document_count,
                scale_count,
                minimum_threshold_scale,
            ),
        ),
    )


def reject_sparse_coefficients(
    coefficients: PackedSparseHaarCoefficients,
    rejection: CoefficientRejection,
    arena: SampledEpsilonPublicationArena,
) -> tuple[
    PackedSparseHaarCoefficients,
    SparseCoefficientRejectionContinuation,
]:
    """Evaluate one compiled measure/predicate composition without copying."""

    match rejection:
        case measurement, selection:
            selected = select(
                coefficients,
                measurement,
                selection,
                arena,
            )
    return selected, (
        coefficients,
        selected,
        selected.logical_row_count,
        arena,
    )


__all__ = [
    "CoefficientMeasure",
    "CoefficientPredicate",
    "CoefficientRejection",
    "EpsilonThresholdPredicateOperands",
    "SparseCoefficientRejectionContinuation",
    "compile_ground_truth_epsilon_rejection",
    "ground_truth_epsilon_measure",
    "reject_sparse_coefficients",
    "sampled_epsilon_threshold_predicate",
]
