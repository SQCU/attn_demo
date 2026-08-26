"""Higher-order composition of configured analytic moment functionals."""

from typing import NamedTuple

import triton
import triton.language as tl


class AnalyticMomentFunctional(NamedTuple):
    """Configured leaves consumed as a compile-time higher-order operand."""

    leaves: tuple[object, ...]


def compose_analytic_moment_functionals(
    functionals: tuple[object, ...],
) -> AnalyticMomentFunctional:
    """Name one ordered sum of source moment functions without source code."""

    return AnalyticMomentFunctional(functionals)


@triton.jit
def evaluate_analytic_moment_functional(
    producer,
    artifact_id,
    parameter,
    integer_parameter,
    artifact_float_values,
    artifact_integer_values,
    descriptors,
    top,
    left,
    size,
    height,
    width,
    active,
    max_bits,
    LEAVES: tl.constexpr,
):
    """Evaluate the selected branch of a configured functional sum."""

    terminal = tl.zeros(top.shape, tl.int1)
    support = tl.zeros(top.shape, tl.int1)
    sum0 = tl.zeros(top.shape, tl.float32)
    sum1 = tl.zeros(top.shape, tl.float32)
    sum2 = tl.zeros(top.shape, tl.float32)
    square0 = tl.zeros(top.shape, tl.float32)
    square1 = tl.zeros(top.shape, tl.float32)
    square2 = tl.zeros(top.shape, tl.float32)
    for index in tl.static_range(len(LEAVES)):
        selected = active & (producer == index)
        values = LEAVES[index](
            artifact_id,
            parameter,
            integer_parameter,
            artifact_float_values,
            artifact_integer_values,
            descriptors,
            top,
            left,
            size,
            height,
            width,
            selected,
            max_bits,
        )
        terminal = tl.where(selected, values[0], terminal)
        support = tl.where(selected, values[1], support)
        sum0 = tl.where(selected, values[2], sum0)
        sum1 = tl.where(selected, values[3], sum1)
        sum2 = tl.where(selected, values[4], sum2)
        square0 = tl.where(selected, values[5], square0)
        square1 = tl.where(selected, values[6], square1)
        square2 = tl.where(selected, values[7], square2)
    return terminal, support, sum0, sum1, sum2, square0, square1, square2


__all__ = [
    "AnalyticMomentFunctional",
    "compose_analytic_moment_functionals",
    "evaluate_analytic_moment_functional",
]
