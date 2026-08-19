"""Higher-order sampling of an implicit coefficient-tree frontier."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .sparse_haar_addressing import compact_rectangular_morton_rank


class CompiledTreeExpansion(NamedTuple):
    """Compiled ``predicate(measure(position), operands)`` composition."""

    measure: object
    predicate: object
    integer_operands: torch.Tensor
    float_operands: torch.Tensor
    integer_stride: int
    float_stride: int


@triton.jit
def dyadic_tree_position_measure(
    top,
    left,
    size,
    height,
    width,
    wave,
    maximum_morton_bit_count,
):
    """Measure a node in scale-parallel Morton coordinates."""

    root_size = size << wave
    root_height = (height + root_size - 1) // root_size
    root_width = (width + root_size - 1) // root_size
    root_count = root_height * root_width
    wave_multiplier = 1 << (2 * wave)
    full_wave_count = root_count * wave_multiplier
    full_prefix_count = root_count * (((wave_multiplier << 2) - 1) // 3)
    wave_rank = compact_rectangular_morton_rank(
        top // size,
        left // size,
        (height + size - 1) // size,
        (width + size - 1) // size,
        maximum_morton_bit_count,
    )
    return full_wave_count, full_prefix_count, wave_rank


@triton.jit
def budgeted_rotated_morton_predicate(
    measured,
    integer_operands,
    _float_operands,
    document,
    requested,
    INTEGER_STRIDE: tl.constexpr,
    _FLOAT_STRIDE: tl.constexpr,
    CELLS_PER_BRICK: tl.constexpr,
):
    """Select a deterministic counted prefix under a per-document budget."""

    full_wave_count, full_prefix_count, wave_rank = measured
    budget = tl.load(integer_operands + document)
    seed = tl.load(integer_operands + INTEGER_STRIDE + document)
    node_limit = tl.maximum(budget * CELLS_PER_BRICK, 1)
    remaining = tl.maximum(node_limit - full_prefix_count, 0)
    split_quota = tl.minimum(full_wave_count, remaining // 4)
    nonempty_wave = tl.maximum(full_wave_count, 1)
    rotation = (seed & 0x7FFFFFFFFFFFFFFF) % nonempty_wave
    selected_rank = (wave_rank + rotation) % nonempty_wave
    return requested & ((budget < 0) | (selected_rank < split_quota))


def compile_budgeted_tree_expansion(
    integer_operands: torch.Tensor,
    float_operands: torch.Tensor,
) -> CompiledTreeExpansion:
    """Bind device operand relations without copying or specializing values."""

    return CompiledTreeExpansion(
        measure=dyadic_tree_position_measure,
        predicate=budgeted_rotated_morton_predicate,
        integer_operands=integer_operands,
        float_operands=float_operands,
        integer_stride=integer_operands.shape[1],
        float_stride=float_operands.shape[1],
    )


__all__ = [
    "CompiledTreeExpansion",
    "compile_budgeted_tree_expansion",
]
