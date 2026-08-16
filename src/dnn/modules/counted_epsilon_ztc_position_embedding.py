"""Counted epsilon-ZTC field position embeddings."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
    _rvq_program_count,
)

@triton.jit
def _position_embedding_forward_kernel(
    scale_ids,
    ordinals,
    address_row_base,
    weight,
    logical_row_count,
    output,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    RADICES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    base = tl.load(address_row_base)
    row = tl.program_id(0)
    row_step = tl.num_programs(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    column_live = columns < WIDTH
    while row < terminal:
        accum = tl.zeros((BLOCK,), tl.float32)
        for coordinate in range(2):
            coordinate_values = scale_ids if coordinate == 0 else ordinals
            value = tl.load(coordinate_values + base + row)
            value = value.to(tl.int64)
            for radix in range(RADICES):
                digit = (value >> (8 * radix)) & 255
                index = coordinate * RADICES * 256 + radix * 256 + digit
                accum += tl.load(
                    weight + index * WIDTH + columns,
                    mask=column_live,
                    other=0.0,
                )
        tl.store(
            output + row * WIDTH + columns,
            accum * (2 * RADICES) ** -0.5,
            mask=column_live,
        )
        row += row_step


@triton.jit
def _position_embedding_backward_kernel(
    scale_ids,
    ordinals,
    address_row_base,
    output_gradient,
    logical_row_count,
    weight_gradient,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    RADICES: tl.constexpr,
    GRADIENT_ROW_STRIDE: tl.constexpr,
    GRADIENT_COLUMN_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    base = tl.load(address_row_base)
    row = tl.program_id(0)
    row_step = tl.num_programs(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    column_live = columns < WIDTH
    while row < terminal:
        gradient = tl.load(
            output_gradient
            + row * GRADIENT_ROW_STRIDE
            + columns * GRADIENT_COLUMN_STRIDE,
            mask=column_live,
            other=0.0,
        ).to(tl.float32) * (2 * RADICES) ** -0.5
        for coordinate in range(2):
            coordinate_values = scale_ids if coordinate == 0 else ordinals
            value = tl.load(coordinate_values + base + row)
            value = value.to(tl.int64)
            for radix in range(RADICES):
                digit = (value >> (8 * radix)) & 255
                index = coordinate * RADICES * 256 + radix * 256 + digit
                tl.atomic_add(
                    weight_gradient + index * WIDTH + columns,
                    gradient,
                    mask=column_live,
                )
        row += row_step


class _CountedPositionEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        scale_ids,
        ordinals,
        address_row_base,
        weight,
        logical_row_count,
        workspace,
        radix_count,
    ):
        output = workspace.position_embeddings
        weight_gradient = workspace.position_weight_gradient
        width = weight.shape[1]
        block = min(256, triton.next_power_of_2(width))
        _position_embedding_forward_kernel[
            (
                _rvq_program_count(output.shape[0], 1),
                triton.cdiv(width, block),
            )
        ](
            scale_ids,
            ordinals,
            address_row_base,
            weight,
            logical_row_count,
            output,
            ROW_CAPACITY=output.shape[0],
            WIDTH=width,
            RADICES=radix_count,
            BLOCK=block,
        )
        ctx.save_for_backward(
            scale_ids,
            ordinals,
            address_row_base,
            logical_row_count,
            weight_gradient,
        )
        ctx.weight_shape = weight.shape
        ctx.radix_count = radix_count
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        (
            scale_ids,
            ordinals,
            address_row_base,
            logical_row_count,
            weight_gradient,
        ) = ctx.saved_tensors
        width = ctx.weight_shape[1]
        block = min(256, triton.next_power_of_2(width))
        weight_gradient = weight_gradient[: ctx.weight_shape[0]]
        weight_gradient.zero_()
        _position_embedding_backward_kernel[
            (
                _rvq_program_count(scale_ids.shape[0], 1),
                triton.cdiv(width, block),
            )
        ](
            scale_ids,
            ordinals,
            address_row_base,
            output_gradient,
            logical_row_count,
            weight_gradient,
            ROW_CAPACITY=scale_ids.shape[0],
            WIDTH=width,
            RADICES=ctx.radix_count,
            GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            BLOCK=block,
        )
        return None, None, None, weight_gradient, None, None, None


def counted_epsilon_ztc_field_position_embedding(
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    address_row_base: torch.Tensor,
    weight: torch.Tensor,
    logical_row_count: torch.Tensor,
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
    *,
    radix_count: int,
) -> torch.Tensor:
    """Embed exact scale/Morton pairs without reading the Kcap tail."""

    return _CountedPositionEmbedding.apply(
        scale_ids,
        ordinals,
        address_row_base,
        weight,
        logical_row_count,
        workspace,
        radix_count,
    )



__all__ = ["counted_epsilon_ztc_field_position_embedding"]
