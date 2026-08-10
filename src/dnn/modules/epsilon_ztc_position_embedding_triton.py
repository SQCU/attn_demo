"""Counted epsilon-ZTC scale/Morton position embedding."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["scale"])
def _position_embedding_forward_kernel(
    scale,
    ordinals,
    row_base,
    weight,
    logical_count,
    output,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    RADICES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= tl.minimum(tl.load(logical_count), ROWS):
        return
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    column_live = columns < WIDTH
    base = tl.load(row_base)
    ordinal = tl.load(ordinals + base + row).to(tl.int64)
    radices = tl.arange(0, RADICES)
    scale_value = scale.to(tl.int64)
    scale_digits = (scale_value >> (8 * radices)) & 255
    scale_indices = radices * 256 + scale_digits
    ordinal_digits = (ordinal >> (8 * radices)) & 255
    ordinal_indices = RADICES * 256 + radices * 256 + ordinal_digits
    scale_embeddings = tl.load(
        weight + scale_indices[:, None] * WIDTH + columns[None, :],
        mask=column_live[None, :],
        other=0.0,
    ).to(tl.float32)
    ordinal_embeddings = tl.load(
        weight + ordinal_indices[:, None] * WIDTH + columns[None, :],
        mask=column_live[None, :],
        other=0.0,
    ).to(tl.float32)
    accum = tl.sum(scale_embeddings + ordinal_embeddings, axis=0)
    tl.store(
        output + row * WIDTH + columns,
        accum * (2 * RADICES) ** -0.5,
        mask=column_live,
    )


@triton.jit(do_not_specialize=["scale"])
def _position_embedding_backward_kernel(
    scale,
    ordinals,
    row_base,
    gradient,
    logical_count,
    weight_gradient,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    RADICES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= tl.minimum(tl.load(logical_count), ROWS):
        return
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    column_live = columns < WIDTH
    base = tl.load(row_base)
    ordinal = tl.load(ordinals + base + row).to(tl.int64)
    row_gradient = tl.load(
        gradient + row * WIDTH + columns,
        mask=column_live,
        other=0.0,
    ).to(tl.float32) * (2 * RADICES) ** -0.5
    radices = tl.arange(0, RADICES)
    scale_value = scale.to(tl.int64)
    scale_digits = (scale_value >> (8 * radices)) & 255
    scale_indices = radices * 256 + scale_digits
    ordinal_digits = (ordinal >> (8 * radices)) & 255
    ordinal_indices = RADICES * 256 + radices * 256 + ordinal_digits
    gradient = row_gradient[None, :]
    live = column_live[None, :]
    tl.atomic_add(
        weight_gradient + scale_indices[:, None] * WIDTH + columns[None, :],
        gradient,
        mask=live,
    )
    tl.atomic_add(
        weight_gradient + ordinal_indices[:, None] * WIDTH + columns[None, :],
        gradient,
        mask=live,
    )


class _CountedPositionEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, scale, ordinals, row_base, weight, logical_count, radix_count
    ):
        rows = ordinals.shape[0]
        width = weight.shape[1]
        block = min(256, triton.next_power_of_2(width))
        output = torch.empty(rows, width, dtype=weight.dtype, device=weight.device)
        grid = (rows, triton.cdiv(width, block))
        _position_embedding_forward_kernel[grid](
            scale,
            ordinals,
            row_base,
            weight,
            logical_count,
            output,
            ROWS=rows,
            WIDTH=width,
            RADICES=radix_count,
            BLOCK=block,
        )
        ctx.save_for_backward(ordinals, row_base, logical_count)
        ctx.scale = scale
        ctx.weight_shape = weight.shape
        ctx.radix_count = radix_count
        return output

    @staticmethod
    def backward(ctx, gradient):
        ordinals, row_base, logical_count = ctx.saved_tensors
        rows = ordinals.shape[0]
        width = ctx.weight_shape[1]
        block = min(256, triton.next_power_of_2(width))
        weight_gradient = torch.zeros(
            ctx.weight_shape,
            dtype=gradient.dtype,
            device=gradient.device,
        )
        _position_embedding_backward_kernel[(
            rows,
            triton.cdiv(width, block),
        )](
            ctx.scale,
            ordinals,
            row_base,
            gradient.contiguous(),
            logical_count,
            weight_gradient,
            ROWS=rows,
            WIDTH=width,
            RADICES=ctx.radix_count,
            BLOCK=block,
        )
        return None, None, None, weight_gradient, None, None


def counted_epsilon_ztc_position_embedding(
    scale: int,
    ordinals: torch.Tensor,
    row_base: torch.Tensor,
    weight: torch.Tensor,
    logical_count: torch.Tensor,
    *,
    radix_count: int,
) -> torch.Tensor:
    """Embed only published route rows without materializing byte digits."""

    return _CountedPositionEmbedding.apply(
        scale,
        ordinals,
        row_base,
        weight,
        logical_count,
        radix_count,
    )


__all__ = ["counted_epsilon_ztc_position_embedding"]
