"""Counted sparse-route joins without intermediate match or validity masks."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl


@triton.jit
def _locate(
    query_key,
    query_ordinal,
    source_keys,
    source_ordinals,
    source_count,
    SOURCE_CAPACITY: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    lower = tl.zeros(query_key.shape, tl.int64)
    upper = source_count + tl.zeros(query_key.shape, tl.int64)
    for _ in range(SEARCH_STEPS):
        middle = (lower + upper) // 2
        probe_live = middle < upper
        bounded = tl.minimum(middle, SOURCE_CAPACITY - 1)
        key = tl.load(source_keys + bounded, mask=probe_live, other=0)
        ordinal = tl.load(source_ordinals + bounded, mask=probe_live, other=0)
        before = (key < query_key) | (
            (key == query_key) & (ordinal < query_ordinal)
        )
        lower = tl.where(probe_live & before, middle + 1, lower)
        upper = tl.where(probe_live & ~before, middle, upper)
    bounded = tl.minimum(lower, SOURCE_CAPACITY - 1)
    key = tl.load(source_keys + bounded, mask=lower < source_count, other=-1)
    ordinal = tl.load(
        source_ordinals + bounded, mask=lower < source_count, other=-1
    )
    present = (
        (lower < source_count)
        & (key == query_key)
        & (ordinal == query_ordinal)
    )
    return bounded, present


@triton.jit
def _locate_address(
    query_scale,
    query_document,
    query_ordinal,
    source_scales,
    source_documents,
    source_ordinals,
    source_count,
    SOURCE_CAPACITY: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    """Locate a tree address without materializing packed key tensors."""

    lower = tl.zeros(query_document.shape, tl.int64)
    upper = source_count + tl.zeros(query_document.shape, tl.int64)
    for _ in range(SEARCH_STEPS):
        middle = (lower + upper) // 2
        probe_live = middle < upper
        bounded = tl.minimum(middle, SOURCE_CAPACITY - 1)
        scale = tl.load(source_scales + bounded, mask=probe_live, other=0)
        document = tl.load(
            source_documents + bounded, mask=probe_live, other=0
        )
        ordinal = tl.load(source_ordinals + bounded, mask=probe_live, other=0)
        before = (scale < query_scale) | (
            (scale == query_scale)
            & (
                (document < query_document)
                | (
                    (document == query_document)
                    & (ordinal < query_ordinal)
                )
            )
        )
        lower = tl.where(probe_live & before, middle + 1, lower)
        upper = tl.where(probe_live & ~before, middle, upper)
    bounded = tl.minimum(lower, SOURCE_CAPACITY - 1)
    scale = tl.load(source_scales + bounded, mask=lower < source_count, other=-1)
    document = tl.load(
        source_documents + bounded, mask=lower < source_count, other=-1
    )
    ordinal = tl.load(
        source_ordinals + bounded, mask=lower < source_count, other=-1
    )
    present = (
        (lower < source_count)
        & (scale == query_scale)
        & (document == query_document)
        & (ordinal == query_ordinal)
    )
    return bounded, present


@triton.jit
def _latent_join_kernel(
    query_documents,
    query_scales,
    query_ordinals,
    logical_query_count,
    source_documents,
    source_scales,
    source_ordinals,
    logical_source_count,
    source_to_sequence,
    source_latents,
    output,
    SOURCE_INDEX_BASE: tl.constexpr,
    QUERY_CAPACITY: tl.constexpr,
    SOURCE_CAPACITY: tl.constexpr,
    LATENT_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    row_live = row < tl.load(logical_query_count)
    query_document = tl.load(query_documents + row, mask=row_live, other=0)
    query_scale = tl.load(query_scales + row, mask=row_live, other=0)
    query_ordinal = tl.load(query_ordinals + row, mask=row_live, other=0)
    source_count = tl.minimum(
        tl.load(logical_source_count), SOURCE_CAPACITY
    )
    source, present = _locate_address(
        query_scale,
        query_document,
        query_ordinal,
        source_scales,
        source_documents,
        source_ordinals,
        source_count,
        SOURCE_CAPACITY,
        SEARCH_STEPS,
    )
    sequence = (
        tl.load(source_to_sequence + source, mask=row_live & present, other=0)
        - SOURCE_INDEX_BASE
    )
    present &= (sequence >= 0) & (sequence < LATENT_CAPACITY)
    value = tl.load(
        source_latents + sequence * WIDTH + columns,
        mask=row_live & present & (columns < WIDTH),
        other=0.0,
    )
    tl.store(
        output + row * WIDTH + columns,
        value,
        mask=row_live & (columns < WIDTH),
    )


@triton.jit
def _latent_join_backward_kernel(
    query_documents,
    query_scales,
    query_ordinals,
    logical_query_count,
    source_documents,
    source_scales,
    source_ordinals,
    logical_source_count,
    source_to_sequence,
    output_gradient,
    source_gradient,
    SOURCE_INDEX_BASE: tl.constexpr,
    QUERY_CAPACITY: tl.constexpr,
    SOURCE_CAPACITY: tl.constexpr,
    LATENT_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    row_live = row < tl.load(logical_query_count)
    query_document = tl.load(query_documents + row, mask=row_live, other=0)
    query_scale = tl.load(query_scales + row, mask=row_live, other=0)
    query_ordinal = tl.load(query_ordinals + row, mask=row_live, other=0)
    source_count = tl.minimum(
        tl.load(logical_source_count), SOURCE_CAPACITY
    )
    source, present = _locate_address(
        query_scale,
        query_document,
        query_ordinal,
        source_scales,
        source_documents,
        source_ordinals,
        source_count,
        SOURCE_CAPACITY,
        SEARCH_STEPS,
    )
    sequence = (
        tl.load(source_to_sequence + source, mask=row_live & present, other=0)
        - SOURCE_INDEX_BASE
    )
    present &= (sequence >= 0) & (sequence < LATENT_CAPACITY)
    gradient = tl.load(
        output_gradient + row * WIDTH + columns,
        mask=row_live & present & (columns < WIDTH),
        other=0.0,
    )
    # Sparse tree addresses are unique, so the join is injective and needs no
    # atomic accumulation or coefficient-capacity match mask.
    tl.store(
        source_gradient + sequence * WIDTH + columns,
        gradient,
        mask=row_live & present & (columns < WIDTH),
    )


class _SparseRouteLatentJoin(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query_documents: torch.Tensor,
        query_scales: torch.Tensor,
        query_ordinals: torch.Tensor,
        logical_query_count: torch.Tensor,
        source_documents: torch.Tensor,
        source_scales: torch.Tensor,
        source_ordinals: torch.Tensor,
        logical_source_count: torch.Tensor,
        source_to_sequence: torch.Tensor,
        source_latents: torch.Tensor,
        source_index_base: int,
    ) -> torch.Tensor:
        output = torch.empty(
            query_ordinals.shape[0],
            source_latents.shape[1],
            dtype=source_latents.dtype,
            device=source_latents.device,
        )
        block = triton.next_power_of_2(source_latents.shape[1])
        search_steps = max(1, source_ordinals.shape[0].bit_length())
        _latent_join_kernel[(query_ordinals.shape[0],)](
            query_documents,
            query_scales,
            query_ordinals,
            logical_query_count,
            source_documents,
            source_scales,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
            source_latents,
            output,
            SOURCE_INDEX_BASE=source_index_base,
            QUERY_CAPACITY=query_ordinals.shape[0],
            SOURCE_CAPACITY=source_ordinals.shape[0],
            LATENT_CAPACITY=source_latents.shape[0],
            WIDTH=source_latents.shape[1],
            SEARCH_STEPS=search_steps,
            BLOCK=block,
        )
        ctx.save_for_backward(
            query_documents,
            query_scales,
            query_ordinals,
            logical_query_count,
            source_documents,
            source_scales,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
        )
        ctx.source_latent_shape = source_latents.shape
        ctx.source_index_base = source_index_base
        return output

    @staticmethod
    def backward(ctx, output_gradient: torch.Tensor):
        (
            query_documents,
            query_scales,
            query_ordinals,
            logical_query_count,
            source_documents,
            source_scales,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
        ) = ctx.saved_tensors
        source_gradient = output_gradient.new_empty(ctx.source_latent_shape)
        column_block = min(
            64, triton.next_power_of_2(ctx.source_latent_shape[1])
        )
        _zero_counted_rows_kernel[(
            triton.cdiv(ctx.source_latent_shape[0], 16),
            triton.cdiv(ctx.source_latent_shape[1], column_block),
        )](
            source_gradient,
            logical_source_count,
            ROW_CAPACITY=ctx.source_latent_shape[0],
            WIDTH=ctx.source_latent_shape[1],
            BLOCK_ROWS=16,
            BLOCK_COLUMNS=column_block,
        )
        block = triton.next_power_of_2(output_gradient.shape[1])
        search_steps = max(1, source_ordinals.shape[0].bit_length())
        _latent_join_backward_kernel[(query_ordinals.shape[0],)](
            query_documents,
            query_scales,
            query_ordinals,
            logical_query_count,
            source_documents,
            source_scales,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
            output_gradient,
            source_gradient,
            SOURCE_INDEX_BASE=ctx.source_index_base,
            QUERY_CAPACITY=query_ordinals.shape[0],
            SOURCE_CAPACITY=source_ordinals.shape[0],
            LATENT_CAPACITY=source_gradient.shape[0],
            WIDTH=source_gradient.shape[1],
            SEARCH_STEPS=search_steps,
            BLOCK=block,
        )
        return (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            source_gradient,
            None,
        )


def sparse_route_latent_join(
    *,
    query_documents: torch.Tensor,
    query_scales: torch.Tensor,
    query_ordinals: torch.Tensor,
    logical_query_count: torch.Tensor,
    source_documents: torch.Tensor,
    source_scales: torch.Tensor,
    source_ordinals: torch.Tensor,
    logical_source_count: torch.Tensor,
    source_to_sequence: torch.Tensor,
    source_latents: torch.Tensor,
    source_index_base: int,
) -> torch.Tensor:
    """Gather A latents at B addresses; absent A rows are the exact zero."""

    return _SparseRouteLatentJoin.apply(
        query_documents,
        query_scales,
        query_ordinals,
        logical_query_count,
        source_documents,
        source_scales,
        source_ordinals,
        logical_source_count,
        source_to_sequence,
        source_latents,
        source_index_base,
    )


@triton.jit
def _select_join_kernel(
    query_keys,
    query_ordinals,
    logical_query_count,
    source_keys,
    source_ordinals,
    logical_source_count,
    source_to_sequence,
    query_values,
    source_values,
    output,
    SOURCE_INDEX_BASE: tl.constexpr,
    QUERY_CAPACITY: tl.constexpr,
    SOURCE_CAPACITY: tl.constexpr,
    SOURCE_VALUE_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    row_live = row < tl.load(logical_query_count)
    query_key = tl.load(query_keys + row, mask=row_live, other=0)
    query_ordinal = tl.load(query_ordinals + row, mask=row_live, other=0)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    source, present = _locate(
        query_key,
        query_ordinal,
        source_keys,
        source_ordinals,
        source_count,
        SOURCE_CAPACITY,
        SEARCH_STEPS,
    )
    sequence = (
        tl.load(source_to_sequence + source, mask=row_live & present, other=0)
        - SOURCE_INDEX_BASE
    )
    present &= (sequence >= 0) & (sequence < SOURCE_VALUE_CAPACITY)
    query_value = tl.load(
        query_values + row * WIDTH + columns,
        mask=row_live & (columns < WIDTH),
        other=0.0,
    )
    source_value = tl.load(
        source_values + sequence * WIDTH + columns,
        mask=row_live & present & (columns < WIDTH),
        other=0.0,
    )
    tl.store(
        output + row * WIDTH + columns,
        tl.where(present, source_value, query_value),
        mask=(row < QUERY_CAPACITY) & (columns < WIDTH),
    )


@triton.jit
def _select_join_backward_kernel(
    query_keys,
    query_ordinals,
    logical_query_count,
    source_keys,
    source_ordinals,
    logical_source_count,
    source_to_sequence,
    output_gradient,
    query_gradient,
    source_gradient,
    SOURCE_INDEX_BASE: tl.constexpr,
    QUERY_CAPACITY: tl.constexpr,
    SOURCE_CAPACITY: tl.constexpr,
    SOURCE_VALUE_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    row_live = row < tl.load(logical_query_count)
    query_key = tl.load(query_keys + row, mask=row_live, other=0)
    query_ordinal = tl.load(query_ordinals + row, mask=row_live, other=0)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    source, present = _locate(
        query_key,
        query_ordinal,
        source_keys,
        source_ordinals,
        source_count,
        SOURCE_CAPACITY,
        SEARCH_STEPS,
    )
    sequence = (
        tl.load(source_to_sequence + source, mask=row_live & present, other=0)
        - SOURCE_INDEX_BASE
    )
    present &= (sequence >= 0) & (sequence < SOURCE_VALUE_CAPACITY)
    gradient = tl.load(
        output_gradient + row * WIDTH + columns,
        mask=row_live & (columns < WIDTH),
        other=0.0,
    )
    tl.store(
        query_gradient + row * WIDTH + columns,
        tl.where(row_live & ~present, gradient, 0.0),
        mask=(row < QUERY_CAPACITY) & (columns < WIDTH),
    )
    tl.store(
        source_gradient + sequence * WIDTH + columns,
        gradient,
        mask=row_live & present & (columns < WIDTH),
    )


class _SparseRouteSelectJoin(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query_keys,
        query_ordinals,
        logical_query_count,
        source_keys,
        source_ordinals,
        logical_source_count,
        source_to_sequence,
        query_values,
        source_values,
        source_index_base,
    ):
        output = torch.empty_like(query_values)
        block = triton.next_power_of_2(query_values.shape[1])
        _select_join_kernel[(query_keys.shape[0],)](
            query_keys,
            query_ordinals,
            logical_query_count,
            source_keys,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
            query_values,
            source_values,
            output,
            SOURCE_INDEX_BASE=source_index_base,
            QUERY_CAPACITY=query_keys.shape[0],
            SOURCE_CAPACITY=source_keys.shape[0],
            SOURCE_VALUE_CAPACITY=source_values.shape[0],
            WIDTH=query_values.shape[1],
            SEARCH_STEPS=max(1, source_keys.shape[0].bit_length()),
            BLOCK=block,
        )
        ctx.save_for_backward(
            query_keys,
            query_ordinals,
            logical_query_count,
            source_keys,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
        )
        ctx.query_shape = query_values.shape
        ctx.source_shape = source_values.shape
        ctx.source_index_base = source_index_base
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        operands = ctx.saved_tensors
        query_gradient = output_gradient.new_empty(ctx.query_shape)
        source_gradient = output_gradient.new_zeros(ctx.source_shape)
        _select_join_backward_kernel[(ctx.query_shape[0],)](
            *operands,
            output_gradient.contiguous(),
            query_gradient,
            source_gradient,
            SOURCE_INDEX_BASE=ctx.source_index_base,
            QUERY_CAPACITY=ctx.query_shape[0],
            SOURCE_CAPACITY=operands[3].shape[0],
            SOURCE_VALUE_CAPACITY=ctx.source_shape[0],
            WIDTH=ctx.query_shape[1],
            SEARCH_STEPS=max(1, operands[3].shape[0].bit_length()),
            BLOCK=triton.next_power_of_2(ctx.query_shape[1]),
        )
        return (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            query_gradient,
            source_gradient,
            None,
        )


def sparse_route_select_join(
    *,
    query_keys: torch.Tensor,
    query_ordinals: torch.Tensor,
    logical_query_count: torch.Tensor,
    source_keys: torch.Tensor,
    source_ordinals: torch.Tensor,
    logical_source_count: torch.Tensor,
    source_to_sequence: torch.Tensor,
    query_values: torch.Tensor,
    source_values: torch.Tensor,
    source_index_base: int,
) -> torch.Tensor:
    """Select source rows when present and query rows otherwise, with gradient."""

    return _SparseRouteSelectJoin.apply(
        query_keys,
        query_ordinals,
        logical_query_count,
        source_keys,
        source_ordinals,
        logical_source_count,
        source_to_sequence,
        query_values,
        source_values,
        source_index_base,
    )


@triton.jit
def _address_select_join_kernel(
    query_scale,
    query_documents,
    query_ordinals,
    query_row_base,
    logical_query_count,
    source_scales,
    source_documents,
    source_ordinals,
    logical_source_count,
    source_to_sequence,
    query_values,
    source_values,
    output,
    SOURCE_INDEX_BASE: tl.constexpr,
    QUERY_CAPACITY: tl.constexpr,
    SOURCE_CAPACITY: tl.constexpr,
    SOURCE_VALUE_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    row_live = row < tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    base = tl.load(query_row_base)
    document = tl.load(query_documents + base + row, mask=row_live, other=0)
    ordinal = tl.load(query_ordinals + base + row, mask=row_live, other=0)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    source, present = _locate_address(
        query_scale,
        document,
        ordinal,
        source_scales,
        source_documents,
        source_ordinals,
        source_count,
        SOURCE_CAPACITY,
        SEARCH_STEPS,
    )
    sequence = (
        tl.load(source_to_sequence + source, mask=row_live & present, other=0)
        - SOURCE_INDEX_BASE
    )
    present &= (sequence >= 0) & (sequence < SOURCE_VALUE_CAPACITY)
    query_value = tl.load(
        query_values + row * WIDTH + columns,
        mask=row_live & (columns < WIDTH),
        other=0.0,
    )
    source_value = tl.load(
        source_values + sequence * WIDTH + columns,
        mask=row_live & present & (columns < WIDTH),
        other=0.0,
    )
    tl.store(
        output + row * WIDTH + columns,
        tl.where(present, source_value, query_value),
        mask=row_live & (columns < WIDTH),
    )


@triton.jit
def _zero_counted_rows_kernel(
    values,
    logical_count,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    columns = (
        tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    )
    live = rows < tl.minimum(tl.load(logical_count), ROW_CAPACITY)
    tl.store(
        values + rows[:, None] * WIDTH + columns[None, :],
        0.0,
        mask=live[:, None] & (columns[None, :] < WIDTH),
    )


@triton.jit
def _address_select_join_backward_kernel(
    query_scale,
    query_documents,
    query_ordinals,
    query_row_base,
    logical_query_count,
    source_scales,
    source_documents,
    source_ordinals,
    logical_source_count,
    source_to_sequence,
    output_gradient,
    query_gradient,
    source_gradient,
    SOURCE_INDEX_BASE: tl.constexpr,
    QUERY_CAPACITY: tl.constexpr,
    SOURCE_CAPACITY: tl.constexpr,
    SOURCE_VALUE_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    row_live = row < tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    base = tl.load(query_row_base)
    document = tl.load(query_documents + base + row, mask=row_live, other=0)
    ordinal = tl.load(query_ordinals + base + row, mask=row_live, other=0)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    source, present = _locate_address(
        query_scale,
        document,
        ordinal,
        source_scales,
        source_documents,
        source_ordinals,
        source_count,
        SOURCE_CAPACITY,
        SEARCH_STEPS,
    )
    sequence = (
        tl.load(source_to_sequence + source, mask=row_live & present, other=0)
        - SOURCE_INDEX_BASE
    )
    present &= (sequence >= 0) & (sequence < SOURCE_VALUE_CAPACITY)
    gradient = tl.load(
        output_gradient + row * WIDTH + columns,
        mask=row_live & (columns < WIDTH),
        other=0.0,
    )
    tl.store(
        query_gradient + row * WIDTH + columns,
        tl.where(present, 0.0, gradient),
        mask=row_live & (columns < WIDTH),
    )
    tl.store(
        source_gradient + sequence * WIDTH + columns,
        gradient,
        mask=row_live & present & (columns < WIDTH),
    )


class _SparseRouteAddressSelectJoin(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query_scale,
        query_documents,
        query_ordinals,
        query_row_base,
        logical_query_count,
        source_scales,
        source_documents,
        source_ordinals,
        logical_source_count,
        source_to_sequence,
        query_values,
        source_values,
        source_index_base,
    ):
        output = torch.empty_like(query_values)
        block = triton.next_power_of_2(query_values.shape[1])
        _address_select_join_kernel[(query_values.shape[0],)](
            query_scale,
            query_documents,
            query_ordinals,
            query_row_base,
            logical_query_count,
            source_scales,
            source_documents,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
            query_values,
            source_values,
            output,
            SOURCE_INDEX_BASE=source_index_base,
            QUERY_CAPACITY=query_values.shape[0],
            SOURCE_CAPACITY=source_ordinals.shape[0],
            SOURCE_VALUE_CAPACITY=source_values.shape[0],
            WIDTH=query_values.shape[1],
            SEARCH_STEPS=max(1, source_ordinals.shape[0].bit_length()),
            BLOCK=block,
        )
        ctx.save_for_backward(
            query_documents,
            query_ordinals,
            query_row_base,
            logical_query_count,
            source_scales,
            source_documents,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
        )
        ctx.query_scale = query_scale
        ctx.query_shape = query_values.shape
        ctx.source_shape = source_values.shape
        ctx.source_index_base = source_index_base
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        (
            query_documents,
            query_ordinals,
            query_row_base,
            logical_query_count,
            source_scales,
            source_documents,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
        ) = ctx.saved_tensors
        source_gradient = output_gradient.new_empty(ctx.source_shape)
        column_block = min(64, triton.next_power_of_2(ctx.source_shape[1]))
        _zero_counted_rows_kernel[(
            triton.cdiv(ctx.source_shape[0], 16),
            triton.cdiv(ctx.source_shape[1], column_block),
        )](
            source_gradient,
            logical_source_count,
            ROW_CAPACITY=ctx.source_shape[0],
            WIDTH=ctx.source_shape[1],
            BLOCK_ROWS=16,
            BLOCK_COLUMNS=column_block,
        )
        query_gradient = output_gradient.new_empty(ctx.query_shape)
        _address_select_join_backward_kernel[(ctx.query_shape[0],)](
            ctx.query_scale,
            query_documents,
            query_ordinals,
            query_row_base,
            logical_query_count,
            source_scales,
            source_documents,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
            output_gradient.contiguous(),
            query_gradient,
            source_gradient,
            SOURCE_INDEX_BASE=ctx.source_index_base,
            QUERY_CAPACITY=ctx.query_shape[0],
            SOURCE_CAPACITY=source_ordinals.shape[0],
            SOURCE_VALUE_CAPACITY=ctx.source_shape[0],
            WIDTH=ctx.query_shape[1],
            SEARCH_STEPS=max(1, source_ordinals.shape[0].bit_length()),
            BLOCK=triton.next_power_of_2(ctx.query_shape[1]),
        )
        return (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            query_gradient,
            source_gradient,
            None,
        )


def sparse_route_address_select_join(
    *,
    query_scale: int,
    query_documents: torch.Tensor,
    query_ordinals: torch.Tensor,
    query_row_base: torch.Tensor,
    logical_query_count: torch.Tensor,
    source_scales: torch.Tensor,
    source_documents: torch.Tensor,
    source_ordinals: torch.Tensor,
    logical_source_count: torch.Tensor,
    source_to_sequence: torch.Tensor,
    query_values: torch.Tensor,
    source_values: torch.Tensor,
    source_index_base: int,
) -> torch.Tensor:
    """Straight-through join on component tree addresses, without key arenas."""

    return _SparseRouteAddressSelectJoin.apply(
        query_scale,
        query_documents,
        query_ordinals,
        query_row_base,
        logical_query_count,
        source_scales,
        source_documents,
        source_ordinals,
        logical_source_count,
        source_to_sequence,
        query_values,
        source_values,
        source_index_base,
    )


class SparseRouteTargetJoin(NamedTuple):
    values: torch.Tensor
    valid_counts: torch.Tensor
    input_scales: torch.Tensor
    present: torch.Tensor
    selected_count: torch.Tensor


@triton.jit
def _target_join_kernel(
    query_documents,
    query_scales,
    query_ordinals,
    logical_query_count,
    source_documents,
    source_scales,
    source_ordinals,
    logical_source_count,
    source_values,
    source_valid_counts,
    layout_geometry,
    document_scale_input_scales,
    output_values,
    output_valid_counts,
    output_input_scales,
    output_present,
    selected_count,
    SCALE_COUNT: tl.constexpr,
    QUERY_CAPACITY: tl.constexpr,
    SOURCE_CAPACITY: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    row_live = row < tl.load(logical_query_count)
    document = tl.load(query_documents + row, mask=row_live, other=0)
    scale = tl.load(query_scales + row, mask=row_live, other=0)
    ordinal = tl.load(query_ordinals + row, mask=row_live, other=0)
    source_count = tl.minimum(
        tl.load(logical_source_count), SOURCE_CAPACITY
    )
    source, present = _locate_address(
        scale,
        document,
        ordinal,
        source_scales,
        source_documents,
        source_ordinals,
        source_count,
        SOURCE_CAPACITY,
        SEARCH_STEPS,
    )
    geometry = layout_geometry + document * 5
    height = tl.load(geometry, mask=row_live, other=0)
    width = tl.load(geometry + 1, mask=row_live, other=0)
    level = tl.load(geometry + 2, mask=row_live, other=0)
    cells_per_brick = tl.load(geometry + 3, mask=row_live, other=0)
    channels = tl.load(geometry + 4, mask=row_live, other=0)
    exponent = tl.where(scale == 0, level, level - scale + 1)
    divisor = 1 << tl.maximum(exponent, 0)
    cells = ((height + divisor - 1) // divisor) * (
        (width + divisor - 1) // divisor
    )
    valid_cells = tl.minimum(
        tl.maximum(cells - ordinal * cells_per_brick, 0), cells_per_brick
    )
    absent_source_valid = (
        valid_cells * channels * tl.where(scale == 0, 1, 3)
    )
    source_valid = tl.load(
        source_valid_counts + source, mask=row_live & present, other=0
    )
    valid = tl.where(present, source_valid, absent_source_valid)
    value = tl.load(
        source_values + source * ROW_WIDTH + columns,
        mask=row_live & present & (columns < source_valid),
        other=0.0,
    )
    tl.store(
        output_values + row * ROW_WIDTH + columns,
        value,
        mask=row_live & (columns < ROW_WIDTH),
    )
    tl.store(output_valid_counts + row, valid, mask=row_live)
    tl.store(output_present + row, present, mask=row_live)
    input_scale = tl.load(
        document_scale_input_scales + document * SCALE_COUNT + scale,
        mask=row_live,
        other=1.0,
    )
    tl.store(output_input_scales + row, input_scale, mask=row_live)
    tl.atomic_add(selected_count, 1, mask=row_live & present)


def sparse_route_target_join(
    *,
    query_documents: torch.Tensor,
    query_scales: torch.Tensor,
    query_ordinals: torch.Tensor,
    logical_query_count: torch.Tensor,
    source_documents: torch.Tensor,
    source_scales: torch.Tensor,
    source_ordinals: torch.Tensor,
    logical_source_count: torch.Tensor,
    source_values: torch.Tensor,
    source_valid_counts: torch.Tensor,
    layout_geometry: torch.Tensor,
    document_scale_input_scales: torch.Tensor,
) -> SparseRouteTargetJoin:
    """Join B rows to GT and derive absent-row geometry in one counted pass."""

    query_capacity = query_ordinals.shape[0]
    values = torch.empty(
        query_capacity,
        source_values.shape[1],
        dtype=source_values.dtype,
        device=source_values.device,
    )
    valid_counts = torch.empty(
        query_capacity, dtype=torch.int32, device=query_ordinals.device
    )
    input_scales = torch.empty(
        query_capacity,
        1,
        dtype=document_scale_input_scales.dtype,
        device=query_ordinals.device,
    )
    present = torch.empty(
        query_capacity, dtype=torch.bool, device=query_ordinals.device
    )
    selected_count = torch.zeros(
        (), dtype=torch.int64, device=query_ordinals.device
    )
    block = triton.next_power_of_2(source_values.shape[1])
    _target_join_kernel[(query_capacity,)](
        query_documents,
        query_scales,
        query_ordinals,
        logical_query_count,
        source_documents,
        source_scales,
        source_ordinals,
        logical_source_count,
        source_values,
        source_valid_counts,
        layout_geometry,
        document_scale_input_scales,
        values,
        valid_counts,
        input_scales,
        present,
        selected_count,
        SCALE_COUNT=document_scale_input_scales.shape[1],
        QUERY_CAPACITY=query_capacity,
        SOURCE_CAPACITY=source_ordinals.shape[0],
        ROW_WIDTH=source_values.shape[1],
        SEARCH_STEPS=max(1, source_ordinals.shape[0].bit_length()),
        BLOCK=block,
    )
    return SparseRouteTargetJoin(
        values=values,
        valid_counts=valid_counts,
        input_scales=input_scales,
        present=present,
        selected_count=selected_count,
    )


__all__ = [
    "SparseRouteTargetJoin",
    "sparse_route_address_select_join",
    "sparse_route_latent_join",
    "sparse_route_select_join",
    "sparse_route_target_join",
]
