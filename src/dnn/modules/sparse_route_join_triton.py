"""Bounded counted sparse-route joins with caller-owned workspaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import triton
import triton.language as tl


_JOIN_MAX_PROGRAMS = 128


def _row_program_count(row_capacity: int) -> int:
    return max(1, min(_JOIN_MAX_PROGRAMS, row_capacity))


@dataclass(slots=True)
class SparseRouteAddressSelectJoinWorkspace:
    """One live differentiable address-select join arena.

    A location, A precision, B location, and B precision joins coexist until
    backward, so callers must give each invocation a distinct workspace.
    """

    query_capacity: int
    source_capacity: int
    width: int
    output: torch.Tensor
    query_gradient: torch.Tensor
    source_gradient: torch.Tensor


@dataclass(slots=True)
class SparseRouteLatentJoinWorkspace:
    """One live differentiable A-to-B latent join arena."""

    query_capacity: int
    source_capacity: int
    width: int
    output: torch.Tensor
    source_gradient: torch.Tensor


@dataclass(slots=True)
class SparseRouteTargetJoinWorkspace:
    """One live differentiable GT-to-route target join arena."""

    query_capacity: int
    value_width: int
    document_capacity: int
    scale_count: int
    values: torch.Tensor
    valid_counts: torch.Tensor
    input_scales: torch.Tensor
    present: torch.Tensor
    selected_count: torch.Tensor
    document_scale_gradient: torch.Tensor


@dataclass(slots=True)
class SparseRouteJoinWorkspace:
    """Caller-owned arenas for the three joins in one A/B model call."""

    a_target_join: SparseRouteTargetJoinWorkspace
    b_target_join: SparseRouteTargetJoinWorkspace
    a_to_b_latent_join: SparseRouteLatentJoinWorkspace


def allocate_sparse_route_address_select_join_workspace(
    reference: torch.Tensor,
    *,
    query_capacity: int,
    source_capacity: int,
    width: int,
    dtype: torch.dtype,
) -> SparseRouteAddressSelectJoinWorkspace:
    """Allocate one stable address-select arena outside model forward."""

    device = reference.device
    return SparseRouteAddressSelectJoinWorkspace(
        query_capacity=query_capacity,
        source_capacity=source_capacity,
        width=width,
        output=torch.empty(
            query_capacity, width, dtype=dtype, device=device
        ),
        query_gradient=torch.empty(
            query_capacity, width, dtype=dtype, device=device
        ),
        source_gradient=torch.empty(
            source_capacity, width, dtype=dtype, device=device
        ),
    )


def allocate_sparse_route_latent_join_workspace(
    reference: torch.Tensor,
    *,
    query_capacity: int,
    source_capacity: int,
    width: int,
    dtype: torch.dtype,
) -> SparseRouteLatentJoinWorkspace:
    """Allocate one stable latent-join arena outside model forward."""

    device = reference.device
    return SparseRouteLatentJoinWorkspace(
        query_capacity=query_capacity,
        source_capacity=source_capacity,
        width=width,
        output=torch.empty(
            query_capacity, width, dtype=dtype, device=device
        ),
        source_gradient=torch.empty(
            source_capacity, width, dtype=dtype, device=device
        ),
    )


def allocate_sparse_route_target_join_workspace(
    reference: torch.Tensor,
    *,
    query_capacity: int,
    value_width: int,
    document_capacity: int,
    scale_count: int,
    value_dtype: torch.dtype,
    scale_dtype: torch.dtype,
) -> SparseRouteTargetJoinWorkspace:
    """Allocate one stable target-join arena outside model forward."""

    device = reference.device
    return SparseRouteTargetJoinWorkspace(
        query_capacity=query_capacity,
        value_width=value_width,
        document_capacity=document_capacity,
        scale_count=scale_count,
        values=torch.empty(
            query_capacity, value_width, dtype=value_dtype, device=device
        ),
        valid_counts=torch.empty(
            query_capacity, dtype=torch.int32, device=device
        ),
        input_scales=torch.empty(
            query_capacity, 1, dtype=scale_dtype, device=device
        ),
        present=torch.empty(query_capacity, dtype=torch.bool, device=device),
        selected_count=torch.empty((), dtype=torch.int64, device=device),
        document_scale_gradient=torch.empty(
            document_capacity,
            scale_count,
            dtype=scale_dtype,
            device=device,
        ),
    )


def allocate_sparse_route_join_workspace(
    reference: torch.Tensor,
    *,
    query_capacity: int,
    source_capacity: int,
    value_width: int,
    latent_width: int,
    document_capacity: int,
    scale_count: int,
    value_dtype: torch.dtype,
    latent_dtype: torch.dtype,
    scale_dtype: torch.dtype,
) -> SparseRouteJoinWorkspace:
    """Allocate the two GT joins and one A-to-B join for a model call."""

    target_kwargs = dict(
        query_capacity=query_capacity,
        value_width=value_width,
        document_capacity=document_capacity,
        scale_count=scale_count,
        value_dtype=value_dtype,
        scale_dtype=scale_dtype,
    )
    return SparseRouteJoinWorkspace(
        a_target_join=allocate_sparse_route_target_join_workspace(
            reference, **target_kwargs
        ),
        b_target_join=allocate_sparse_route_target_join_workspace(
            reference, **target_kwargs
        ),
        a_to_b_latent_join=allocate_sparse_route_latent_join_workspace(
            reference,
            query_capacity=query_capacity,
            source_capacity=source_capacity,
            width=latent_width,
            dtype=latent_dtype,
        ),
    )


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
def _zero_counted_rows_kernel(
    values,
    logical_count,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    count = tl.minimum(tl.load(logical_count), ROW_CAPACITY)
    while row < count:
        tl.store(
            values + row * WIDTH + columns,
            0.0,
            mask=columns < WIDTH,
        )
        row += ROW_PROGRAMS


@triton.jit
def _zero_matrix_kernel(
    values,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    while row < ROWS:
        tl.store(
            values + row * WIDTH + columns,
            0.0,
            mask=columns < WIDTH,
        )
        row += ROW_PROGRAMS


@triton.jit
def _zero_scalar_kernel(value):
    tl.store(value, 0)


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
    ROW_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    count = tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    while row < count:
        query_document = tl.load(query_documents + row)
        query_scale = tl.load(query_scales + row)
        query_ordinal = tl.load(query_ordinals + row)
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
            tl.load(source_to_sequence + source, mask=present, other=0)
            - SOURCE_INDEX_BASE
        )
        present &= (sequence >= 0) & (sequence < LATENT_CAPACITY)
        value = tl.load(
            source_latents + sequence * WIDTH + columns,
            mask=present & (columns < WIDTH),
            other=0.0,
        )
        tl.store(
            output + row * WIDTH + columns,
            value,
            mask=columns < WIDTH,
        )
        row += ROW_PROGRAMS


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
    OUTPUT_GRADIENT_ROW_STRIDE: tl.constexpr,
    OUTPUT_GRADIENT_COLUMN_STRIDE: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    count = tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    while row < count:
        query_document = tl.load(query_documents + row)
        query_scale = tl.load(query_scales + row)
        query_ordinal = tl.load(query_ordinals + row)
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
            tl.load(source_to_sequence + source, mask=present, other=0)
            - SOURCE_INDEX_BASE
        )
        present &= (sequence >= 0) & (sequence < LATENT_CAPACITY)
        gradient = tl.load(
            output_gradient
            + row * OUTPUT_GRADIENT_ROW_STRIDE
            + columns * OUTPUT_GRADIENT_COLUMN_STRIDE,
            mask=present & (columns < WIDTH),
            other=0.0,
        )
        # Tree addresses are unique, so this is an injective scatter.
        tl.store(
            source_gradient + sequence * WIDTH + columns,
            gradient,
            mask=present & (columns < WIDTH),
        )
        row += ROW_PROGRAMS


class _SparseRouteLatentJoin(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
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
        output,
        workspace,
    ):
        if workspace.query_capacity != query_ordinals.shape[0]:
            raise ValueError("latent join query capacity does not match")
        if workspace.source_capacity != source_latents.shape[0]:
            raise ValueError("latent join source capacity does not match")
        if workspace.width != source_latents.shape[1]:
            raise ValueError("latent join width does not match")
        if output.shape != (query_ordinals.shape[0], source_latents.shape[1]):
            raise ValueError("latent join output workspace has wrong geometry")
        if workspace.source_gradient.shape != source_latents.shape:
            raise ValueError("latent join gradient workspace has wrong geometry")
        row_programs = _row_program_count(query_ordinals.shape[0])
        _latent_join_kernel[(row_programs,)](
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
            SEARCH_STEPS=max(1, source_ordinals.shape[0].bit_length()),
            ROW_PROGRAMS=row_programs,
            BLOCK=triton.next_power_of_2(source_latents.shape[1]),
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
        ctx.source_index_base = source_index_base
        ctx.workspace = workspace
        ctx.mark_dirty(output)
        return output

    @staticmethod
    def backward(ctx, output_gradient):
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
        source_gradient = ctx.workspace.source_gradient
        source_programs = _row_program_count(source_gradient.shape[0])
        _zero_counted_rows_kernel[(source_programs,)](
            source_gradient,
            logical_source_count,
            ROW_CAPACITY=source_gradient.shape[0],
            WIDTH=source_gradient.shape[1],
            ROW_PROGRAMS=source_programs,
            BLOCK=triton.next_power_of_2(source_gradient.shape[1]),
        )
        row_programs = _row_program_count(query_ordinals.shape[0])
        _latent_join_backward_kernel[(row_programs,)](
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
            SEARCH_STEPS=max(1, source_ordinals.shape[0].bit_length()),
            OUTPUT_GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            OUTPUT_GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            ROW_PROGRAMS=row_programs,
            BLOCK=triton.next_power_of_2(source_gradient.shape[1]),
        )
        return (None,) * 9 + (source_gradient,) + (None,) * 3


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
    workspace: SparseRouteLatentJoinWorkspace,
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
        workspace.output,
        workspace,
    )


@triton.jit(do_not_specialize=["query_scale"])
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
    ROW_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    count = tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    base = tl.load(query_row_base)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    while row < count:
        document = tl.load(query_documents + base + row)
        ordinal = tl.load(query_ordinals + base + row)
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
            tl.load(source_to_sequence + source, mask=present, other=0)
            - SOURCE_INDEX_BASE
        )
        present &= (sequence >= 0) & (sequence < SOURCE_VALUE_CAPACITY)
        query_value = tl.load(
            query_values + row * WIDTH + columns,
            mask=columns < WIDTH,
            other=0.0,
        )
        source_value = tl.load(
            source_values + sequence * WIDTH + columns,
            mask=present & (columns < WIDTH),
            other=0.0,
        )
        tl.store(
            output + row * WIDTH + columns,
            tl.where(present, source_value, query_value),
            mask=columns < WIDTH,
        )
        row += ROW_PROGRAMS


@triton.jit(do_not_specialize=["query_scale"])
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
    OUTPUT_GRADIENT_ROW_STRIDE: tl.constexpr,
    OUTPUT_GRADIENT_COLUMN_STRIDE: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    count = tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    base = tl.load(query_row_base)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    while row < count:
        document = tl.load(query_documents + base + row)
        ordinal = tl.load(query_ordinals + base + row)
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
            tl.load(source_to_sequence + source, mask=present, other=0)
            - SOURCE_INDEX_BASE
        )
        present &= (sequence >= 0) & (sequence < SOURCE_VALUE_CAPACITY)
        gradient = tl.load(
            output_gradient
            + row * OUTPUT_GRADIENT_ROW_STRIDE
            + columns * OUTPUT_GRADIENT_COLUMN_STRIDE,
            mask=columns < WIDTH,
            other=0.0,
        )
        tl.store(
            query_gradient + row * WIDTH + columns,
            tl.where(present, 0.0, gradient),
            mask=columns < WIDTH,
        )
        tl.store(
            source_gradient + sequence * WIDTH + columns,
            gradient,
            mask=present & (columns < WIDTH),
        )
        row += ROW_PROGRAMS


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
        output,
        workspace,
    ):
        if workspace.query_capacity != query_values.shape[0]:
            raise ValueError("address join query capacity does not match")
        if workspace.source_capacity != source_values.shape[0]:
            raise ValueError("address join source capacity does not match")
        if workspace.width != query_values.shape[1]:
            raise ValueError("address join width does not match")
        if output.shape != query_values.shape:
            raise ValueError("address join output workspace has wrong geometry")
        if workspace.query_gradient.shape != query_values.shape:
            raise ValueError("address join query gradient has wrong geometry")
        if workspace.source_gradient.shape != source_values.shape:
            raise ValueError("address join source gradient has wrong geometry")
        row_programs = _row_program_count(query_values.shape[0])
        _address_select_join_kernel[(row_programs,)](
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
            ROW_PROGRAMS=row_programs,
            BLOCK=triton.next_power_of_2(query_values.shape[1]),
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
        ctx.source_index_base = source_index_base
        ctx.workspace = workspace
        ctx.mark_dirty(output)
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
        workspace = ctx.workspace
        source_programs = _row_program_count(workspace.source_gradient.shape[0])
        _zero_counted_rows_kernel[(source_programs,)](
            workspace.source_gradient,
            logical_source_count,
            ROW_CAPACITY=workspace.source_gradient.shape[0],
            WIDTH=workspace.source_gradient.shape[1],
            ROW_PROGRAMS=source_programs,
            BLOCK=triton.next_power_of_2(
                workspace.source_gradient.shape[1]
            ),
        )
        row_programs = _row_program_count(workspace.query_gradient.shape[0])
        _address_select_join_backward_kernel[(row_programs,)](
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
            output_gradient,
            workspace.query_gradient,
            workspace.source_gradient,
            SOURCE_INDEX_BASE=ctx.source_index_base,
            QUERY_CAPACITY=workspace.query_gradient.shape[0],
            SOURCE_CAPACITY=source_ordinals.shape[0],
            SOURCE_VALUE_CAPACITY=workspace.source_gradient.shape[0],
            WIDTH=workspace.query_gradient.shape[1],
            SEARCH_STEPS=max(1, source_ordinals.shape[0].bit_length()),
            OUTPUT_GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            OUTPUT_GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            ROW_PROGRAMS=row_programs,
            BLOCK=triton.next_power_of_2(
                workspace.query_gradient.shape[1]
            ),
        )
        return (
            (None,) * 10
            + (workspace.query_gradient, workspace.source_gradient)
            + (None,) * 3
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
    workspace: SparseRouteAddressSelectJoinWorkspace,
) -> torch.Tensor:
    """Straight-through join on component tree addresses, without masks."""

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
        workspace.output,
        workspace,
    )


class SparseRouteTargetJoin(NamedTuple):
    values: torch.Tensor
    valid_counts: torch.Tensor
    input_scales: torch.Tensor
    present: torch.Tensor
    selected_count: torch.Tensor


@triton.jit(do_not_specialize=["scale_count"])
def _target_join_kernel(
    scale_count,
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
    QUERY_CAPACITY: tl.constexpr,
    SOURCE_CAPACITY: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    count = tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    while row < count:
        document = tl.load(query_documents + row)
        scale = tl.load(query_scales + row)
        ordinal = tl.load(query_ordinals + row)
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
        height = tl.load(geometry)
        width = tl.load(geometry + 1)
        level = tl.load(geometry + 2)
        cells_per_brick = tl.load(geometry + 3)
        channels = tl.load(geometry + 4)
        exponent = tl.where(scale == 0, level, level - scale + 1)
        divisor = 1 << tl.maximum(exponent, 0)
        cells = ((height + divisor - 1) // divisor) * (
            (width + divisor - 1) // divisor
        )
        valid_cells = tl.minimum(
            tl.maximum(cells - ordinal * cells_per_brick, 0),
            cells_per_brick,
        )
        absent_source_valid = (
            valid_cells * channels * tl.where(scale == 0, 1, 3)
        )
        source_valid = tl.load(
            source_valid_counts + source, mask=present, other=0
        )
        valid = tl.where(present, source_valid, absent_source_valid)
        value = tl.load(
            source_values + source * ROW_WIDTH + columns,
            mask=present & (columns < source_valid) & (columns < ROW_WIDTH),
            other=0.0,
        )
        tl.store(
            output_values + row * ROW_WIDTH + columns,
            value,
            mask=columns < ROW_WIDTH,
        )
        tl.store(output_valid_counts + row, valid)
        tl.store(output_present + row, present)
        input_scale = tl.load(
            document_scale_input_scales + document * scale_count + scale
        )
        tl.store(output_input_scales + row, input_scale)
        tl.atomic_add(selected_count, 1, mask=present)
        row += ROW_PROGRAMS


@triton.jit(do_not_specialize=["scale_count"])
def _target_join_scale_backward_kernel(
    scale_count,
    query_documents,
    query_scales,
    logical_query_count,
    output_input_scale_gradient,
    document_scale_gradient,
    QUERY_CAPACITY: tl.constexpr,
    GRADIENT_ROW_STRIDE: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
):
    row = tl.program_id(0)
    count = tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    while row < count:
        document = tl.load(query_documents + row)
        scale = tl.load(query_scales + row)
        gradient = tl.load(output_input_scale_gradient + row * GRADIENT_ROW_STRIDE)
        tl.atomic_add(
            document_scale_gradient + document * scale_count + scale,
            gradient,
        )
        row += ROW_PROGRAMS


class _SparseRouteTargetJoin(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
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
        workspace,
    ):
        query_capacity = query_ordinals.shape[0]
        if workspace.query_capacity != query_capacity:
            raise ValueError("target join query capacity does not match")
        if workspace.value_width != source_values.shape[1]:
            raise ValueError("target join value width does not match")
        if (
            workspace.document_capacity
            != document_scale_input_scales.shape[0]
        ):
            raise ValueError("target join document capacity does not match")
        if workspace.scale_count != document_scale_input_scales.shape[1]:
            raise ValueError("target join scale count does not match")
        expected_values = (query_capacity, source_values.shape[1])
        if output_values.shape != expected_values:
            raise ValueError("target join value workspace has wrong geometry")
        if output_valid_counts.shape != (query_capacity,):
            raise ValueError("target join valid-count workspace is wrong")
        if output_input_scales.shape != (query_capacity, 1):
            raise ValueError("target join input-scale workspace is wrong")
        if output_present.shape != (query_capacity,):
            raise ValueError("target join presence workspace is wrong")
        if (
            workspace.document_scale_gradient.shape
            != document_scale_input_scales.shape
        ):
            raise ValueError("target join scale-gradient workspace is wrong")
        _zero_scalar_kernel[(1,)](selected_count)
        row_programs = _row_program_count(query_capacity)
        _target_join_kernel[(row_programs,)](
            document_scale_input_scales.shape[1],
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
            QUERY_CAPACITY=query_capacity,
            SOURCE_CAPACITY=source_ordinals.shape[0],
            ROW_WIDTH=source_values.shape[1],
            SEARCH_STEPS=max(1, source_ordinals.shape[0].bit_length()),
            ROW_PROGRAMS=row_programs,
            BLOCK=triton.next_power_of_2(source_values.shape[1]),
        )
        ctx.save_for_backward(
            query_documents,
            query_scales,
            logical_query_count,
        )
        ctx.workspace = workspace
        ctx.mark_dirty(
            output_values,
            output_valid_counts,
            output_input_scales,
            output_present,
            selected_count,
        )
        ctx.mark_non_differentiable(
            output_values,
            output_valid_counts,
            output_present,
            selected_count,
        )
        return (
            output_values,
            output_valid_counts,
            output_input_scales,
            output_present,
            selected_count,
        )

    @staticmethod
    def backward(
        ctx,
        _value_gradient,
        _valid_count_gradient,
        input_scale_gradient,
        _present_gradient,
        _selected_count_gradient,
    ):
        query_documents, query_scales, logical_query_count = ctx.saved_tensors
        gradient = ctx.workspace.document_scale_gradient
        row_programs = _row_program_count(gradient.shape[0])
        _zero_matrix_kernel[(row_programs,)](
            gradient,
            ROWS=gradient.shape[0],
            WIDTH=gradient.shape[1],
            ROW_PROGRAMS=row_programs,
            BLOCK=triton.next_power_of_2(gradient.shape[1]),
        )
        if input_scale_gradient is not None:
            query_programs = _row_program_count(query_documents.shape[0])
            _target_join_scale_backward_kernel[(query_programs,)](
                gradient.shape[1],
                query_documents,
                query_scales,
                logical_query_count,
                input_scale_gradient,
                gradient,
                QUERY_CAPACITY=query_documents.shape[0],
                GRADIENT_ROW_STRIDE=input_scale_gradient.stride(0),
                ROW_PROGRAMS=query_programs,
            )
        return (None,) * 11 + (gradient,) + (None,) * 6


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
    workspace: SparseRouteTargetJoinWorkspace,
) -> SparseRouteTargetJoin:
    """Join route rows to GT and derive absent-row geometry in one pass."""

    outputs = _SparseRouteTargetJoin.apply(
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
        workspace.values,
        workspace.valid_counts,
        workspace.input_scales,
        workspace.present,
        workspace.selected_count,
        workspace,
    )
    return SparseRouteTargetJoin(*outputs)


__all__ = [
    "SparseRouteAddressSelectJoinWorkspace",
    "SparseRouteJoinWorkspace",
    "SparseRouteLatentJoinWorkspace",
    "SparseRouteTargetJoin",
    "SparseRouteTargetJoinWorkspace",
    "allocate_sparse_route_address_select_join_workspace",
    "allocate_sparse_route_join_workspace",
    "allocate_sparse_route_latent_join_workspace",
    "allocate_sparse_route_target_join_workspace",
    "sparse_route_address_select_join",
    "sparse_route_latent_join",
    "sparse_route_target_join",
]
