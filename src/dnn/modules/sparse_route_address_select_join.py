"""Straight-through selection over counted sparse tree addresses."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .sparse_route_join_common import (
    locate_address,
    row_program_count,
    zero_matrix_kernel,
)

class SparseRouteAddressSelectJoinWorkspace(NamedTuple):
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


@triton.jit(
    do_not_specialize=["SOURCE_CAPACITY"],
    do_not_specialize_on_alignment=["SOURCE_CAPACITY"],
)
def _address_select_join_kernel(
    query_scales,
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
    SOURCE_CAPACITY,
    SOURCE_VALUE_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    count = tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    base = tl.load(query_row_base)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    live = row < count
    scale = tl.load(query_scales + base + row, mask=live, other=0)
    document = tl.load(query_documents + base + row, mask=live, other=0)
    ordinal = tl.load(query_ordinals + base + row, mask=live, other=0)
    source, present = locate_address(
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
    present &= live
    sequence = (
        tl.load(source_to_sequence + source, mask=present, other=0)
        - SOURCE_INDEX_BASE
    )
    present &= (sequence >= 0) & (sequence < SOURCE_VALUE_CAPACITY)
    query_value = tl.load(
        query_values + row * WIDTH + columns,
        mask=live & (columns < WIDTH),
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
        mask=live & (columns < WIDTH),
    )


@triton.jit(
    do_not_specialize=["SOURCE_CAPACITY"],
    do_not_specialize_on_alignment=["SOURCE_CAPACITY"],
)
def _address_select_join_backward_kernel(
    query_scales,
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
    SOURCE_CAPACITY,
    SOURCE_VALUE_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    OUTPUT_GRADIENT_ROW_STRIDE: tl.constexpr,
    OUTPUT_GRADIENT_COLUMN_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    count = tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    base = tl.load(query_row_base)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    live = row < count
    scale = tl.load(query_scales + base + row, mask=live, other=0)
    document = tl.load(query_documents + base + row, mask=live, other=0)
    ordinal = tl.load(query_ordinals + base + row, mask=live, other=0)
    source, present = locate_address(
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
    present &= live
    sequence = (
        tl.load(source_to_sequence + source, mask=present, other=0)
        - SOURCE_INDEX_BASE
    )
    present &= (sequence >= 0) & (sequence < SOURCE_VALUE_CAPACITY)
    gradient = tl.load(
        output_gradient
        + row * OUTPUT_GRADIENT_ROW_STRIDE
        + columns * OUTPUT_GRADIENT_COLUMN_STRIDE,
        mask=live & (columns < WIDTH),
        other=0.0,
    )
    tl.store(
        query_gradient + row * WIDTH + columns,
        tl.where(present, 0.0, gradient),
        mask=live & (columns < WIDTH),
    )
    tl.store(
        source_gradient + sequence * WIDTH + columns,
        gradient,
        mask=present & (columns < WIDTH),
    )


class _SparseRouteAddressSelectJoin(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query_scales,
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
        workspace,
    ):
        compiling = torch.compiler.is_compiling()
        if compiling:
            # Compile-visible ABI: return a fresh tensor instead of the arena.
            # The kernel writes only live rows, so zero the tail explicitly.
            output = torch.zeros_like(workspace.output)
        else:
            output = workspace.output
            # Tail must be defined on the eager path too (see latent join).
            output.zero_()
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
        row_programs = row_program_count(query_values.shape[0])
        _address_select_join_kernel[(row_programs,)](
            query_scales,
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
            SEARCH_STEPS=32,
            BLOCK=triton.next_power_of_2(query_values.shape[1]),
        )
        ctx.save_for_backward(
            query_scales,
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
        ctx.source_index_base = source_index_base
        if compiling:
            ctx.workspace = None
            ctx.query_gradient_shape = tuple(workspace.query_gradient.shape)
            ctx.query_gradient_dtype = workspace.query_gradient.dtype
            ctx.source_gradient_shape = tuple(workspace.source_gradient.shape)
            ctx.source_gradient_dtype = workspace.source_gradient.dtype
        else:
            ctx.workspace = workspace
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        (
            query_scales,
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
        if torch.compiler.is_compiling():
            # Compile-visible ABI: fresh zeroed gradients instead of zeroing
            # and writing into the caller-owned arena buffers.
            device = output_gradient.device
            query_gradient = torch.zeros(
                ctx.query_gradient_shape,
                dtype=ctx.query_gradient_dtype,
                device=device,
            )
            source_gradient = torch.zeros(
                ctx.source_gradient_shape,
                dtype=ctx.source_gradient_dtype,
                device=device,
            )
            row_programs = row_program_count(query_gradient.shape[0])
        else:
            workspace = ctx.workspace
            query_gradient = workspace.query_gradient
            source_gradient = workspace.source_gradient
            source_programs = row_program_count(source_gradient.shape[0])
            zero_matrix_kernel[(source_programs,)](
                source_gradient,
                ROWS=source_gradient.shape[0],
                WIDTH=source_gradient.shape[1],
                BLOCK=triton.next_power_of_2(
                    source_gradient.shape[1]
                ),
            )
            row_programs = row_program_count(query_gradient.shape[0])
            zero_matrix_kernel[(row_programs,)](
                query_gradient,
                ROWS=query_gradient.shape[0],
                WIDTH=query_gradient.shape[1],
                BLOCK=triton.next_power_of_2(
                    query_gradient.shape[1]
                ),
            )
        _address_select_join_backward_kernel[(row_programs,)](
            query_scales,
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
            SOURCE_INDEX_BASE=ctx.source_index_base,
            QUERY_CAPACITY=query_gradient.shape[0],
            SOURCE_CAPACITY=source_ordinals.shape[0],
            SOURCE_VALUE_CAPACITY=source_gradient.shape[0],
            WIDTH=query_gradient.shape[1],
            SEARCH_STEPS=32,
            OUTPUT_GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            OUTPUT_GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            BLOCK=triton.next_power_of_2(
                query_gradient.shape[1]
            ),
        )
        return (
            (None,) * 10
            + (query_gradient, source_gradient)
            + (None,) * 2
        )


def sparse_route_address_select_join(
    *,
    query_scales: torch.Tensor,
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
        query_scales,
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
        workspace,
    )



__all__ = [
    "SparseRouteAddressSelectJoinWorkspace",
    "allocate_sparse_route_address_select_join_workspace",
    "sparse_route_address_select_join",
]
