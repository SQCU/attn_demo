"""Differentiable latent transport between counted sparse tree addresses."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .sparse_route_join_common import (
    locate_address,
    row_program_count,
    zero_matrix_kernel,
    zero_scalar_kernel,
)

class SparseRouteLatentJoinWorkspace(NamedTuple):
    """One live differentiable A-to-B latent join arena."""

    query_capacity: int
    source_capacity: int
    width: int
    output: torch.Tensor
    source_gradient: torch.Tensor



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


@triton.jit
def _latent_join_kernel(
    query_documents,
    query_scales,
    query_ordinals,
    logical_query_count,
    query_to_sequence,
    source_documents,
    source_scales,
    source_ordinals,
    logical_source_count,
    source_to_sequence,
    source_latents,
    output,
    QUERY_INDEX_BASE: tl.constexpr,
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
    count = tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    live = row < count
    query_document = tl.load(query_documents + row, mask=live, other=0)
    query_scale = tl.load(query_scales + row, mask=live, other=0)
    query_ordinal = tl.load(query_ordinals + row, mask=live, other=0)
    source, present = locate_address(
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
    present &= live
    sequence = (
        tl.load(source_to_sequence + source, mask=present, other=0)
        - SOURCE_INDEX_BASE
    )
    present &= (sequence >= 0) & (sequence < LATENT_CAPACITY)
    output_row = (
        tl.load(query_to_sequence + row, mask=live, other=QUERY_INDEX_BASE)
        - QUERY_INDEX_BASE
    )
    value = tl.load(
        source_latents + sequence * WIDTH + columns,
        mask=present & (columns < WIDTH),
        other=0.0,
    )
    tl.store(
        output + output_row * WIDTH + columns,
        value,
        mask=live & (columns < WIDTH),
    )


@triton.jit
def _latent_join_backward_kernel(
    query_documents,
    query_scales,
    query_ordinals,
    logical_query_count,
    query_to_sequence,
    source_documents,
    source_scales,
    source_ordinals,
    logical_source_count,
    source_to_sequence,
    output_gradient,
    source_gradient,
    QUERY_INDEX_BASE: tl.constexpr,
    SOURCE_INDEX_BASE: tl.constexpr,
    QUERY_CAPACITY: tl.constexpr,
    SOURCE_CAPACITY: tl.constexpr,
    LATENT_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    OUTPUT_GRADIENT_ROW_STRIDE: tl.constexpr,
    OUTPUT_GRADIENT_COLUMN_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    count = tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    live = row < count
    query_document = tl.load(query_documents + row, mask=live, other=0)
    query_scale = tl.load(query_scales + row, mask=live, other=0)
    query_ordinal = tl.load(query_ordinals + row, mask=live, other=0)
    source, present = locate_address(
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
    present &= live
    sequence = (
        tl.load(source_to_sequence + source, mask=present, other=0)
        - SOURCE_INDEX_BASE
    )
    present &= (sequence >= 0) & (sequence < LATENT_CAPACITY)
    output_row = (
        tl.load(query_to_sequence + row, mask=live, other=QUERY_INDEX_BASE)
        - QUERY_INDEX_BASE
    )
    gradient = tl.load(
        output_gradient
        + output_row * OUTPUT_GRADIENT_ROW_STRIDE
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


class _SparseRouteLatentJoin(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query_documents,
        query_scales,
        query_ordinals,
        logical_query_count,
        query_to_sequence,
        source_documents,
        source_scales,
        source_ordinals,
        logical_source_count,
        source_to_sequence,
        source_latents,
        source_index_base,
        query_index_base,
        workspace,
    ):
        if torch.compiler.is_compiling():
            # Compile-visible path: publish a fresh output instead of the
            # caller-owned arena (returning a graph-input alias leaks
            # autograd identity across steps).  The kernel writes only live
            # rows, so the tail must be defined: zeros_like.
            output = torch.zeros_like(workspace.output)
        else:
            output = workspace.output
            # The kernel writes only live rows; the tail must be defined
            # (the compile path already zeroes). Recycled allocator blocks
            # otherwise leave STALE LATENTS in unwritten slots — the
            # public-mode zero-corr poisoning localized by the replay
            # harness (invocation 0 rides fresh zero pages; invocation 1+
            # consumes the previous invocation's latents as conditioning).
            output.zero_()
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
        row_programs = row_program_count(query_ordinals.shape[0])
        _latent_join_kernel[(row_programs,)](
            query_documents,
            query_scales,
            query_ordinals,
            logical_query_count,
            query_to_sequence,
            source_documents,
            source_scales,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
            source_latents,
            output,
            QUERY_INDEX_BASE=query_index_base,
            SOURCE_INDEX_BASE=source_index_base,
            QUERY_CAPACITY=query_ordinals.shape[0],
            SOURCE_CAPACITY=source_ordinals.shape[0],
            LATENT_CAPACITY=source_latents.shape[0],
            WIDTH=source_latents.shape[1],
            SEARCH_STEPS=max(1, source_ordinals.shape[0].bit_length()),
            BLOCK=triton.next_power_of_2(source_latents.shape[1]),
        )
        ctx.save_for_backward(
            query_documents,
            query_scales,
            query_ordinals,
            logical_query_count,
            query_to_sequence,
            source_documents,
            source_scales,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
        )
        ctx.source_index_base = source_index_base
        ctx.query_index_base = query_index_base
        if torch.compiler.is_compiling():
            # Do not keep the arena on ctx under compile; remember only the
            # gradient buffer geometry so backward can allocate afresh.
            ctx.workspace = None
            ctx.source_gradient_shape = workspace.source_gradient.shape
            ctx.source_gradient_dtype = workspace.source_gradient.dtype
        else:
            ctx.workspace = workspace
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        (
            query_documents,
            query_scales,
            query_ordinals,
            logical_query_count,
            query_to_sequence,
            source_documents,
            source_scales,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
        ) = ctx.saved_tensors
        if torch.compiler.is_compiling():
            # Compile-visible path: a fresh zeroed gradient tensor of the
            # arena buffer's shape/dtype instead of zeroing a graph input
            # in place (the scatter below writes only present rows).
            source_gradient = torch.zeros(
                ctx.source_gradient_shape,
                dtype=ctx.source_gradient_dtype,
                device=output_gradient.device,
            )
        else:
            source_gradient = ctx.workspace.source_gradient
            source_programs = row_program_count(source_gradient.shape[0])
            zero_matrix_kernel[(source_programs,)](
                source_gradient,
                ROWS=source_gradient.shape[0],
                WIDTH=source_gradient.shape[1],
                BLOCK=triton.next_power_of_2(source_gradient.shape[1]),
            )
        row_programs = row_program_count(query_ordinals.shape[0])
        _latent_join_backward_kernel[(row_programs,)](
            query_documents,
            query_scales,
            query_ordinals,
            logical_query_count,
            query_to_sequence,
            source_documents,
            source_scales,
            source_ordinals,
            logical_source_count,
            source_to_sequence,
            output_gradient,
            source_gradient,
            QUERY_INDEX_BASE=ctx.query_index_base,
            SOURCE_INDEX_BASE=ctx.source_index_base,
            QUERY_CAPACITY=query_ordinals.shape[0],
            SOURCE_CAPACITY=source_ordinals.shape[0],
            LATENT_CAPACITY=source_gradient.shape[0],
            WIDTH=source_gradient.shape[1],
            SEARCH_STEPS=max(1, source_ordinals.shape[0].bit_length()),
            OUTPUT_GRADIENT_ROW_STRIDE=output_gradient.stride(0),
            OUTPUT_GRADIENT_COLUMN_STRIDE=output_gradient.stride(1),
            BLOCK=triton.next_power_of_2(source_gradient.shape[1]),
        )
        return (None,) * 10 + (source_gradient,) + (None,) * 3


def sparse_route_latent_join(
    *,
    query_documents: torch.Tensor,
    query_scales: torch.Tensor,
    query_ordinals: torch.Tensor,
    logical_query_count: torch.Tensor,
    query_to_sequence: torch.Tensor,
    query_index_base: int,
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
        query_to_sequence,
        source_documents,
        source_scales,
        source_ordinals,
        logical_source_count,
        source_to_sequence,
        source_latents,
        source_index_base,
        query_index_base,
        workspace,
    )



__all__ = [
    "SparseRouteLatentJoinWorkspace",
    "allocate_sparse_route_latent_join_workspace",
    "sparse_route_latent_join",
]
