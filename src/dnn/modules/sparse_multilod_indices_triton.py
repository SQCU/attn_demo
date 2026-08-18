"""Stable O(document-count) index carriers for sparse multi-LOD execution."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class SparseMultiLODIndexWorkspace(NamedTuple):
    document_capacity: int
    route_stage_count: int
    scale_capacity: int
    field_geometry_log2: torch.Tensor
    field_header_offsets: torch.Tensor
    a_route_embedding_ids: torch.Tensor
    b_route_embedding_ids: torch.Tensor
    a_transport_token_ids: torch.Tensor
    b_transport_token_ids: torch.Tensor
    a_transport_document_offsets: torch.Tensor
    b_transport_document_offsets: torch.Tensor
    a_transport_stage_counts: torch.Tensor
    b_transport_stage_counts: torch.Tensor


def allocate_sparse_multilod_index_workspace(
    reference: torch.Tensor,
    *,
    document_capacity: int,
    route_stage_count: int,
    scale_capacity: int,
    feature_dtype: torch.dtype,
) -> SparseMultiLODIndexWorkspace:
    """Allocate all constant-shape model-side index vectors outside forward."""

    device = reference.device
    document_ids = torch.arange(
        document_capacity + 1,
        dtype=torch.int64,
        device=device,
    )
    return SparseMultiLODIndexWorkspace(
        document_capacity=document_capacity,
        route_stage_count=route_stage_count,
        scale_capacity=scale_capacity,
        field_geometry_log2=torch.zeros(
            document_capacity, 5, dtype=feature_dtype, device=device
        ),
        field_header_offsets=document_ids,
        a_route_embedding_ids=torch.zeros(
            document_capacity * route_stage_count,
            dtype=torch.int64,
            device=device,
        ),
        b_route_embedding_ids=torch.zeros(
            document_capacity * route_stage_count,
            dtype=torch.int64,
            device=device,
        ),
        a_transport_token_ids=torch.zeros(
            document_capacity * route_stage_count,
            dtype=torch.int64,
            device=device,
        ),
        b_transport_token_ids=torch.zeros(
            document_capacity * route_stage_count,
            dtype=torch.int64,
            device=device,
        ),
        a_transport_document_offsets=torch.zeros(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        b_transport_document_offsets=torch.zeros(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        a_transport_stage_counts=torch.zeros(
            document_capacity, dtype=torch.int32, device=device
        ),
        b_transport_stage_counts=torch.zeros(
            document_capacity, dtype=torch.int32, device=device
        ),
    )


@triton.jit
def _geometry_log2_kernel(
    geometry,
    output,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = index < COUNT
    value = tl.load(geometry + index, mask=live, other=0).to(tl.float32)
    tl.store(output + index, tl.log2(value + 1.0), mask=live)


def fill_field_geometry_log2(
    workspace: SparseMultiLODIndexWorkspace,
    geometry: torch.Tensor,
) -> torch.Tensor | None:
    """Fill ``workspace.field_geometry_log2`` from ``geometry``.

    Eager: writes the workspace arena in place and returns ``None``.

    Under ``torch.compile`` (``torch.compiler.is_compiling()``) the kernel
    writes a FRESH tensor of the arena's geometry instead of the graph-input
    arena, and that fresh tensor is RETURNED; compiled callers must read the
    returned tensor rather than ``workspace.field_geometry_log2``.  The kernel
    writes only the ``geometry.numel()`` live elements, so the fresh tensor is
    zero-initialised.
    """

    compiling = torch.compiler.is_compiling()
    if compiling:
        output = torch.zeros_like(workspace.field_geometry_log2)
    else:
        output = workspace.field_geometry_log2
    _geometry_log2_kernel[(triton.cdiv(geometry.numel(), 128),)](
        geometry,
        output,
        COUNT=geometry.numel(),
        BLOCK=128,
    )
    if compiling:
        return output
    return None


@triton.jit
def _route_embedding_ids_kernel(
    token_ids,
    token_document_offsets,
    active_stage_counts,
    output,
    CODEBOOK_SIZE: tl.constexpr,
    STAGES: tl.constexpr,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    stage = tl.arange(0, BLOCK)
    active = tl.load(active_stage_counts + document).to(tl.int32)
    live = (stage < STAGES) & (stage < active)
    token_start = tl.load(token_document_offsets + document).to(tl.int64)
    token = tl.load(
        token_ids + token_start + stage,
        mask=live,
        other=0,
    ).to(tl.int64)
    tl.store(
        output + token_start + stage,
        token + stage * CODEBOOK_SIZE,
        mask=live & (token_start + stage < COUNT),
    )


def fill_route_embedding_ids(
    workspace: SparseMultiLODIndexWorkspace,
    token_ids: torch.Tensor,
    token_document_offsets: torch.Tensor,
    active_stage_counts: torch.Tensor,
    output: torch.Tensor,
    *,
    codebook_size: int,
) -> torch.Tensor | None:
    """Write stage-offset RVQ embedding ids into ``output``.

    Eager: writes the caller-provided ``output`` (a workspace arena) in place
    and returns ``None``.

    Under ``torch.compile`` (``torch.compiler.is_compiling()``) the kernel
    writes a FRESH zero-initialised tensor of ``output``'s geometry instead
    of the caller-provided arena, and that fresh tensor is RETURNED; compiled
    callers must embed the returned tensor rather than ``output``.  The
    kernel writes only the live ``token_start + stage`` slots, so the fresh
    tensor is zero-initialised.
    """

    compiling = torch.compiler.is_compiling()
    if compiling:
        output_ids = torch.zeros_like(output)
    else:
        output_ids = output
    document_count = active_stage_counts.shape[0]
    _route_embedding_ids_kernel[(document_count,)](
        token_ids,
        token_document_offsets,
        active_stage_counts,
        output_ids,
        CODEBOOK_SIZE=codebook_size,
        STAGES=workspace.route_stage_count,
        COUNT=output_ids.shape[0],
        BLOCK=triton.next_power_of_2(workspace.route_stage_count),
    )
    if compiling:
        return output_ids
    return None


@triton.jit
def _transport_route_offsets_kernel(
    source_counts,
    selections,
    output_counts,
    output_offsets,
    DOCUMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    selected = tl.load(selections + document, mask=live, other=0).to(tl.int1)
    count = tl.load(source_counts + document, mask=live, other=0).to(tl.int64)
    count = tl.where(selected, count, 0)
    inclusive = tl.cumsum(count, axis=0)
    exclusive = inclusive - count
    tl.store(output_counts + document, count, mask=live)
    tl.store(output_offsets + document, exclusive, mask=live)
    if DOCUMENTS > 0:
        tl.store(output_offsets + DOCUMENTS, tl.sum(count, axis=0))


@triton.jit
def _transport_route_tokens_kernel(
    source_ids,
    source_offsets,
    output_ids,
    output_offsets,
    output_counts,
    DOCUMENTS: tl.constexpr,
    STAGES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    stage = tl.arange(0, BLOCK)
    count = tl.load(output_counts + document).to(tl.int32)
    live = (stage < STAGES) & (stage < count)
    source_start = tl.load(source_offsets + document).to(tl.int64)
    output_start = tl.load(output_offsets + document).to(tl.int64)
    token = tl.load(source_ids + source_start + stage, mask=live, other=0)
    tl.store(output_ids + output_start + stage, token, mask=live)


def select_transport_route_code(
    workspace: SparseMultiLODIndexWorkspace,
    *,
    source_token_ids: torch.Tensor,
    source_document_offsets: torch.Tensor,
    source_stage_counts: torch.Tensor,
    selections: torch.Tensor,
    output_token_ids: torch.Tensor,
    output_document_offsets: torch.Tensor,
    output_stage_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Compact only estimator-selected document programs for backbone transport.

    Eager: writes the caller-provided ``output_token_ids``,
    ``output_document_offsets`` and ``output_stage_counts`` (workspace arenas)
    in place and returns ``None``.

    Under ``torch.compile`` (``torch.compiler.is_compiling()``) the kernels
    write FRESH tensors instead of the caller-provided arenas and the fresh
    tensors are RETURNED as
    ``(token_ids, document_offsets, stage_counts)``:

    * ``token_ids``: ``zeros_like(output_token_ids)`` (full arena geometry;
      the kernel writes only the compacted live slots).
    * ``document_offsets``: ``zeros(document_count + 1)`` in the arena dtype
      (exactly the ``document_count + 1`` entries the offsets kernel writes;
      the same entries eager callers read as ``[:document_count + 1]``).
    * ``stage_counts``: ``zeros(document_count)`` in the arena dtype (exactly
      the ``document_count`` entries the offsets kernel writes; the same
      entries eager callers read as ``[:document_count]``).

    Compiled callers must build the transport code from the returned tensors
    rather than from the workspace arenas.
    """

    document_count = selections.shape[0]
    compiling = torch.compiler.is_compiling()
    if compiling:
        token_ids = torch.zeros_like(output_token_ids)
        document_offsets = torch.zeros(
            document_count + 1,
            dtype=output_document_offsets.dtype,
            device=output_document_offsets.device,
        )
        stage_counts = torch.zeros(
            document_count,
            dtype=output_stage_counts.dtype,
            device=output_stage_counts.device,
        )
    else:
        token_ids = output_token_ids
        document_offsets = output_document_offsets
        stage_counts = output_stage_counts
    block = triton.next_power_of_2(max(document_count, 1))
    _transport_route_offsets_kernel[(1,)](
        source_stage_counts,
        selections,
        stage_counts,
        document_offsets,
        DOCUMENTS=document_count,
        BLOCK=block,
    )
    _transport_route_tokens_kernel[(document_count,)](
        source_token_ids,
        source_document_offsets,
        token_ids,
        document_offsets,
        stage_counts,
        DOCUMENTS=document_count,
        STAGES=workspace.route_stage_count,
        BLOCK=triton.next_power_of_2(workspace.route_stage_count),
    )
    if compiling:
        return token_ids, document_offsets, stage_counts
    return None


__all__ = [
    "SparseMultiLODIndexWorkspace",
    "allocate_sparse_multilod_index_workspace",
    "fill_field_geometry_log2",
    "fill_route_embedding_ids",
    "select_transport_route_code",
]
