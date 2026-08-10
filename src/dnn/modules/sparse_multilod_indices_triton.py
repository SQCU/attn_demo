"""Stable O(document-count) index carriers for sparse multi-LOD execution."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(slots=True)
class SparseMultiLODIndexWorkspace:
    document_capacity: int
    metadata_stage_count: int
    route_stage_count: int
    scale_capacity: int
    metadata_residual: torch.Tensor
    metadata_decoded_values: torch.Tensor
    metadata_decoded_ste: torch.Tensor
    metadata_stage_indices: torch.Tensor
    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    metadata_row_starts: torch.Tensor
    metadata_row_ends: torch.Tensor
    metadata_stage_counts: torch.Tensor
    field_geometry_log2: torch.Tensor
    field_header_offsets: torch.Tensor
    a_route_embedding_ids: torch.Tensor
    b_route_embedding_ids: torch.Tensor
    scale_capacities: torch.Tensor


def allocate_sparse_multilod_index_workspace(
    reference: torch.Tensor,
    *,
    document_capacity: int,
    metadata_width: int,
    metadata_stage_count: int,
    route_stage_count: int,
    scale_capacity: int,
    feature_dtype: torch.dtype,
) -> SparseMultiLODIndexWorkspace:
    """Allocate all constant-shape model-side index vectors outside forward."""

    device = reference.device
    metadata_tokens_per_document = metadata_stage_count + 4
    document_ids = torch.arange(
        document_capacity + 1,
        dtype=torch.int64,
        device=device,
    )
    document_offsets = document_ids * metadata_tokens_per_document
    row_starts = document_offsets[:-1] + 1
    return SparseMultiLODIndexWorkspace(
        document_capacity=document_capacity,
        metadata_stage_count=metadata_stage_count,
        route_stage_count=route_stage_count,
        scale_capacity=scale_capacity,
        metadata_residual=torch.empty(
            document_capacity, metadata_width, dtype=torch.int64, device=device
        ),
        metadata_decoded_values=torch.empty(
            document_capacity, metadata_width, dtype=torch.int64, device=device
        ),
        metadata_decoded_ste=torch.empty(
            document_capacity, metadata_width, dtype=feature_dtype, device=device
        ),
        metadata_stage_indices=torch.empty(
            document_capacity,
            metadata_stage_count,
            dtype=torch.int64,
            device=device,
        ),
        metadata_token_ids=torch.zeros(
            document_capacity * metadata_tokens_per_document,
            dtype=torch.int64,
            device=device,
        ),
        metadata_document_offsets=document_offsets,
        metadata_row_starts=row_starts,
        metadata_row_ends=row_starts + metadata_stage_count + 2,
        metadata_stage_counts=torch.full(
            (document_capacity,),
            metadata_stage_count,
            dtype=torch.int64,
            device=device,
        ),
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
        scale_capacities=torch.empty(
            document_capacity,
            scale_capacity,
            dtype=torch.int64,
            device=device,
        ),
    )


@triton.jit
def _metadata_frame_kernel(
    stage_indices,
    stage_offsets,
    token_ids,
    document_begin,
    document_end,
    row_begin,
    row_end,
    DOCUMENTS: tl.constexpr,
    STAGES: tl.constexpr,
    TOKENS_PER_DOCUMENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = DOCUMENTS * TOKENS_PER_DOCUMENT
    live = index < count
    local = index % TOKENS_PER_DOCUMENT
    document = index // TOKENS_PER_DOCUMENT
    stage = local - 2
    value = tl.where(
        local == 0,
        document_begin,
        tl.where(
            local == 1,
            row_begin,
            tl.where(local == STAGES + 2, row_end, document_end),
        ),
    )
    is_stage = (stage >= 0) & (stage < STAGES)
    selected = tl.load(
        stage_indices + document * STAGES + stage,
        mask=live & is_stage,
        other=0,
    )
    offset = tl.load(stage_offsets + stage, mask=live & is_stage, other=0)
    value = tl.where(is_stage, selected + offset, value)
    tl.store(token_ids + index, value, mask=live)


def fill_metadata_token_frame(
    workspace: SparseMultiLODIndexWorkspace,
    *,
    stage_offsets: torch.Tensor,
    document_begin: int,
    document_end: int,
    row_begin: int,
    row_end: int,
    document_count: int,
) -> None:
    tokens_per_document = workspace.metadata_stage_count + 4
    _metadata_frame_kernel[(
        triton.cdiv(workspace.metadata_token_ids.shape[0], 128),
    )](
        workspace.metadata_stage_indices,
        stage_offsets,
        workspace.metadata_token_ids,
        document_begin,
        document_end,
        row_begin,
        row_end,
        DOCUMENTS=document_count,
        STAGES=workspace.metadata_stage_count,
        TOKENS_PER_DOCUMENT=tokens_per_document,
        BLOCK=128,
    )


@triton.jit
def _parse_metadata_stage_ids_kernel(
    token_ids,
    stage_offsets,
    stage_indices,
    DOCUMENTS: tl.constexpr,
    STAGES: tl.constexpr,
    TOKENS_PER_DOCUMENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = index < DOCUMENTS * STAGES
    document = index // STAGES
    stage = index % STAGES
    token = tl.load(
        token_ids + document * TOKENS_PER_DOCUMENT + stage + 2,
        mask=live,
        other=0,
    )
    offset = tl.load(stage_offsets + stage, mask=live, other=0)
    tl.store(stage_indices + index, token - offset, mask=live)


def parse_metadata_stage_ids(
    workspace: SparseMultiLODIndexWorkspace,
    token_ids: torch.Tensor,
    *,
    stage_offsets: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    """Parse the one accepted fixed metadata frame into the shared ID arena."""

    if document_count > workspace.document_capacity:
        raise ValueError("metadata document count exceeds the index workspace")
    tokens_per_document = workspace.metadata_stage_count + 4
    if token_ids.shape != (document_count * tokens_per_document,):
        raise ValueError("stored metadata does not use the fixed causal frame")
    _parse_metadata_stage_ids_kernel[(
        triton.cdiv(document_count * workspace.metadata_stage_count, 128),
    )](
        token_ids,
        stage_offsets,
        workspace.metadata_stage_indices,
        DOCUMENTS=document_count,
        STAGES=workspace.metadata_stage_count,
        TOKENS_PER_DOCUMENT=tokens_per_document,
        BLOCK=128,
    )
    return workspace.metadata_stage_indices[:document_count]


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
) -> None:
    if geometry.shape[1:] != (5,) or geometry.shape[0] > workspace.document_capacity:
        raise ValueError("field geometry exceeds the index workspace")
    _geometry_log2_kernel[(triton.cdiv(geometry.numel(), 128),)](
        geometry,
        workspace.field_geometry_log2,
        COUNT=geometry.numel(),
        BLOCK=128,
    )


@triton.jit
def _scale_capacities_kernel(
    geometry,
    output,
    DOCUMENTS: tl.constexpr,
    SCALES: tl.constexpr,
    OUTPUT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = index < DOCUMENTS * SCALES
    document = index // SCALES
    scale = index % SCALES
    height = tl.load(geometry + document * 5, mask=live, other=0)
    width = tl.load(geometry + document * 5 + 1, mask=live, other=0)
    level = tl.load(geometry + document * 5 + 2, mask=live, other=0)
    cells_per_brick = tl.load(geometry + document * 5 + 3, mask=live, other=1)
    admitted = tl.load(geometry + document * 5 + 4, mask=live, other=0)
    exponent = tl.where(scale <= 1, level, level - scale + 1)
    span = 1 << tl.maximum(exponent, 0)
    cells = ((height + span - 1) // span) * ((width + span - 1) // span)
    capacity = (cells + cells_per_brick - 1) // cells_per_brick
    tl.store(
        output + document * OUTPUT_STRIDE + scale,
        tl.where(scale < admitted, capacity, 0),
        mask=live,
    )


def fill_scale_capacities(
    workspace: SparseMultiLODIndexWorkspace,
    geometry: torch.Tensor,
    *,
    scale_count: int,
) -> None:
    """Recover exact per-scale brick capacities from the public geometry."""

    _scale_capacities_kernel[(
        triton.cdiv(geometry.shape[0] * scale_count, 128),
    )](
        geometry,
        workspace.scale_capacities,
        DOCUMENTS=geometry.shape[0],
        SCALES=scale_count,
        OUTPUT_STRIDE=workspace.scale_capacity,
        BLOCK=128,
    )


@triton.jit
def _route_embedding_ids_kernel(
    token_ids,
    output,
    CODEBOOK_SIZE: tl.constexpr,
    STAGES: tl.constexpr,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = index < COUNT
    token = tl.load(token_ids + index, mask=live, other=0).to(tl.int64)
    tl.store(output + index, token + (index % STAGES) * CODEBOOK_SIZE, mask=live)


def fill_route_embedding_ids(
    workspace: SparseMultiLODIndexWorkspace,
    token_ids: torch.Tensor,
    output: torch.Tensor,
    *,
    codebook_size: int,
) -> None:
    if token_ids.shape[0] > output.shape[0]:
        raise ValueError("route token count exceeds its stable embedding-ID arena")
    output = output[: token_ids.shape[0]]
    _route_embedding_ids_kernel[(triton.cdiv(token_ids.shape[0], 128),)](
        token_ids,
        output,
        CODEBOOK_SIZE=codebook_size,
        STAGES=workspace.route_stage_count,
        COUNT=token_ids.shape[0],
        BLOCK=128,
    )


__all__ = [
    "SparseMultiLODIndexWorkspace",
    "allocate_sparse_multilod_index_workspace",
    "fill_field_geometry_log2",
    "fill_metadata_token_frame",
    "fill_route_embedding_ids",
    "fill_scale_capacities",
    "parse_metadata_stage_ids",
]
