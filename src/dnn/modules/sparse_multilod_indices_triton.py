"""Stable O(document-count) index carriers for sparse multi-LOD execution."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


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
    metadata_codebook_scores: torch.Tensor
    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    metadata_row_starts: torch.Tensor
    metadata_row_ends: torch.Tensor
    metadata_stage_counts: torch.Tensor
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
    metadata_width: int,
    metadata_stage_count: int,
    metadata_codebook_capacity: int,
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
        metadata_codebook_scores=torch.empty(
            document_capacity,
            metadata_codebook_capacity,
            dtype=torch.float32,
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

    tokens_per_document = workspace.metadata_stage_count + 4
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
def _score_metadata_rvq_candidates_kernel(
    residual,
    codebook,
    scores,
    DOCUMENTS: tl.constexpr,
    DESCRIPTOR_WIDTH: tl.constexpr,
    DESCRIPTOR_BLOCK: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
    CODEBOOK_BLOCK: tl.constexpr,
    SCORE_STRIDE: tl.constexpr,
):
    dimensions = tl.arange(0, DESCRIPTOR_BLOCK)
    dimension_live = dimensions < DESCRIPTOR_WIDTH
    candidates = tl.arange(0, CODEBOOK_BLOCK)
    document = tl.program_id(0)
    candidate_ids = tl.program_id(1) * CODEBOOK_BLOCK + candidates
    candidate_live = candidate_ids < CODEBOOK_SIZE
    source = tl.load(
        residual + document * DESCRIPTOR_WIDTH + dimensions,
        mask=dimension_live,
        other=0,
    ).to(tl.float32)
    atoms = tl.load(
        codebook
        + candidate_ids[:, None] * DESCRIPTOR_WIDTH
        + dimensions[None, :],
        mask=candidate_live[:, None] & dimension_live[None, :],
        other=0.0,
    ).to(tl.float32)
    atoms = libdevice.rint(atoms)
    candidate_scores = (
        2.0 * tl.sum(atoms * source[None, :], axis=1)
        - tl.sum(atoms * atoms, axis=1)
    )
    tl.store(
        scores + document * SCORE_STRIDE + candidate_ids,
        candidate_scores,
        mask=candidate_live,
    )


@triton.jit(do_not_specialize=["stage"])
def _select_metadata_rvq_stage_ids_kernel(
    scores,
    stage_indices,
    stage,
    CODEBOOK_SIZE: tl.constexpr,
    CODEBOOK_BLOCK: tl.constexpr,
    SCORE_STRIDE: tl.constexpr,
    STAGE_STRIDE: tl.constexpr,
):
    document = tl.program_id(0)
    candidate_ids = tl.arange(0, CODEBOOK_BLOCK)
    candidate_live = candidate_ids < CODEBOOK_SIZE
    candidate_scores = tl.load(
        scores + document * SCORE_STRIDE + candidate_ids,
        mask=candidate_live,
        other=-float("inf"),
    )
    tl.store(
        stage_indices + document * STAGE_STRIDE + stage,
        tl.argmax(candidate_scores, axis=0),
    )


def select_metadata_rvq_stage_ids(
    workspace: SparseMultiLODIndexWorkspace,
    residual: torch.Tensor,
    codebook: torch.Tensor,
    *,
    document_count: int,
    stage: int,
) -> torch.Tensor:
    """Select one RVQ stage in a bounded document/codebook score arena."""

    codebook_block = 8
    scores = workspace.metadata_codebook_scores[
        :document_count, : codebook.shape[0]
    ]
    _score_metadata_rvq_candidates_kernel[(
        document_count,
        triton.cdiv(codebook.shape[0], codebook_block),
    )](
        residual,
        codebook,
        scores,
        DOCUMENTS=document_count,
        DESCRIPTOR_WIDTH=residual.shape[1],
        DESCRIPTOR_BLOCK=triton.next_power_of_2(residual.shape[1]),
        CODEBOOK_SIZE=codebook.shape[0],
        CODEBOOK_BLOCK=codebook_block,
        SCORE_STRIDE=scores.stride(0),
        num_warps=4,
    )
    _select_metadata_rvq_stage_ids_kernel[(document_count,)](
        scores,
        workspace.metadata_stage_indices,
        stage,
        CODEBOOK_SIZE=codebook.shape[0],
        CODEBOOK_BLOCK=triton.next_power_of_2(codebook.shape[0]),
        SCORE_STRIDE=scores.stride(0),
        STAGE_STRIDE=workspace.metadata_stage_count,
        num_warps=8,
    )
    return workspace.metadata_stage_indices[:document_count, stage]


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
    _geometry_log2_kernel[(triton.cdiv(geometry.numel(), 128),)](
        geometry,
        workspace.field_geometry_log2,
        COUNT=geometry.numel(),
        BLOCK=128,
    )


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
) -> None:
    document_count = active_stage_counts.shape[0]
    _route_embedding_ids_kernel[(document_count,)](
        token_ids,
        token_document_offsets,
        active_stage_counts,
        output,
        CODEBOOK_SIZE=codebook_size,
        STAGES=workspace.route_stage_count,
        COUNT=output.shape[0],
        BLOCK=triton.next_power_of_2(workspace.route_stage_count),
    )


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
) -> None:
    """Compact only estimator-selected document programs for backbone transport."""

    document_count = selections.shape[0]
    block = triton.next_power_of_2(max(document_count, 1))
    _transport_route_offsets_kernel[(1,)](
        source_stage_counts,
        selections,
        output_stage_counts,
        output_document_offsets,
        DOCUMENTS=document_count,
        BLOCK=block,
    )
    _transport_route_tokens_kernel[(document_count,)](
        source_token_ids,
        source_document_offsets,
        output_token_ids,
        output_document_offsets,
        output_stage_counts,
        DOCUMENTS=document_count,
        STAGES=workspace.route_stage_count,
        BLOCK=triton.next_power_of_2(workspace.route_stage_count),
    )


__all__ = [
    "SparseMultiLODIndexWorkspace",
    "allocate_sparse_multilod_index_workspace",
    "fill_field_geometry_log2",
    "fill_metadata_token_frame",
    "fill_route_embedding_ids",
    "select_transport_route_code",
    "parse_metadata_stage_ids",
    "select_metadata_rvq_stage_ids",
]
