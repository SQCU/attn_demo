"""Counted sparse epsilon-ZTC RVQ program publication."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
    _rvq_program_count,
)

@triton.jit
def _initialize_program_statistics_kernel(
    entropy_counts,
    entropy_bits,
    DOCUMENTS: tl.constexpr,
    STAGES: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    item_count = tl.maximum(DOCUMENTS + 1, STAGES * CODEBOOK_SIZE)
    index_start = tl.program_id(0) * BLOCK
    index_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while index_start < item_count:
        indices = index_start + lanes
        tl.store(
            entropy_counts + indices,
            0.0,
            mask=indices < STAGES * CODEBOOK_SIZE,
        )
        tl.store(entropy_bits + indices, 0.0, mask=indices == 0)
        index_start += index_step


@triton.jit
def _program_token_offsets_kernel(
    active_stage_counts,
    token_offsets,
    DOCUMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    count = tl.load(
        active_stage_counts + document,
        mask=document < DOCUMENTS,
        other=0,
    ).to(tl.int64)
    inclusive = tl.cumsum(count, axis=0)
    tl.store(
        token_offsets + document,
        inclusive - count,
        mask=document <= DOCUMENTS,
    )


@triton.jit
def _pack_program_ids_kernel(
    stage_ids,
    active_stage_counts,
    token_offsets,
    token_ids,
    DOCUMENTS: tl.constexpr,
    STAGES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    stage = tl.arange(0, BLOCK)
    active = tl.load(active_stage_counts + document).to(tl.int32)
    live = (document < DOCUMENTS) & (stage < STAGES) & (stage < active)
    source = tl.load(
        stage_ids + document * STAGES + stage,
        mask=live,
        other=0,
    )
    destination = tl.load(token_offsets + document).to(tl.int64)
    tl.store(token_ids + destination + stage, source, mask=live)


@triton.jit
def _count_program_ids_kernel(
    stage_ids,
    active_stage_counts,
    entropy_counts,
    DOCUMENTS: tl.constexpr,
    STAGES: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
):
    document = tl.program_id(0)
    stage = tl.program_id(1)
    document_step = tl.num_programs(0)
    while document < DOCUMENTS:
        code = tl.load(stage_ids + document * STAGES + stage).to(tl.int64)
        # Wide finite-scalar ids span up to 63 bits; usage telemetry bins
        # them per byte vocabulary so the histogram stays CODEBOOK_SIZE.
        code = code % CODEBOOK_SIZE
        active = stage < tl.load(active_stage_counts + document)
        tl.atomic_add(
            entropy_counts + stage * CODEBOOK_SIZE + code,
            1.0,
            mask=(stage < STAGES) & active,
        )
        document += document_step


@triton.jit
def _program_entropy_kernel(
    entropy_counts,
    entropy_bits,
    DOCUMENTS: tl.constexpr,
    CODEBOOK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    stage = tl.program_id(0)
    codes = tl.arange(0, BLOCK)
    live = codes < CODEBOOK_SIZE
    count = tl.load(
        entropy_counts + stage * CODEBOOK_SIZE + codes,
        mask=live,
        other=0.0,
    ).to(tl.float32)
    denominator = tl.sum(tl.where(live, count, 0.0), axis=0)
    denominator = tl.maximum(denominator, 1.0)
    probability = count / denominator
    contribution = tl.where(
        probability > 0.0,
        -probability * tl.log2(probability),
        0.0,
    )
    tl.atomic_add(entropy_bits, tl.sum(contribution, axis=0))


def publish_counted_epsilon_ztc_program_statistics(
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
    stage_ids: torch.Tensor,
    active_stage_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Publish active-prefix token offsets and entropy without transients."""

    document_count = stage_ids.shape[0]
    item_count = max(
        document_count + 1,
        workspace.stage_count * workspace.codebook_size,
    )
    if torch.compiler.is_compiling():
        # Compile-visible path: every kernel-written operand is a fresh
        # tensor of exactly the geometry the kernels address, never a
        # workspace arena or a slice of one (Inductor materialises mutated
        # arena slices as compact buffers and then clones them through the
        # arena's full storage size).  ``token_offsets`` is fully written
        # (documents 0..document_count); ``token_ids`` receives only the
        # active prefixes, ``entropy_counts`` and ``entropy_bits`` are
        # atomically accumulated, so those start zeroed.  The fresh
        # tensors are what this function returns.
        device = stage_ids.device
        entropy_counts = torch.zeros(
            workspace.stage_count,
            workspace.codebook_size,
            dtype=workspace.entropy_counts.dtype,
            device=device,
        )
        entropy_bits = torch.zeros(
            (),
            dtype=workspace.entropy_bits_per_document.dtype,
            device=device,
        )
        token_offsets = torch.empty(
            document_count + 1,
            dtype=workspace.token_document_offsets.dtype,
            device=device,
        )
        token_ids = torch.zeros(
            document_count * workspace.stage_count,
            dtype=workspace.token_ids.dtype,
            device=device,
        )
    else:
        entropy_counts = workspace.entropy_counts
        entropy_bits = workspace.entropy_bits_per_document
        token_offsets = workspace.token_document_offsets
        token_ids = workspace.token_ids
    _initialize_program_statistics_kernel[
        (_rvq_program_count(item_count, 128),)
    ](
        entropy_counts,
        entropy_bits,
        DOCUMENTS=document_count,
        STAGES=workspace.stage_count,
        CODEBOOK_SIZE=workspace.codebook_size,
        BLOCK=128,
    )
    _program_token_offsets_kernel[(1,)](
        active_stage_counts,
        token_offsets,
        DOCUMENTS=document_count,
        BLOCK=triton.next_power_of_2(document_count + 1),
    )
    _pack_program_ids_kernel[(document_count,)](
        stage_ids,
        active_stage_counts,
        token_offsets,
        token_ids,
        DOCUMENTS=document_count,
        STAGES=workspace.stage_count,
        BLOCK=triton.next_power_of_2(workspace.stage_count),
    )
    _count_program_ids_kernel[
        (
            _rvq_program_count(document_count, 1),
            workspace.stage_count,
        )
    ](
        stage_ids,
        active_stage_counts,
        entropy_counts,
        DOCUMENTS=document_count,
        STAGES=workspace.stage_count,
        CODEBOOK_SIZE=workspace.codebook_size,
    )
    _program_entropy_kernel[(workspace.stage_count,)](
        entropy_counts,
        entropy_bits,
        DOCUMENTS=document_count,
        CODEBOOK_SIZE=workspace.codebook_size,
        BLOCK=triton.next_power_of_2(workspace.codebook_size),
    )
    return (
        token_ids[: document_count * workspace.stage_count],
        token_offsets[: document_count + 1],
        entropy_bits,
    )



__all__ = ["publish_counted_epsilon_ztc_program_statistics"]
