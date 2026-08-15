"""Flat sparse coefficient token and learned-route tensor programs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .analytic_sparse_haar import PackedSparseHaarCoefficients
from .sparse_metadata_triton import (
    SparseNormalizationMetadataWorkspace,
    allocate_sparse_normalization_metadata_workspace,
    prepare_sparse_normalization_metadata_tensors,
)


@dataclass(slots=True)
class SparseCoefficientTokenBatch:
    """One flat physical coefficient row per DNN content token."""

    values: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    logical_row_count: torch.Tensor
    input_scales: torch.Tensor
    document_scale_input_scales: torch.Tensor
    scale_document_offsets: torch.Tensor
    content_document_offsets: torch.Tensor
    source_to_sequence: torch.Tensor
    sequence_index_base: int
    sequence_scale_ids: torch.Tensor
    sequence_ordinals: torch.Tensor
    document_scale_counts: torch.Tensor

    @property
    def row_count(self) -> int:
        return self.values.shape[0]


@dataclass(slots=True)
class SparseCoefficientTokenWorkspace:
    """Caller-owned counted placement and normalization arenas."""

    row_capacity: int
    document_capacity: int
    scale_capacity: int
    values: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    content_document_offsets: torch.Tensor
    scale_document_prefixes: torch.Tensor
    input_scales: torch.Tensor
    document_scale_input_scales: torch.Tensor
    source_to_sequence: torch.Tensor
    sequence_scale_ids: torch.Tensor
    sequence_ordinals: torch.Tensor
    streaming_content_document_offsets: torch.Tensor
    streaming_source_to_sequence: torch.Tensor
    streaming_sequence_scale_ids: torch.Tensor
    streaming_sequence_ordinals: torch.Tensor
    streaming_logical_row_count: torch.Tensor
    normalization_metadata: SparseNormalizationMetadataWorkspace


@dataclass(slots=True)
class SparseTreeRoute:
    """One flat exact breadth-first successor program."""

    successor_masks: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    logical_row_count: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor
    root_capacities: torch.Tensor


@dataclass(slots=True)
class SparseTreeExecution:
    """One flat learned-route execution and document-major sequence geometry."""

    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    logical_row_count: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor
    content_document_offsets: torch.Tensor
    source_to_sequence: torch.Tensor
    sequence_index_base: int
    sequence_scale_ids: torch.Tensor
    sequence_ordinals: torch.Tensor


@triton.jit(do_not_specialize=["scale_count"])
def _prepare_sparse_coefficient_document_layout_kernel(
    scale_count,
    scale_document_offsets,
    scale_squared_sums,
    scale_nonzero_counts,
    content_document_offsets,
    scale_document_prefixes,
    document_scale_input_scales,
    document_scale_counts,
    OFFSET_SCALE_STRIDE: tl.constexpr,
    SQUARED_DOCUMENT_STRIDE: tl.constexpr,
    SQUARED_SCALE_STRIDE: tl.constexpr,
    NONZERO_DOCUMENT_STRIDE: tl.constexpr,
    NONZERO_SCALE_STRIDE: tl.constexpr,
    PREFIX_SCALE_STRIDE: tl.constexpr,
    SCALE_INPUT_DOCUMENT_STRIDE: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    scale = tl.arange(0, SCALE_BLOCK)
    live = (document < DOCUMENTS) & (scale < scale_count)
    start = tl.load(
        scale_document_offsets + scale * OFFSET_SCALE_STRIDE + document,
        mask=live,
        other=0,
    )
    stop = tl.load(
        scale_document_offsets + scale * OFFSET_SCALE_STRIDE + document + 1,
        mask=live,
        other=0,
    )
    count = stop - start
    scale_prefix = tl.cumsum(count, axis=0) - count
    tl.store(
        scale_document_prefixes + scale * PREFIX_SCALE_STRIDE + document,
        scale_prefix,
        mask=live,
    )
    squared = tl.load(
        scale_squared_sums
        + document * SQUARED_DOCUMENT_STRIDE
        + scale * SQUARED_SCALE_STRIDE,
        mask=live,
        other=0.0,
    ).to(tl.float32)
    valid = tl.load(
        scale_nonzero_counts
        + document * NONZERO_DOCUMENT_STRIDE
        + scale * NONZERO_SCALE_STRIDE,
        mask=live,
        other=0,
    ).to(tl.float32)
    has_scale = live & (valid > 0.0) & (squared > 0.0)
    reciprocal_rms = tl.sqrt(
        valid / tl.maximum(squared, 1.1754943508222875e-38)
    )
    input_scale = tl.where(has_scale, reciprocal_rms, 1.0)
    tl.store(
        document_scale_input_scales
        + document * SCALE_INPUT_DOCUMENT_STRIDE
        + scale,
        input_scale,
        mask=live,
    )
    tl.store(
        content_document_offsets + document,
        tl.sum(count, axis=0),
        mask=document < DOCUMENTS,
    )



@triton.jit
def _sparse_document_offsets_kernel(
    content_document_offsets,
    DOCUMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    count = tl.load(content_document_offsets + document, mask=live, other=0)
    prefix = tl.cumsum(count, axis=0) - count
    tl.store(content_document_offsets + document, prefix, mask=live)
    tl.store(
        content_document_offsets + DOCUMENTS + document,
        tl.sum(count, axis=0),
        mask=document == 0,
    )


@triton.jit
def _streaming_prefix_document_layout_kernel(
    scale_count,
    minimum_stream_scale,
    scale_document_offsets,
    content_document_offsets,
    logical_row_count,
    SCALE_DOCUMENT_STRIDE: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_BLOCK: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
):
    document = tl.arange(0, DOCUMENT_BLOCK)
    scale = tl.arange(0, SCALE_BLOCK)
    live_document = document < DOCUMENTS
    live_scale = (scale < scale_count) & (scale < minimum_stream_scale)
    starts = tl.load(
        scale_document_offsets
        + scale[:, None] * SCALE_DOCUMENT_STRIDE
        + document[None, :],
        mask=live_scale[:, None] & live_document[None, :],
        other=0,
    )
    stops = tl.load(
        scale_document_offsets
        + scale[:, None] * SCALE_DOCUMENT_STRIDE
        + document[None, :]
        + 1,
        mask=live_scale[:, None] & live_document[None, :],
        other=0,
    )
    counts = tl.sum(stops - starts, axis=0)
    inclusive = tl.cumsum(counts, axis=0)
    tl.store(
        content_document_offsets + document,
        inclusive - counts,
        mask=live_document,
    )
    tl.store(
        content_document_offsets + DOCUMENTS,
        tl.sum(counts, axis=0),
        mask=document == 0,
    )
    tl.store(
        logical_row_count,
        tl.sum(counts, axis=0),
        mask=document == 0,
    )


@triton.jit(
    do_not_specialize=["row_capacity"],
    do_not_specialize_on_alignment=["row_capacity"],
)
def _streaming_prefix_sequence_layout_kernel(
    document_ids,
    scale_ids,
    ordinals,
    full_logical_row_count,
    streaming_logical_row_count,
    scale_document_offsets,
    scale_document_prefixes,
    content_document_offsets,
    source_to_sequence,
    sequence_scale_ids,
    sequence_ordinals,
    row_capacity,
    SCALE_DOCUMENT_STRIDE: tl.constexpr,
    SCALE_PREFIX_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    terminal = tl.minimum(
        tl.load(full_logical_row_count),
        tl.load(streaming_logical_row_count),
    )
    live = (row < row_capacity) & (row < terminal)
    document = tl.load(document_ids + row, mask=live, other=0).to(tl.int64)
    scale = tl.load(scale_ids + row, mask=live, other=0).to(tl.int64)
    ordinal = tl.load(ordinals + row, mask=live, other=0)
    scale_document_index = scale * SCALE_DOCUMENT_STRIDE + document
    local = row - tl.load(
        scale_document_offsets + scale_document_index,
        mask=live,
        other=0,
    ).to(tl.int64)
    sequence = (
        tl.load(content_document_offsets + document, mask=live, other=0)
        + tl.load(
            scale_document_prefixes + scale * SCALE_PREFIX_STRIDE + document,
            mask=live,
            other=0,
        )
        + local
    ).to(tl.int64)
    tl.store(source_to_sequence + row, sequence, mask=live)
    tl.store(sequence_scale_ids + sequence, scale, mask=live)
    tl.store(sequence_ordinals + sequence, ordinal, mask=live)


@triton.jit(
    do_not_specialize=["row_capacity"],
    do_not_specialize_on_alignment=["row_capacity"],
)
def _prepare_sparse_coefficient_token_rows_kernel(
    document_ids,
    scale_ids,
    ordinals,
    logical_row_count,
    scale_document_offsets,
    content_document_offsets,
    scale_document_prefix,
    document_scale_input_scales,
    input_scales,
    source_to_sequence,
    sequence_scale_ids,
    sequence_ordinals,
    row_capacity,
    scale_document_stride,
    scale_prefix_stride,
    document_scale_stride,
    DOCUMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = (row < row_capacity) & (row < tl.load(logical_row_count))
    document = tl.load(document_ids + row, mask=live, other=0).to(tl.int64)
    scale = tl.load(scale_ids + row, mask=live, other=0).to(tl.int64)
    ordinal = tl.load(ordinals + row, mask=live, other=0)
    scale_document_index = scale * scale_document_stride + document
    local = row - tl.load(
        scale_document_offsets + scale_document_index,
        mask=live,
        other=0,
    ).to(tl.int64)
    sequence = (
        tl.load(content_document_offsets + document, mask=live, other=0)
        + tl.load(
            scale_document_prefix + scale * scale_prefix_stride + document,
            mask=live,
            other=0,
        )
        + local
    ).to(tl.int64)
    scale_value = tl.load(
        document_scale_input_scales + document * document_scale_stride + scale,
        mask=live,
        other=1.0,
    )
    tl.store(input_scales + row, scale_value, mask=live)
    tl.store(source_to_sequence + row, sequence, mask=live)
    tl.store(sequence_scale_ids + sequence, scale, mask=live)
    tl.store(sequence_ordinals + sequence, ordinal, mask=live)


@triton.jit
def _copy_sparse_coefficient_prefix_kernel(
    source_values,
    source_document_ids,
    source_scale_ids,
    source_ordinals,
    source_valid_counts,
    source_significant,
    source_successor_masks,
    logical_row_count,
    output_values,
    output_document_ids,
    output_scale_ids,
    output_ordinals,
    output_valid_counts,
    output_significant,
    output_successor_masks,
    ROW_CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    live_rows = rows < tl.minimum(tl.load(logical_row_count), ROW_CAPACITY)
    live_columns = columns < WIDTH
    tl.store(
        output_values + rows[:, None] * WIDTH + columns[None, :],
        tl.load(
            source_values + rows[:, None] * WIDTH + columns[None, :],
            mask=live_rows[:, None] & live_columns[None, :],
            other=0.0,
        ),
        mask=live_rows[:, None] & live_columns[None, :],
    )
    publish_row = live_rows & (tl.program_id(1) == 0)
    tl.store(
        output_document_ids + rows,
        tl.load(source_document_ids + rows, mask=publish_row, other=0),
        mask=publish_row,
    )
    tl.store(
        output_scale_ids + rows,
        tl.load(source_scale_ids + rows, mask=publish_row, other=0),
        mask=publish_row,
    )
    tl.store(
        output_ordinals + rows,
        tl.load(source_ordinals + rows, mask=publish_row, other=0),
        mask=publish_row,
    )
    tl.store(
        output_valid_counts + rows,
        tl.load(source_valid_counts + rows, mask=publish_row, other=0),
        mask=publish_row,
    )
    tl.store(
        output_significant + rows,
        tl.load(source_significant + rows, mask=publish_row, other=0),
        mask=publish_row,
    )
    tl.store(
        output_successor_masks + rows,
        tl.load(source_successor_masks + rows, mask=publish_row, other=0),
        mask=publish_row,
    )


def allocate_sparse_coefficient_token_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    document_capacity: int,
    scale_capacity: int,
    metadata_descriptor_width: int,
    minimum_stream_scale: int,
) -> SparseCoefficientTokenWorkspace:
    """Allocate one reusable counted coefficient-token arena."""

    device = reference.device
    return SparseCoefficientTokenWorkspace(
        row_capacity=row_capacity,
        document_capacity=document_capacity,
        scale_capacity=scale_capacity,
        values=torch.empty(
            row_capacity,
            reference.shape[1],
            dtype=reference.dtype,
            device=device,
        ),
        document_ids=torch.empty(row_capacity, dtype=torch.int64, device=device),
        scale_ids=torch.empty(row_capacity, dtype=torch.int64, device=device),
        ordinals=torch.empty(row_capacity, dtype=torch.int64, device=device),
        valid_counts=torch.empty(row_capacity, dtype=torch.int64, device=device),
        significant=torch.empty(row_capacity, dtype=torch.bool, device=device),
        successor_masks=torch.empty(row_capacity, dtype=torch.uint8, device=device),
        content_document_offsets=torch.empty(
            document_capacity + 1,
            dtype=torch.int64,
            device=device,
        ),
        scale_document_prefixes=torch.empty(
            scale_capacity,
            document_capacity,
            dtype=torch.int64,
            device=device,
        ),
        input_scales=torch.empty(
            row_capacity,
            1,
            dtype=torch.float32,
            device=device,
        ),
        document_scale_input_scales=torch.empty(
            document_capacity,
            scale_capacity,
            dtype=torch.float32,
            device=device,
        ),
        source_to_sequence=torch.empty(
            row_capacity,
            dtype=torch.int64,
            device=device,
        ),
        sequence_scale_ids=torch.empty(
            row_capacity,
            dtype=torch.int64,
            device=device,
        ),
        sequence_ordinals=torch.empty(
            row_capacity,
            dtype=torch.int64,
            device=device,
        ),
        streaming_content_document_offsets=torch.empty(
            document_capacity + 1,
            dtype=torch.int64,
            device=device,
        ),
        streaming_source_to_sequence=torch.empty(
            row_capacity,
            dtype=torch.int64,
            device=device,
        ),
        streaming_sequence_scale_ids=torch.empty(
            row_capacity,
            dtype=torch.int64,
            device=device,
        ),
        streaming_sequence_ordinals=torch.empty(
            row_capacity,
            dtype=torch.int64,
            device=device,
        ),
        streaming_logical_row_count=torch.empty(
            (), dtype=torch.int64, device=device
        ),
        normalization_metadata=(
            allocate_sparse_normalization_metadata_workspace(
                reference,
                document_capacity=document_capacity,
                descriptor_width=metadata_descriptor_width,
            )
        ),
    )


def _sparse_coefficient_token_publication(
    coefficients: PackedSparseHaarCoefficients,
    workspace: SparseCoefficientTokenWorkspace,
    document_count: int,
    scale_count: int,
) -> SparseCoefficientTokenBatch:
    row_capacity = coefficients.values.shape[0]
    return SparseCoefficientTokenBatch(
        values=workspace.values[:row_capacity],
        document_ids=workspace.document_ids[:row_capacity],
        scale_ids=workspace.scale_ids[:row_capacity],
        ordinals=workspace.ordinals[:row_capacity],
        valid_counts=workspace.valid_counts[:row_capacity],
        significant=workspace.significant[:row_capacity],
        successor_masks=workspace.successor_masks[:row_capacity],
        logical_row_count=coefficients.logical_row_count,
        input_scales=workspace.input_scales[:row_capacity],
        document_scale_input_scales=(
            workspace.document_scale_input_scales[:document_count, :scale_count]
        ),
        scale_document_offsets=coefficients.scale_document_offsets,
        content_document_offsets=(
            workspace.content_document_offsets[: document_count + 1]
        ),
        source_to_sequence=workspace.source_to_sequence[:row_capacity],
        sequence_index_base=0,
        sequence_scale_ids=workspace.sequence_scale_ids[:row_capacity],
        sequence_ordinals=workspace.sequence_ordinals[:row_capacity],
        document_scale_counts=coefficients.document_scale_counts,
    )


def prepare_sparse_coefficient_tokens(
    coefficients: PackedSparseHaarCoefficients,
    workspace: SparseCoefficientTokenWorkspace,
    *,
    scale_normalization_fractional_bits: int,
    normalization_metadata_row_tag: int,
    minimum_stream_scale: int,
) -> SparseCoefficientTokenBatch:
    """Fill one caller-owned counted token arena without eager intermediates."""

    row_count = coefficients.values.shape[0]
    document_count = coefficients.document_scale_counts.shape[0]
    scale_count = coefficients.ground_truth_scale_squared_sums.shape[1]
    if (
        row_count > workspace.row_capacity
        or document_count > workspace.document_capacity
        or scale_count > workspace.scale_capacity
    ):
        raise RuntimeError(
            "sparse coefficient token workspace requires outer high-water growth"
        )
    document_block = max(
        2, triton.next_power_of_2(workspace.document_capacity)
    )
    metadata_width = workspace.normalization_metadata.descriptor_width
    _copy_sparse_coefficient_prefix_kernel[
        (
            triton.cdiv(workspace.row_capacity, 128),
            triton.cdiv(coefficients.values.shape[1], 32),
        )
    ](
        coefficients.values,
        coefficients.document_ids,
        coefficients.scale_ids,
        coefficients.ordinals,
        coefficients.valid_counts,
        coefficients.significant,
        coefficients.successor_masks,
        coefficients.logical_row_count,
        workspace.values,
        workspace.document_ids,
        workspace.scale_ids,
        workspace.ordinals,
        workspace.valid_counts,
        workspace.significant,
        workspace.successor_masks,
        ROW_CAPACITY=workspace.row_capacity,
        WIDTH=coefficients.values.shape[1],
        ROW_BLOCK=128,
        COLUMN_BLOCK=32,
    )
    _prepare_sparse_coefficient_document_layout_kernel[(document_count,)](
        scale_count,
        coefficients.scale_document_offsets,
        coefficients.ground_truth_scale_squared_sums,
        coefficients.ground_truth_scale_nonzero_counts,
        workspace.content_document_offsets,
        workspace.scale_document_prefixes,
        workspace.document_scale_input_scales,
        coefficients.document_scale_counts,
        OFFSET_SCALE_STRIDE=coefficients.scale_document_offsets.stride(0),
        SQUARED_DOCUMENT_STRIDE=(
            coefficients.ground_truth_scale_squared_sums.stride(0)
        ),
        SQUARED_SCALE_STRIDE=(
            coefficients.ground_truth_scale_squared_sums.stride(1)
        ),
        NONZERO_DOCUMENT_STRIDE=(
            coefficients.ground_truth_scale_nonzero_counts.stride(0)
        ),
        NONZERO_SCALE_STRIDE=(
            coefficients.ground_truth_scale_nonzero_counts.stride(1)
        ),
        PREFIX_SCALE_STRIDE=workspace.scale_document_prefixes.stride(0),
        SCALE_INPUT_DOCUMENT_STRIDE=(
            workspace.document_scale_input_scales.stride(0)
        ),
        DOCUMENTS=document_count,
        SCALE_BLOCK=triton.next_power_of_2(workspace.scale_capacity),
    )
    prepare_sparse_normalization_metadata_tensors(
        workspace.document_scale_input_scales[:document_count, :scale_count],
        coefficients.document_scale_counts,
        descriptor_width=metadata_width,
        row_tag=normalization_metadata_row_tag,
        fractional_bits=scale_normalization_fractional_bits,
        workspace=workspace.normalization_metadata,
    )
    _sparse_document_offsets_kernel[(1,)](
        workspace.content_document_offsets,
        DOCUMENTS=document_count,
        BLOCK=document_block,
    )
    _prepare_sparse_coefficient_token_rows_kernel[
        (triton.cdiv(workspace.row_capacity, 256),)
    ](
        coefficients.document_ids,
        coefficients.scale_ids,
        coefficients.ordinals,
        coefficients.logical_row_count,
        coefficients.scale_document_offsets,
        workspace.content_document_offsets,
        workspace.scale_document_prefixes,
        workspace.document_scale_input_scales,
        workspace.input_scales,
        workspace.source_to_sequence,
        workspace.sequence_scale_ids,
        workspace.sequence_ordinals,
        workspace.row_capacity,
        coefficients.scale_document_offsets.stride(0),
        workspace.scale_document_prefixes.stride(0),
        workspace.document_scale_input_scales.stride(0),
        DOCUMENTS=document_count,
        BLOCK=256,
    )
    _streaming_prefix_document_layout_kernel[(1,)](
        scale_count,
        minimum_stream_scale,
        coefficients.scale_document_offsets,
        workspace.streaming_content_document_offsets,
        workspace.streaming_logical_row_count,
        SCALE_DOCUMENT_STRIDE=coefficients.scale_document_offsets.stride(0),
        DOCUMENTS=document_count,
        DOCUMENT_BLOCK=triton.next_power_of_2(workspace.document_capacity),
        SCALE_BLOCK=triton.next_power_of_2(workspace.scale_capacity),
    )
    _streaming_prefix_sequence_layout_kernel[
        (triton.cdiv(workspace.row_capacity, 256),)
    ](
        coefficients.document_ids,
        coefficients.scale_ids,
        coefficients.ordinals,
        coefficients.logical_row_count,
        workspace.streaming_logical_row_count,
        coefficients.scale_document_offsets,
        workspace.scale_document_prefixes,
        workspace.streaming_content_document_offsets,
        workspace.streaming_source_to_sequence,
        workspace.streaming_sequence_scale_ids,
        workspace.streaming_sequence_ordinals,
        workspace.row_capacity,
        SCALE_DOCUMENT_STRIDE=coefficients.scale_document_offsets.stride(0),
        SCALE_PREFIX_STRIDE=workspace.scale_document_prefixes.stride(0),
        BLOCK=256,
    )
    return _sparse_coefficient_token_publication(
        coefficients,
        workspace,
        document_count,
        scale_count,
    )


def sparse_tree_route_from_coefficients(
    coefficients: PackedSparseHaarCoefficients,
) -> SparseTreeRoute:
    """Bind the source's flat exact topology without regrouping rows."""

    return SparseTreeRoute(
        successor_masks=coefficients.successor_masks,
        logical_row_count=coefficients.logical_row_count,
        document_ids=coefficients.document_ids,
        scale_ids=coefficients.scale_ids,
        ordinals=coefficients.ordinals,
        scale_offsets=coefficients.scale_offsets,
        scale_document_offsets=coefficients.scale_document_offsets,
        root_capacities=coefficients.scale_capacities[:, 0],
    )


__all__ = [
    "SparseCoefficientTokenBatch",
    "SparseCoefficientTokenWorkspace",
    "SparseTreeRoute",
    "SparseTreeExecution",
    "allocate_sparse_coefficient_token_workspace",
    "prepare_sparse_coefficient_tokens",
    "sparse_tree_route_from_coefficients",
]
