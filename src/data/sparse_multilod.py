"""Flat sparse coefficient token and learned-route tensor programs."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .analytic_sparse_haar import PackedSparseHaarCoefficients


@dataclass(slots=True)
class SparseCoefficientTokenLayout:
    """Flat source-to-document-major placement and normalization tensors."""

    content_document_offsets: torch.Tensor
    source_to_sequence: torch.Tensor
    input_scales: torch.Tensor
    document_scale_input_scales: torch.Tensor
    sequence_scale_ids: torch.Tensor
    sequence_ordinals: torch.Tensor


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


class SparseTreeRouteSample(NamedTuple):
    """Executed mixed policy plus supervision at every visited operand."""

    route: SparseTreeRoute
    successor_logits: torch.Tensor
    successor_targets: torch.Tensor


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
            scale_document_prefix + scale * DOCUMENTS + document,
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


def prepare_sparse_coefficient_tokens(
    coefficients: PackedSparseHaarCoefficients,
    *,
    scale_normalization_fractional_bits: int,
    layout: SparseCoefficientTokenLayout | None = None,
) -> SparseCoefficientTokenBatch:
    """Prepare one flat packed source in work proportional to retained rows."""

    device = coefficients.values.device
    row_count = coefficients.values.shape[0]
    document_count = coefficients.document_scale_counts.shape[0]
    if layout is None:
        squared = coefficients.ground_truth_scale_squared_sums
        valid = coefficients.ground_truth_scale_valid_counts.to(squared.dtype)
        reciprocal_rms = torch.where(
            valid.gt(0) & squared.gt(0),
            (valid / squared.clamp_min(torch.finfo(squared.dtype).tiny)).sqrt(),
            torch.ones_like(squared),
        )
        quantization = 1 << scale_normalization_fractional_bits
        document_scale_input_scales = torch.exp2(
            torch.round(reciprocal_rms.log2() * quantization) / quantization
        ).contiguous()
        scale_document_counts = coefficients.scale_document_offsets.diff(1)
        document_counts = scale_document_counts.sum(0)
        content_document_offsets = torch.cat(
            (document_counts.new_zeros(1), document_counts.cumsum(0))
        )
        scale_document_prefix = (
            scale_document_counts.cumsum(0) - scale_document_counts
        ).contiguous()
        input_scales = torch.empty(
            row_count,
            1,
            dtype=document_scale_input_scales.dtype,
            device=device,
        )
        source_to_sequence = torch.empty_like(coefficients.document_ids)
        sequence_scale_ids = torch.empty_like(coefficients.scale_ids)
        sequence_ordinals = torch.empty_like(coefficients.ordinals)
        _prepare_sparse_coefficient_token_rows_kernel[
            (triton.cdiv(row_count, 256),)
        ](
            coefficients.document_ids,
            coefficients.scale_ids,
            coefficients.ordinals,
            coefficients.logical_row_count,
            coefficients.scale_document_offsets,
            content_document_offsets,
            scale_document_prefix,
            document_scale_input_scales,
            input_scales,
            source_to_sequence,
            sequence_scale_ids,
            sequence_ordinals,
            row_count,
            coefficients.scale_document_offsets.stride(0),
            document_scale_input_scales.stride(0),
            DOCUMENTS=document_count,
            BLOCK=256,
        )
    else:
        content_document_offsets = layout.content_document_offsets
        source_to_sequence = layout.source_to_sequence
        input_scales = layout.input_scales
        document_scale_input_scales = layout.document_scale_input_scales
        sequence_scale_ids = layout.sequence_scale_ids
        sequence_ordinals = layout.sequence_ordinals
    return SparseCoefficientTokenBatch(
        values=coefficients.values,
        document_ids=coefficients.document_ids,
        scale_ids=coefficients.scale_ids,
        ordinals=coefficients.ordinals,
        valid_counts=coefficients.valid_counts,
        significant=coefficients.significant,
        successor_masks=coefficients.successor_masks,
        logical_row_count=coefficients.logical_row_count,
        input_scales=input_scales,
        document_scale_input_scales=document_scale_input_scales,
        scale_document_offsets=coefficients.scale_document_offsets,
        content_document_offsets=content_document_offsets,
        source_to_sequence=source_to_sequence,
        sequence_index_base=0,
        sequence_scale_ids=sequence_scale_ids,
        sequence_ordinals=sequence_ordinals,
        document_scale_counts=coefficients.document_scale_counts,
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
    "SparseCoefficientTokenLayout",
    "SparseTreeRoute",
    "SparseTreeExecution",
    "SparseTreeRouteSample",
    "prepare_sparse_coefficient_tokens",
    "sparse_tree_route_from_coefficients",
]
