"""Prepared tensor contracts at the data-to-DNN boundary.

Serialization and task code own document membership, local ordinals, framing,
row gathers, and fixed-capacity occupancy.  DNN modules consume the tensors
defined here without reconstructing any of those meanings from shapes or
offsets.

``PackedAttentionExecution`` is not part of a serialized image document.  It
is accelerator execution state, analogous to packed attention metadata or a
paged KV-cache descriptor.  Its active-lane tensor is admitted only to
attention/masking and readback operations; it is never embedded as a feature.
"""

from dataclasses import dataclass

import torch

from .coefficients import (
    CoefficientExecutionCapacity,
    CoefficientGeometry,
    EncoderCoefficientExecution,
    EncoderCoefficientStream,
)
from .frame_header import FRAME_HEADER_TOKEN_COUNT
from .tokens import PackedTokenSchedule


@dataclass(frozen=True)
class EmbeddingRows:
    """Per-row public coordinates ready for a learned embedding module."""

    local_ordinals: torch.Tensor
    layout_features: torch.Tensor


@dataclass(frozen=True)
class PackedAttentionExecution:
    """Packed attention geometry for one preallocated execution buffer."""

    document_offsets: torch.Tensor
    positions: torch.Tensor
    active_lanes: torch.Tensor


@dataclass(frozen=True)
class PreparedEncoderInput:
    """All tensors consumed by the coefficient encoder."""

    coefficient_values: torch.Tensor
    coefficient_rows: EmbeddingRows
    coefficient_attention: PackedAttentionExecution
    readout_indices: torch.Tensor
    opportunity_rows: EmbeddingRows
    token_offsets: torch.Tensor
    token_execution: PackedAttentionExecution


@dataclass(frozen=True)
class PreparedFramedTokenInput:
    """Header/content rows and execution geometry consumed by a decoder."""

    header_token_ids: torch.Tensor
    content_values: torch.Tensor
    header_rows: torch.Tensor
    embedding_rows: EmbeddingRows
    attention: PackedAttentionExecution
    content_state_indices: torch.Tensor
    content_offsets: torch.Tensor
    content_execution: PackedAttentionExecution


@dataclass(frozen=True)
class PreparedCoefficientDestinations:
    """Public coefficient-address rows and their sparse-write framing."""

    embedding_rows: EmbeddingRows
    document_offsets: torch.Tensor
    document_counts: torch.Tensor
    output_size: int


@dataclass(frozen=True)
class PreparedCausalDecoderSequence:
    """Packed header, code, and coefficient-query decoder transaction.

    Each document is serialized as its four public header rows, its available
    categorical-code rows, and then its Morton-ordered coefficient-query rows.
    The DNN consumes only these gather maps and ordinary packed causal-attention
    geometry; document parsing and physical-capacity layout stay in the data
    preparation layer.
    """

    attention: PackedAttentionExecution
    token_source_indices: torch.Tensor
    destination_source_indices: torch.Tensor
    token_rows: torch.Tensor
    content_state_indices: torch.Tensor
    destination_state_indices: torch.Tensor
    destination_active_lanes: torch.Tensor


@dataclass(frozen=True)
class PreparedDecoderInput:
    """Complete prepared tensor input shared by decoder implementations."""

    tokens: PreparedFramedTokenInput
    destinations: PreparedCoefficientDestinations
    causal_sequence: PreparedCausalDecoderSequence


def _prepared_rows(
    document_offsets: torch.Tensor,
    layout_features: torch.Tensor,
    output_size: int,
    *,
    ordinal_offset: int = 0,
) -> tuple[EmbeddingRows, PackedAttentionExecution, torch.Tensor]:
    physical_rows = torch.arange(
        output_size,
        dtype=torch.int64,
        device=document_offsets.device,
    )
    active_lanes = physical_rows < document_offsets[-1]
    document_ids = torch.searchsorted(
        document_offsets[1:].to(torch.int64),
        physical_rows,
        right=True,
    ).clamp(max=layout_features.shape[0] - 1)
    local_ordinals = (
        physical_rows
        - document_offsets[:-1].to(torch.int64).index_select(
            0,
            document_ids,
        )
        + ordinal_offset
    )
    rows = EmbeddingRows(
        local_ordinals=local_ordinals,
        layout_features=layout_features.index_select(0, document_ids),
    )
    execution = PackedAttentionExecution(
        document_offsets=document_offsets,
        positions=local_ordinals,
        active_lanes=active_lanes,
    )
    return rows, execution, document_ids


def prepare_encoder_input(
    coefficients: EncoderCoefficientStream | EncoderCoefficientExecution,
    schedule: PackedTokenSchedule,
) -> PreparedEncoderInput:
    """Prepare coefficient and token-opportunity rows outside the encoder."""

    coefficient_rows, coefficient_attention, _ = _prepared_rows(
        coefficients.document_offsets,
        coefficients.layout_coordinates,
        coefficients.bricks.shape[0],
    )
    token_counts = schedule.token_offsets.diff()
    opportunity_layout = torch.cat(
        (
            coefficients.layout_coordinates,
            token_counts.to(torch.float32).log2()[:, None],
        ),
        dim=-1,
    )
    opportunity_rows, token_execution, _ = _prepared_rows(
        schedule.token_offsets,
        opportunity_layout,
        schedule.encoder_readout_indices.shape[0],
        ordinal_offset=FRAME_HEADER_TOKEN_COUNT,
    )
    return PreparedEncoderInput(
        coefficient_values=coefficients.bricks,
        coefficient_rows=coefficient_rows,
        coefficient_attention=coefficient_attention,
        readout_indices=schedule.encoder_readout_indices,
        opportunity_rows=opportunity_rows,
        token_offsets=schedule.token_offsets,
        token_execution=token_execution,
    )


def prepare_framed_token_input(
    content_values: torch.Tensor,
    content_offsets: torch.Tensor,
    header_token_ids: torch.Tensor,
    declared_content_counts: torch.Tensor,
    layout_features: torch.Tensor,
) -> PreparedFramedTokenInput:
    """Prepare the ordered four-token header and content rows for a DNN."""

    content_counts = content_offsets.diff()
    framed_counts = content_counts + FRAME_HEADER_TOKEN_COUNT
    framed_offsets = torch.cat(
        (
            framed_counts.new_zeros(1),
            framed_counts.cumsum(0),
        )
    )
    opportunity_layout = torch.cat(
        (
            layout_features,
            declared_content_counts.to(torch.float32).log2()[:, None],
        ),
        dim=-1,
    )
    output_size = (
        content_values.shape[0]
        + FRAME_HEADER_TOKEN_COUNT * header_token_ids.shape[0]
    )
    embedding_rows, attention, framed_documents = _prepared_rows(
        framed_offsets,
        opportunity_layout,
        output_size,
    )
    framed_local = embedding_rows.local_ordinals
    header_positions = framed_local.clamp(
        min=0,
        max=FRAME_HEADER_TOKEN_COUNT - 1,
    )
    aligned_header_ids = header_token_ids[
        framed_documents,
        header_positions,
    ]
    content_indices = (
        content_offsets[:-1]
        .to(torch.int64)
        .index_select(0, framed_documents)
        + (framed_local - FRAME_HEADER_TOKEN_COUNT).clamp(min=0)
    ).clamp(max=content_values.shape[0] - 1)
    aligned_content_values = content_values.index_select(
        0,
        content_indices,
    )
    content_rows, content_execution, content_documents = _prepared_rows(
        content_offsets,
        layout_features,
        content_values.shape[0],
    )
    content_positions = torch.arange(
        content_values.shape[0],
        dtype=torch.int64,
        device=content_values.device,
    )
    content_state_indices = torch.where(
        content_execution.active_lanes,
        content_positions
        + FRAME_HEADER_TOKEN_COUNT * (content_documents + 1),
        torch.zeros_like(content_positions),
    )
    return PreparedFramedTokenInput(
        header_token_ids=aligned_header_ids,
        content_values=aligned_content_values,
        header_rows=(
            (framed_local < FRAME_HEADER_TOKEN_COUNT)
            & attention.active_lanes
        ),
        embedding_rows=embedding_rows,
        attention=attention,
        content_state_indices=content_state_indices,
        content_offsets=content_offsets,
        content_execution=content_execution,
    )


def prepare_coefficient_destinations(
    geometry: CoefficientGeometry,
    execution: CoefficientExecutionCapacity | None = None,
) -> PreparedCoefficientDestinations:
    """Prepare Morton-address rows for exact or capacity sparse writes."""

    if execution is None:
        document_offsets = geometry.document_offsets
        document_counts = geometry.document_offsets.diff()
        output_size = geometry.brick_count
    else:
        document_offsets = execution.document_offsets
        document_counts = execution.document_counts
        output_size = execution.brick_capacity
    rows, _, _ = _prepared_rows(
        document_offsets,
        geometry.layout_coordinates,
        output_size,
    )
    return PreparedCoefficientDestinations(
        embedding_rows=rows,
        document_offsets=document_offsets,
        document_counts=document_counts,
        output_size=output_size,
    )


def prepare_causal_decoder_sequence(
    tokens: PreparedFramedTokenInput,
    destinations: PreparedCoefficientDestinations,
) -> PreparedCausalDecoderSequence:
    """Serialize prepared decoder operands for ordinary causal self-attention."""

    token_document_offsets = tokens.attention.document_offsets
    token_document_counts = token_document_offsets.diff()
    destination_document_offsets = destinations.document_offsets
    sequence_document_counts = (
        token_document_counts + destinations.document_counts
    )
    sequence_document_offsets = torch.cat(
        (
            sequence_document_counts.new_zeros(1),
            sequence_document_counts.cumsum(0),
        )
    )
    sequence_capacity = (
        tokens.attention.active_lanes.shape[0] + destinations.output_size
    )
    sequence_rows = torch.arange(
        sequence_capacity,
        dtype=torch.int64,
        device=sequence_document_offsets.device,
    )
    sequence_active = sequence_rows < sequence_document_offsets[-1]
    sequence_documents = torch.searchsorted(
        sequence_document_offsets[1:].to(torch.int64),
        sequence_rows,
        right=True,
    ).clamp(max=sequence_document_counts.shape[0] - 1)
    sequence_local = (
        sequence_rows
        - sequence_document_offsets[:-1]
        .to(torch.int64)
        .index_select(0, sequence_documents)
    )
    aligned_token_counts = token_document_counts.to(torch.int64).index_select(
        0,
        sequence_documents,
    )
    token_rows = sequence_active & (sequence_local < aligned_token_counts)
    token_source_indices = (
        token_document_offsets[:-1]
        .to(torch.int64)
        .index_select(0, sequence_documents)
        + sequence_local.clamp(max=aligned_token_counts - 1)
    ).clamp(max=tokens.attention.active_lanes.shape[0] - 1)
    destination_source_indices = (
        destination_document_offsets[:-1]
        .to(torch.int64)
        .index_select(0, sequence_documents)
        + (sequence_local - aligned_token_counts).clamp(min=0)
    ).clamp(max=destinations.output_size - 1)

    content_rows = torch.arange(
        tokens.content_execution.active_lanes.shape[0],
        dtype=torch.int64,
        device=sequence_rows.device,
    )
    content_documents = torch.searchsorted(
        tokens.content_offsets[1:].to(torch.int64),
        content_rows,
        right=True,
    ).clamp(max=sequence_document_counts.shape[0] - 1)
    content_local = (
        content_rows
        - tokens.content_offsets[:-1]
        .to(torch.int64)
        .index_select(0, content_documents)
    )
    content_state_indices = (
        sequence_document_offsets[:-1]
        .to(torch.int64)
        .index_select(0, content_documents)
        + FRAME_HEADER_TOKEN_COUNT
        + content_local
    )
    content_state_indices = torch.where(
        tokens.content_execution.active_lanes,
        content_state_indices,
        torch.zeros_like(content_state_indices),
    )

    destination_rows = torch.arange(
        destinations.output_size,
        dtype=torch.int64,
        device=sequence_rows.device,
    )
    destination_documents = torch.searchsorted(
        destination_document_offsets[1:].to(torch.int64),
        destination_rows,
        right=True,
    ).clamp(max=sequence_document_counts.shape[0] - 1)
    destination_local = (
        destination_rows
        - destination_document_offsets[:-1]
        .to(torch.int64)
        .index_select(0, destination_documents)
    )
    destination_active = destination_local < destinations.document_counts.to(
        torch.int64
    ).index_select(0, destination_documents)
    destination_state_indices = (
        sequence_document_offsets[:-1]
        .to(torch.int64)
        .index_select(0, destination_documents)
        + token_document_counts.to(torch.int64).index_select(
            0,
            destination_documents,
        )
        + destination_local
    )
    destination_state_indices = torch.where(
        destination_active,
        destination_state_indices,
        torch.zeros_like(destination_state_indices),
    )
    return PreparedCausalDecoderSequence(
        attention=PackedAttentionExecution(
            document_offsets=sequence_document_offsets,
            positions=sequence_local,
            active_lanes=sequence_active,
        ),
        token_source_indices=token_source_indices,
        destination_source_indices=destination_source_indices,
        token_rows=token_rows,
        content_state_indices=content_state_indices,
        destination_state_indices=destination_state_indices,
        destination_active_lanes=destination_active,
    )


def prepare_decoder_input(
    tokens: PreparedFramedTokenInput,
    destinations: PreparedCoefficientDestinations,
) -> PreparedDecoderInput:
    """Bundle parsed operands with their ordinary causal serialization."""

    return PreparedDecoderInput(
        tokens=tokens,
        destinations=destinations,
        causal_sequence=prepare_causal_decoder_sequence(
            tokens,
            destinations,
        ),
    )


__all__ = [
    "EmbeddingRows",
    "PackedAttentionExecution",
    "PreparedCoefficientDestinations",
    "PreparedCausalDecoderSequence",
    "PreparedDecoderInput",
    "PreparedEncoderInput",
    "PreparedFramedTokenInput",
    "prepare_coefficient_destinations",
    "prepare_causal_decoder_sequence",
    "prepare_decoder_input",
    "prepare_encoder_input",
    "prepare_framed_token_input",
]
