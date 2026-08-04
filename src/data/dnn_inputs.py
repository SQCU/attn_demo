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
    EncoderCoefficientExecution,
    EncoderCoefficientStream,
)
from .field_document_metadata import PackedMetadataTokenPrefix
from .frame_header import FRAME_HEADER_TOKEN_COUNT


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
class PreparedFieldTokenInput:
    """Variable metadata-prefix/content rows consumed by a causal DNN.

    Semantic field geometry exists only in ``metadata_token_ids``. Positions,
    active lanes, derived scale indices, validity, and offsets are execution
    geometry and are never embedded as an additional description of the
    document. ``attention.positions`` are gapless token ordinals in the public
    sequence; gapped Morton coefficient addresses never become token RoPE
    positions.
    """

    metadata_token_ids: torch.Tensor
    content_values: torch.Tensor
    metadata_rows: torch.Tensor
    attention: PackedAttentionExecution
    content_state_indices: torch.Tensor
    content_offsets: torch.Tensor
    content_execution: PackedAttentionExecution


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
) -> PreparedEncoderInput:
    """Prepare one token opportunity at every coefficient sequence row."""

    coefficient_rows, coefficient_attention, _ = _prepared_rows(
        coefficients.document_offsets,
        coefficients.layout_coordinates,
        coefficients.bricks.shape[0],
    )
    token_offsets = coefficients.document_offsets
    token_counts = token_offsets.diff()
    opportunity_layout = torch.cat(
        (
            coefficients.layout_coordinates,
            token_counts.to(torch.float32).log2()[:, None],
        ),
        dim=-1,
    )
    opportunity_rows, token_execution, _ = _prepared_rows(
        token_offsets,
        opportunity_layout,
        coefficients.bricks.shape[0],
        ordinal_offset=FRAME_HEADER_TOKEN_COUNT,
    )
    return PreparedEncoderInput(
        coefficient_values=coefficients.bricks,
        coefficient_rows=coefficient_rows,
        coefficient_attention=coefficient_attention,
        opportunity_rows=opportunity_rows,
        token_offsets=token_offsets,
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


def prepare_field_token_input(
    content_values: torch.Tensor,
    content_offsets: torch.Tensor,
    metadata: PackedMetadataTokenPrefix,
) -> PreparedFieldTokenInput:
    """Prepare a literal variable-length metadata prefix plus content rows."""

    metadata_counts = metadata.document_offsets.diff()
    content_counts = content_offsets.diff()
    framed_counts = metadata_counts + content_counts
    framed_offsets = torch.cat(
        (
            framed_counts.new_zeros(1),
            framed_counts.cumsum(0),
        )
    )
    output_size = int(framed_offsets[-1])
    physical_rows = torch.arange(
        output_size,
        dtype=torch.int64,
        device=content_values.device,
    )
    document_ids = torch.searchsorted(
        framed_offsets[1:],
        physical_rows,
        right=True,
    )
    local_ordinals = physical_rows - framed_offsets[:-1].index_select(
        0,
        document_ids,
    )
    per_row_metadata_counts = metadata_counts.index_select(0, document_ids)
    metadata_rows = local_ordinals < per_row_metadata_counts
    metadata_positions = (
        metadata.document_offsets[:-1].index_select(0, document_ids)
        + local_ordinals.clamp(max=per_row_metadata_counts - 1)
    )
    content_indices = (
        content_offsets[:-1].index_select(0, document_ids)
        + (local_ordinals - per_row_metadata_counts).clamp(min=0)
    ).clamp(max=content_values.shape[0] - 1)
    content_physical_rows = torch.arange(
        content_values.shape[0],
        dtype=torch.int64,
        device=content_values.device,
    )
    content_document_ids = torch.searchsorted(
        content_offsets[1:],
        content_physical_rows,
        right=True,
    )
    content_local_ordinals = (
        content_physical_rows
        - content_offsets[:-1].index_select(0, content_document_ids)
    )
    content_state_indices = (
        framed_offsets[:-1].index_select(0, content_document_ids)
        + metadata_counts.index_select(0, content_document_ids)
        + content_local_ordinals
    )
    content_execution = PackedAttentionExecution(
        document_offsets=content_offsets,
        positions=content_local_ordinals,
        active_lanes=torch.ones_like(
            content_physical_rows,
            dtype=torch.bool,
        ),
    )
    return PreparedFieldTokenInput(
        metadata_token_ids=metadata.token_ids.index_select(
            0,
            metadata_positions,
        ),
        content_values=content_values.index_select(0, content_indices),
        metadata_rows=metadata_rows,
        attention=PackedAttentionExecution(
            document_offsets=framed_offsets,
            positions=local_ordinals,
            active_lanes=torch.ones_like(physical_rows, dtype=torch.bool),
        ),
        content_state_indices=content_state_indices,
        content_offsets=content_offsets,
        content_execution=content_execution,
    )


__all__ = [
    "EmbeddingRows",
    "PackedAttentionExecution",
    "PreparedEncoderInput",
    "PreparedFieldTokenInput",
    "PreparedFramedTokenInput",
    "prepare_encoder_input",
    "prepare_field_token_input",
    "prepare_framed_token_input",
]
