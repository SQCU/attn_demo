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

from .field_document_metadata import PackedMetadataTokenPrefix


@dataclass(frozen=True)
class PackedAttentionExecution:
    """Packed attention geometry for one preallocated execution buffer."""

    document_offsets: torch.Tensor
    positions: torch.Tensor
    active_lanes: torch.Tensor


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
    "PackedAttentionExecution",
    "PreparedFieldTokenInput",
    "prepare_field_token_input",
]
