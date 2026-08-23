"""Tensor-only public packets crossing the spectral codec boundary."""

from typing import NamedTuple

import torch


class EncoderTensorPacket(NamedTuple):
    """Fixed-depth rows lowered to the shared channel-lane projection ABI."""

    values: torch.Tensor
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    coefficient_layout_geometry: torch.Tensor
    source_to_sequence: torch.Tensor
    scale_offsets: torch.Tensor
    logical_row_count: torch.Tensor
    content_document_offsets: torch.Tensor
    metadata_rvq_values: torch.Tensor
    metadata_rvq_document_row_offsets: torch.Tensor


class DecoderExecutionTensorPacket(NamedTuple):
    """Recovered fixed-depth geometry for channel-lane coefficient output."""

    document_offsets: torch.Tensor
    positions: torch.Tensor
    content_state_indices: torch.Tensor
    scale_sequence_indices: tuple[torch.Tensor, ...]
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    coefficient_layout_geometry: torch.Tensor
    source_to_sequence: torch.Tensor
    scale_offsets: torch.Tensor
    logical_row_count: torch.Tensor
    scale_storage_widths: tuple[int, ...]
    physical_row_width: int


__all__ = ["DecoderExecutionTensorPacket", "EncoderTensorPacket"]
