"""Dense reconstruction evidence from a sparse RVQ-prefixed decoder stream."""

from typing import NamedTuple

import torch

from src.data import PublicRouteDecoderExecutionTensorPacket

from .spectral_image_tokenizer_decoder import ContinuousSITDecoding


class PublicRouteContinuousSITEncoding(NamedTuple):
    """Literal metadata, an exact route prefix, and selected encoder latents."""

    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    routing_token_ids: torch.Tensor
    routing_document_offsets: torch.Tensor
    content_latents: torch.Tensor
    content_document_offsets: torch.Tensor
    metadata_rvq_fit_loss: torch.Tensor


class PublicRouteContinuousSITDecoding(NamedTuple):
    """Dense coefficient outputs backed by one sparse decoder execution."""

    scale_values: tuple[torch.Tensor, ...]
    states: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    content_indices: torch.Tensor


def densify_public_route_decoding(
    selected: ContinuousSITDecoding,
    metadata_positions: torch.Tensor,
    selected_content_positions: torch.Tensor,
    decoder_tensors: PublicRouteDecoderExecutionTensorPacket,
) -> PublicRouteContinuousSITDecoding:
    """Scatter selected coefficient rows and support-head states to full geometry."""

    (
        selected_scale_sequence_indices,
        selected_scale_output_indices,
        dense_scale_sequence_indices,
        support_document_offsets,
        support_positions,
        support_prefix_positions,
        support_content_positions,
        _selected_content_positions,
    ) = decoder_tensors
    dense_scale_values = tuple(
        selected_values.new_zeros(
            dense_indices.shape[0],
            selected_values.shape[-1],
        ).index_copy(
            0,
            output_indices,
            selected_values,
        )
        for selected_values, output_indices, dense_indices in zip(
            selected.scale_values,
            selected_scale_output_indices,
            dense_scale_sequence_indices,
        )
    )
    selected_source_indices = torch.empty(
        selected_content_positions.shape[0],
        dtype=torch.int64,
        device=selected_content_positions.device,
    )
    for sequence_indices, output_indices, dense_indices in zip(
        selected_scale_sequence_indices,
        selected_scale_output_indices,
        dense_scale_sequence_indices,
    ):
        selected_source_indices.index_copy_(
            0,
            sequence_indices,
            dense_indices.index_select(0, output_indices),
        )
    support_states = selected.states.new_zeros(
        support_positions.shape[0],
        selected.states.shape[-1],
    )
    support_states.index_copy_(
        0,
        support_prefix_positions,
        selected.states.index_select(0, metadata_positions),
    )
    support_states.index_copy_(
        0,
        support_content_positions.index_select(
            0,
            selected_source_indices,
        ),
        selected.states.index_select(0, selected_content_positions),
    )
    return PublicRouteContinuousSITDecoding(
        scale_values=dense_scale_values,
        states=support_states,
        document_offsets=support_document_offsets,
        positions=support_positions,
        content_indices=support_content_positions,
    )


__all__ = [
    "PublicRouteContinuousSITDecoding",
    "PublicRouteContinuousSITEncoding",
    "densify_public_route_decoding",
]
