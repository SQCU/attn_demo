"""Decoder for tagged sparse skip-delta and live-latent event streams."""

from typing import NamedTuple

import torch
from de_fault_transformer.packed_literal_events import (
    PackedLiteralEventEmbeddingConfig,
    PackedTaggedEventEmbedding,
    PackedTaggedEventLayout,
)

from src.data import PublicEventDecoderExecutionTensorPacket

from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_decoder import (
    ContinuousSITDecoder,
)


class PublicEventContinuousSITEncoding(NamedTuple):
    """Literal metadata plus in-channel skip events and live payloads."""

    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    event_kind_ids: torch.Tensor
    event_document_offsets: torch.Tensor
    skip_delta_token_ids: torch.Tensor
    content_latents: torch.Tensor
    content_document_offsets: torch.Tensor
    metadata_rvq_fit_loss: torch.Tensor


class PublicEventContinuousSITDecoding(NamedTuple):
    """Dense coefficient outputs backed by a sparse decoder execution stream."""

    scale_values: tuple[torch.Tensor, ...]
    states: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    content_indices: torch.Tensor


class ZTPPublicEventDecoder(ContinuousSITDecoder):
    """Run the accepted decoder only on public live-latent events."""

    def __init__(
        self,
        config: ContinuousSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__(config, device=device, dtype=dtype)
        self.public_events = PackedTaggedEventEmbedding(
            PackedLiteralEventEmbeddingConfig(
                event_vocabulary_size=config.sequence_length,
                hidden_dim=config.hidden_dim,
            ),
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        encoding: PublicEventContinuousSITEncoding,
        decoder_tensors: PublicEventDecoderExecutionTensorPacket,
    ) -> PublicEventContinuousSITDecoding:
        (
            document_offsets,
            positions,
            prefix_positions,
            event_positions,
            literal_event_positions,
            content_positions,
            selected_scale_sequence_indices,
            selected_scale_output_indices,
            dense_scale_sequence_indices,
            support_document_offsets,
            support_positions,
            support_prefix_positions,
            support_content_positions,
        ) = decoder_tensors
        packed = self.public_events.forward_prepared(
            self.metadata_embedding.embedding(
                encoding.metadata_token_ids
            ),
            encoding.skip_delta_token_ids,
            self.latent_embedding(encoding.content_latents),
            PackedTaggedEventLayout(
                document_offsets=document_offsets,
                local_ordinals=positions,
                prefix_positions=prefix_positions,
                event_positions=event_positions,
                literal_event_positions=literal_event_positions,
                continuous_positions=content_positions,
            ),
        )
        persistent_indices = torch.cat(
            (prefix_positions, literal_event_positions)
        )
        approximation_indices = torch.cat(
            (
                persistent_indices,
                content_positions.index_select(
                    0,
                    selected_scale_sequence_indices[0],
                ),
            )
        )
        detail_indices = content_positions.index_select(
            0,
            torch.cat(selected_scale_sequence_indices[1:]),
        )
        scale_frame_indices = (
            tuple(
                content_positions.index_select(0, sequence_indices)
                for sequence_indices in selected_scale_sequence_indices
            )
            if self.config.stop_gradient_across_scale_boundaries
            else None
        )
        hidden = self.backbone(
            packed.values,
            document_offsets,
            approximation_indices,
            detail_indices,
            positions,
            persistent_indices,
            scale_frame_indices,
        )
        content_hidden = hidden.index_select(0, content_positions)
        selected_scale_values = (
            tuple(
                output(
                    content_hidden.index_select(0, sequence_indices)
                )
                for output, sequence_indices in zip(
                    self.patch_outputs,
                    selected_scale_sequence_indices,
                )
            )
            if self.factorized_patch_outputs is None
            and self.independent_patch_outputs is None
            and self.tied_patch_outputs is None
            else (
                self.factorized_patch_outputs(
                    content_hidden,
                    selected_scale_sequence_indices,
                )
                if self.factorized_patch_outputs is not None
                else (
                    self.independent_patch_outputs(
                        content_hidden,
                        selected_scale_sequence_indices,
                    )
                    if self.independent_patch_outputs is not None
                    else self.tied_patch_outputs(
                        content_hidden,
                        selected_scale_sequence_indices,
                    )
                )
            )
        )
        dense_scale_values = tuple(
            selected.new_zeros(
                dense_indices.shape[0],
                selected.shape[-1],
            ).index_copy(
                0,
                output_indices,
                selected,
            )
            for selected, output_indices, dense_indices in zip(
                selected_scale_values,
                selected_scale_output_indices,
                dense_scale_sequence_indices,
            )
        )
        selected_source_indices = torch.empty(
            content_positions.shape[0],
            dtype=torch.int64,
            device=content_positions.device,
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
        support_states = hidden.new_zeros(
            support_positions.shape[0],
            hidden.shape[-1],
        )
        support_states.index_copy_(
            0,
            support_prefix_positions,
            hidden.index_select(0, prefix_positions),
        )
        support_states.index_copy_(
            0,
            support_content_positions.index_select(
                0,
                selected_source_indices,
            ),
            hidden.index_select(0, content_positions),
        )
        return PublicEventContinuousSITDecoding(
            scale_values=dense_scale_values,
            states=support_states,
            document_offsets=support_document_offsets,
            positions=support_positions,
            content_indices=support_content_positions,
        )


__all__ = [
    "PublicEventContinuousSITDecoding",
    "PublicEventContinuousSITEncoding",
    "ZTPPublicEventDecoder",
]
