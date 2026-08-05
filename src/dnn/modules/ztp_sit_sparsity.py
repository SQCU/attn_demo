"""Independent A/B ZTP sparsity around the accepted continuous SIT codec.

A applies the existing shallow ZTP student after coefficient projection and
before encoder transformer layer one.  B applies the existing deep ZTP teacher
after the encoder trunk and publishes selected latents in a tagged stream.  A
literal skip-delta token is present only where two live Morton addresses are
not consecutive.  Neither mechanism defines another prediction head, dense
support mask, Gumbel surrogate, or zero-multiplied fake sparsity.
"""

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from de_fault_transformer.packed_categorical_selection import (
    PackedCategoricalRowSelector,
    PackedCategoricalSelectionConfig,
    PackedRowSelection,
)
from de_fault_transformer.packed_literal_events import (
    encode_packed_skip_delta_tokens,
    pack_nonzero_skip_delta_events,
)
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixEmbeddingResult,
    PackedLiteralPrefixLayout,
    prepare_packed_literal_prefix_layout,
)

from src.data import (
    DecoderExecutionTensorPacket,
    EncoderTensorPacket,
    PublicEventDecoderExecutionTensorPacket,
)

from .epsilon_successor import EpsilonSuccessorPredictions
from .spectral_image_tokenizer import ContinuousSpectralImageTokenizer
from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_encoder import (
    ContinuousSITEncoderAuxiliaryStates,
    ContinuousSITEncoding,
)
from .ztp_public_event_decoder import (
    PublicEventContinuousSITEncoding,
    ZTPPublicEventDecoder,
)


@dataclass(frozen=True, slots=True)
class EncoderBackboneZTPSparsityConfig:
    """A: private shallow-ZTP selection before encoder transformer layer one."""

    relative_epsilon: float
    decision: str
    empty_category_id: int


@dataclass(frozen=True, slots=True)
class PublicLatentEventZTPSparsityConfig:
    """B: deep-ZTP selection of public skip/live latent events."""

    relative_epsilon: float
    decision: str
    empty_category_id: int


@dataclass(frozen=True, slots=True)
class ZTPSITSparsityConfig:
    """Factorial A/B configuration; either intervention may be absent."""

    encoder_backbone: EncoderBackboneZTPSparsityConfig | None
    public_latent_events: PublicLatentEventZTPSparsityConfig | None


class ZTPCategoricalSelection(NamedTuple):
    """Predicted categorical law plus its physically compact row stream."""

    contextual_states: torch.Tensor
    logits: torch.Tensor
    rows: PackedRowSelection


class ZTPSITSparsityObservations(NamedTuple):
    """Independent retention observations for the A and B interventions."""

    encoder_backbone: ZTPCategoricalSelection | None
    public_latent_events: ZTPCategoricalSelection | None


class ZTPSparseSITEncoderForward(NamedTuple):
    """Public encoding, full diagnostic states, and A/B observations."""

    encoding: ContinuousSITEncoding | PublicEventContinuousSITEncoding
    auxiliary_states: ContinuousSITEncoderAuxiliaryStates
    sparsity: ZTPSITSparsityObservations


class EncoderBackboneZTPSparsity(torch.nn.Module):
    """Use the existing shallow student to compact pre-backbone embeddings."""

    def __init__(self, config: EncoderBackboneZTPSparsityConfig) -> None:
        super().__init__()
        self.relative_epsilon = config.relative_epsilon
        self.selector = PackedCategoricalRowSelector(
            PackedCategoricalSelectionConfig(
                condition_index=0,
                empty_category_id=config.empty_category_id,
                decision=config.decision,
            )
        )

    def forward(
        self,
        student_head: torch.nn.Module,
        embeddings: PackedLiteralPrefixEmbeddingResult,
        content_document_offsets: torch.Tensor,
    ) -> ZTPCategoricalSelection:
        conditions = embeddings.values.new_full(
            (embeddings.continuous_positions.shape[0], 1, 1),
            math.log(self.relative_epsilon),
        )
        contextual_states = student_head.contextualize(
            embeddings.values,
            embeddings.document_offsets,
            embeddings.local_ordinals,
            embeddings.continuous_positions,
        )
        logits = student_head.classify(contextual_states, conditions)
        return ZTPCategoricalSelection(
            contextual_states=contextual_states,
            logits=logits,
            rows=self.selector(
                logits,
                content_document_offsets,
                embeddings.local_ordinals.index_select(
                    0,
                    embeddings.continuous_positions,
                ),
            ),
        )


class PublicLatentEventZTPSparsity(torch.nn.Module):
    """Use the existing deep teacher to compact public central latents."""

    def __init__(self, config: PublicLatentEventZTPSparsityConfig) -> None:
        super().__init__()
        self.relative_epsilon = config.relative_epsilon
        self.selector = PackedCategoricalRowSelector(
            PackedCategoricalSelectionConfig(
                condition_index=0,
                empty_category_id=config.empty_category_id,
                decision=config.decision,
            )
        )

    def forward(
        self,
        teacher_head: torch.nn.Module,
        states: ContinuousSITEncoderAuxiliaryStates,
        candidate_source_indices: torch.Tensor,
        candidate_document_offsets: torch.Tensor,
    ) -> ZTPCategoricalSelection:
        conditions = states.final_states.new_full(
            (states.content_indices.shape[0], 1, 1),
            math.log(self.relative_epsilon),
        )
        contextual_states = teacher_head.contextualize(
            states.final_states,
            states.document_offsets,
            states.positions,
            states.content_indices,
        )
        full_logits = teacher_head.classify(contextual_states, conditions)
        logits = full_logits.index_select(0, candidate_source_indices)
        return ZTPCategoricalSelection(
            contextual_states=contextual_states,
            logits=logits,
            rows=self.selector(
                logits,
                candidate_document_offsets,
                states.positions.index_select(
                    0,
                    states.content_indices,
                ).index_select(0, candidate_source_indices),
            ),
        )


def _selected_scale_sequence_indices(
    scale_sequence_indices: tuple[torch.Tensor, ...],
    source_indices: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    scale_ids = torch.empty(
        sum(indices.shape[0] for indices in scale_sequence_indices),
        dtype=torch.int64,
        device=source_indices.device,
    )
    for scale, indices in enumerate(scale_sequence_indices):
        scale_ids.index_fill_(0, indices, scale)
    selected_scale_ids = scale_ids.index_select(0, source_indices)
    return tuple(
        torch.where(selected_scale_ids.eq(scale))[0]
        for scale in range(len(scale_sequence_indices))
    )


def _full_encoder_auxiliary_states(
    full_embeddings: PackedLiteralPrefixEmbeddingResult,
    selected_layout: PackedLiteralPrefixLayout,
    selected_states: ContinuousSITEncoderAuxiliaryStates,
    selected_source_indices: torch.Tensor,
) -> ContinuousSITEncoderAuxiliaryStates:
    full_final_states = torch.zeros_like(full_embeddings.values)
    full_final_states.index_copy_(
        0,
        full_embeddings.literal_positions,
        selected_states.final_states.index_select(
            0,
            selected_layout.literal_positions,
        ),
    )
    full_final_states.index_copy_(
        0,
        full_embeddings.continuous_positions.index_select(
            0,
            selected_source_indices,
        ),
        selected_states.final_states.index_select(
            0,
            selected_layout.continuous_positions,
        ),
    )
    return ContinuousSITEncoderAuxiliaryStates(
        embedding_states=full_embeddings.values,
        final_states=full_final_states,
        document_offsets=full_embeddings.document_offsets,
        positions=full_embeddings.local_ordinals,
        content_indices=full_embeddings.continuous_positions,
    )


class ZTPCategoricalSparseContinuousSpectralImageTokenizer(
    ContinuousSpectralImageTokenizer
):
    """Compose the accepted SIT with independently selectable A and B sparsity."""

    def __init__(
        self,
        config: ContinuousSITConfig,
        sparsity_config: ZTPSITSparsityConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__(config, device=device, dtype=dtype)
        self.encoder_backbone_sparsity = (
            None
            if sparsity_config.encoder_backbone is None
            else EncoderBackboneZTPSparsity(
                sparsity_config.encoder_backbone
            )
        )
        self.public_latent_event_sparsity = (
            None
            if sparsity_config.public_latent_events is None
            else PublicLatentEventZTPSparsity(
                sparsity_config.public_latent_events
            )
        )
        if self.public_latent_event_sparsity is not None:
            self.decoder = ZTPPublicEventDecoder(
                config,
                device=device,
                dtype=dtype,
            )

    def encode_with_auxiliary(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> ZTPSparseSITEncoderForward:
        (
            scale_values,
            content_document_offsets,
            scale_sequence_indices,
            _metadata_rvq_values,
            _metadata_rvq_document_row_offsets,
        ) = encoder_tensors
        metadata_tokens = self.encoder.tokenize_metadata(encoder_tensors)
        encoder_selection = None
        selected_source_indices = torch.arange(
            int(content_document_offsets[-1]),
            dtype=torch.int64,
            device=content_document_offsets.device,
        )
        selected_content_offsets = content_document_offsets
        selected_scale_indices = scale_sequence_indices
        full_embeddings = None
        selected_layout = None
        if self.encoder_backbone_sparsity is None:
            selected_encoded = self.encoder.forward_with_tokenized_metadata(
                encoder_tensors,
                metadata_tokens,
            )
            full_auxiliary_states = selected_encoded.auxiliary_states
        else:
            content_embeddings = self.encoder.project_content_rows(
                scale_values,
                scale_sequence_indices,
            )
            full_layout = prepare_packed_literal_prefix_layout(
                metadata_tokens.document_token_offsets,
                content_document_offsets,
            )
            full_embeddings = self.encoder.metadata_embedding.forward_prepared(
                metadata_tokens.token_ids,
                content_embeddings,
                full_layout,
            )
            encoder_selection = self.encoder_backbone_sparsity(
                self.epsilon_successor.student,
                full_embeddings,
                content_document_offsets,
            )
            selected_source_indices = encoder_selection.rows.source_indices
            selected_content_offsets = (
                encoder_selection.rows.document_offsets
            )
            selected_scale_indices = _selected_scale_sequence_indices(
                scale_sequence_indices,
                selected_source_indices,
            )
            selected_layout = prepare_packed_literal_prefix_layout(
                metadata_tokens.document_token_offsets,
                selected_content_offsets,
            )
            selected_encoded = self.encoder.forward_projected_content_prepared(
                content_embeddings.index_select(
                    0,
                    selected_source_indices,
                ),
                selected_content_offsets,
                metadata_tokens,
                self.encoder.prepare_content_execution_layout(
                    selected_scale_indices,
                    selected_layout,
                ),
            )
            full_auxiliary_states = _full_encoder_auxiliary_states(
                full_embeddings,
                selected_layout,
                selected_encoded.auxiliary_states,
                selected_source_indices,
            )
        public_selection = None
        if self.public_latent_event_sparsity is None:
            if self.encoder_backbone_sparsity is None:
                encoding = selected_encoded.encoding
            else:
                dense_latents = selected_encoded.encoding.content_latents.new_zeros(
                    int(content_document_offsets[-1]),
                    selected_encoded.encoding.content_latents.shape[-1],
                ).index_copy(
                    0,
                    selected_source_indices,
                    selected_encoded.encoding.content_latents,
                )
                encoding = ContinuousSITEncoding(
                    metadata_token_ids=metadata_tokens.token_ids,
                    metadata_document_offsets=(
                        metadata_tokens.document_token_offsets
                    ),
                    content_latents=dense_latents,
                    content_document_offsets=content_document_offsets,
                    metadata_rvq_fit_loss=metadata_tokens.codebook_fit_loss,
                )
        else:
            public_selection = self.public_latent_event_sparsity(
                self.epsilon_successor.teacher,
                full_auxiliary_states,
                selected_source_indices,
                selected_content_offsets,
            )
            public_source_indices = selected_source_indices.index_select(
                0,
                public_selection.rows.source_indices,
            )
            public_events = pack_nonzero_skip_delta_events(
                encode_packed_skip_delta_tokens(
                    public_source_indices,
                    content_document_offsets,
                    public_selection.rows.document_offsets,
                ),
                public_selection.rows.document_offsets,
            )
            encoding = PublicEventContinuousSITEncoding(
                metadata_token_ids=metadata_tokens.token_ids,
                metadata_document_offsets=(
                    metadata_tokens.document_token_offsets
                ),
                event_kind_ids=public_events.kind_ids,
                event_document_offsets=public_events.document_offsets,
                skip_delta_token_ids=(
                    public_events.skip_delta_token_ids
                ),
                content_latents=(
                    selected_encoded.encoding.content_latents.index_select(
                        0,
                        public_selection.rows.source_indices,
                    )
                ),
                content_document_offsets=(
                    public_selection.rows.document_offsets
                ),
                metadata_rvq_fit_loss=metadata_tokens.codebook_fit_loss,
            )
        return ZTPSparseSITEncoderForward(
            encoding=encoding,
            auxiliary_states=full_auxiliary_states,
            sparsity=ZTPSITSparsityObservations(
                encoder_backbone=encoder_selection,
                public_latent_events=public_selection,
            ),
        )

    def encode(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> ContinuousSITEncoding | PublicEventContinuousSITEncoding:
        return self.encode_with_auxiliary(encoder_tensors).encoding

    def decode(
        self,
        encoding: ContinuousSITEncoding | PublicEventContinuousSITEncoding,
        decoder_tensors: (
            DecoderExecutionTensorPacket
            | PublicEventDecoderExecutionTensorPacket
        ),
    ):
        return self.decoder(encoding, decoder_tensors)

    def predict_epsilon_successors(
        self,
        encoded: ZTPSparseSITEncoderForward,
        decoding,
        decoder_tensors: (
            DecoderExecutionTensorPacket
            | PublicEventDecoderExecutionTensorPacket
        ),
        conditions: torch.Tensor,
    ) -> EpsilonSuccessorPredictions:
        states = encoded.auxiliary_states
        observed_final = (
            states.final_states.detach()
            if self.config.epsilon_successor.probe_only
            else states.final_states
        )
        observed_embedding = (
            states.embedding_states.detach()
            if self.config.epsilon_successor.probe_only
            else states.embedding_states
        )
        teacher_logits = (
            self.epsilon_successor.teacher.classify(
                encoded.sparsity.public_latent_events.contextual_states,
                conditions,
            )
            if encoded.sparsity.public_latent_events is not None
            else self.epsilon_successor.teacher(
                observed_final,
                states.document_offsets,
                states.positions,
                states.content_indices,
                conditions,
            )
        )
        student_logits = (
            None
            if self.epsilon_successor.student is None
            else (
                self.epsilon_successor.student.classify(
                    encoded.sparsity.encoder_backbone.contextual_states,
                    conditions,
                )
                if encoded.sparsity.encoder_backbone is not None
                else self.epsilon_successor.student(
                    observed_embedding,
                    states.document_offsets,
                    states.positions,
                    states.content_indices,
                    conditions,
                )
            )
        )
        if self.public_latent_event_sparsity is None:
            (
                decoder_document_offsets,
                decoder_positions,
                decoder_content_indices,
                _decoder_scale_sequence_indices,
            ) = decoder_tensors
            decoder_states = decoding.states
        else:
            decoder_document_offsets = decoding.document_offsets
            decoder_positions = decoding.positions
            decoder_content_indices = decoding.content_indices
            decoder_states = decoding.states
        observed_decoder = (
            decoder_states.detach()
            if self.config.epsilon_successor.probe_only
            else decoder_states
        )
        decoder_logits = self.epsilon_successor.decoder(
            observed_decoder,
            decoder_document_offsets,
            decoder_positions,
            decoder_content_indices,
            conditions,
        )
        return EpsilonSuccessorPredictions(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
            decoder_logits=decoder_logits,
        )


__all__ = [
    "EncoderBackboneZTPSparsity",
    "EncoderBackboneZTPSparsityConfig",
    "PublicLatentEventZTPSparsity",
    "PublicLatentEventZTPSparsityConfig",
    "ZTPCategoricalSelection",
    "ZTPCategoricalSparseContinuousSpectralImageTokenizer",
    "ZTPSITSparsityConfig",
    "ZTPSITSparsityObservations",
    "ZTPSparseSITEncoderForward",
]
