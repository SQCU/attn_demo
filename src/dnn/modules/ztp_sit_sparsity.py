"""Independent A/B ZTP sparsity with one shared exact routing vocabulary.

A publishes a private zero-tree RVQ prefix before the coefficient embeddings
consumed by encoder layer one. B publishes the same routing grammar before the
selected central latents consumed by the decoder. The RVQ atoms are shared;
the analysis and synthesis token embedding tables are distinct.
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
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixInput,
    PackedLiteralPrefixEmbeddingResult,
    PackedLiteralPrefixLayout,
    prepare_packed_literal_prefix_layout,
)
from de_fault_transformer.shared_integer_rvq_prefix import (
    SharedIntegerRVQPrefix,
    SharedIntegerRVQPrefixConfig,
)

from src.data import (
    DecoderExecutionTensorPacket,
    EncoderTensorPacket,
    PublicRouteDecoderExecutionTensorPacket,
    prepare_zero_tree_routing_rows,
)

from .epsilon_successor import EpsilonSuccessorPredictions
from .spectral_image_tokenizer import ContinuousSpectralImageTokenizer
from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_encoder import (
    ContinuousSITEncoderAuxiliaryStates,
    ContinuousSITEncoding,
)
from .ztp_rvq_prefix_decoder import (
    PublicRouteContinuousSITEncoding,
    densify_public_route_decoding,
)


@dataclass(frozen=True, slots=True)
class PrivateEncoderRouteZTPSparsityConfig:
    """A: private shallow-ZTP selection before encoder transformer layer one."""

    relative_epsilon: float
    decision: str
    empty_category_id: int


@dataclass(frozen=True, slots=True)
class PublicDecoderRouteZTPSparsityConfig:
    """B: deep-ZTP selection published as a decoder routing prefix."""

    relative_epsilon: float
    decision: str
    empty_category_id: int


@dataclass(frozen=True, slots=True)
class ZTPSITSparsityConfig:
    """Factorial A/B configuration; either intervention may be absent."""

    private_encoder_route: PrivateEncoderRouteZTPSparsityConfig | None
    public_decoder_route: PublicDecoderRouteZTPSparsityConfig | None
    routing_rvq: SharedIntegerRVQPrefixConfig
    routing_rvq_fit_loss_weight: float


class ZTPCategoricalSelection(NamedTuple):
    """Predicted categorical law plus its physically compact row stream."""

    contextual_states: torch.Tensor
    logits: torch.Tensor
    rows: PackedRowSelection


class ZTPSITSparsityObservations(NamedTuple):
    """Independent retention observations for the A and B interventions."""

    private_encoder_route: ZTPCategoricalSelection | None
    public_decoder_route: ZTPCategoricalSelection | None
    encoder_routing_tokens: torch.Tensor
    public_routing_tokens: torch.Tensor


class ZTPSparseSITEncoderForward(NamedTuple):
    """Public encoding, full diagnostic states, and A/B observations."""

    encoding: ContinuousSITEncoding | PublicRouteContinuousSITEncoding
    auxiliary_states: ContinuousSITEncoderAuxiliaryStates
    sparsity: ZTPSITSparsityObservations
    routing_rvq_fit_loss: torch.Tensor


class PrivateEncoderRouteZTPSparsity(torch.nn.Module):
    """Use the existing shallow student to compact pre-backbone embeddings."""

    def __init__(self, config: PrivateEncoderRouteZTPSparsityConfig) -> None:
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


class PublicDecoderRouteZTPSparsity(torch.nn.Module):
    """Use the existing deep teacher to compact the public decoder stream."""

    def __init__(self, config: PublicDecoderRouteZTPSparsityConfig) -> None:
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
    selected_states: ContinuousSITEncoderAuxiliaryStates,
    selected_source_indices: torch.Tensor,
    selected_metadata_positions: torch.Tensor,
) -> ContinuousSITEncoderAuxiliaryStates:
    full_final_states = torch.zeros_like(full_embeddings.values)
    full_final_states.index_copy_(
        0,
        full_embeddings.literal_positions,
        selected_states.final_states.index_select(
            0,
            selected_metadata_positions,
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
            selected_states.content_indices,
        ),
    )
    return ContinuousSITEncoderAuxiliaryStates(
        embedding_states=full_embeddings.values,
        final_states=full_final_states,
        document_offsets=full_embeddings.document_offsets,
        positions=full_embeddings.local_ordinals,
        content_indices=full_embeddings.continuous_positions,
    )


def _prepend_metadata_to_routed_content(
    metadata_embedding: torch.nn.Module,
    metadata_token_ids: torch.Tensor,
    metadata_document_offsets: torch.Tensor,
    routed: PackedLiteralPrefixEmbeddingResult,
) -> tuple[PackedLiteralPrefixEmbeddingResult, torch.Tensor]:
    """Compose ``metadata, route RVQ, continuous rows`` in every document."""

    packed = metadata_embedding(
        PackedLiteralPrefixInput(
            literal_token_ids=metadata_token_ids,
            literal_document_offsets=metadata_document_offsets,
            continuous_rows=routed.values,
            continuous_document_offsets=routed.document_offsets,
        )
    )
    route_positions = packed.continuous_positions.index_select(
        0,
        routed.literal_positions,
    )
    content_positions = packed.continuous_positions.index_select(
        0,
        routed.continuous_positions,
    )
    return (
        PackedLiteralPrefixEmbeddingResult(
            values=packed.values,
            document_offsets=packed.document_offsets,
            local_ordinals=packed.local_ordinals,
            literal_positions=torch.cat(
                (packed.literal_positions, route_positions)
            ),
            continuous_positions=content_positions,
        ),
        packed.literal_positions,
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
        self.private_encoder_route = (
            None
            if sparsity_config.private_encoder_route is None
            else PrivateEncoderRouteZTPSparsity(
                sparsity_config.private_encoder_route
            )
        )
        self.public_decoder_route = (
            None
            if sparsity_config.public_decoder_route is None
            else PublicDecoderRouteZTPSparsity(
                sparsity_config.public_decoder_route
            )
        )
        self.routing_prefix = (
            None
            if self.private_encoder_route is None
            and self.public_decoder_route is None
            else SharedIntegerRVQPrefix(
                sparsity_config.routing_rvq,
                device=device,
                dtype=dtype,
            )
        )
        self.routing_rvq_fit_loss_weight = (
            sparsity_config.routing_rvq_fit_loss_weight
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
        routing_fit_terms = []
        encoder_routing_token_count = metadata_tokens.token_ids.new_zeros(())
        public_routing_token_count = metadata_tokens.token_ids.new_zeros(())
        encoder_selection = None
        selected_source_indices = torch.arange(
            int(content_document_offsets[-1]),
            dtype=torch.int64,
            device=content_document_offsets.device,
        )
        selected_content_offsets = content_document_offsets
        selected_scale_indices = scale_sequence_indices
        full_embeddings = None
        if self.private_encoder_route is None:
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
            encoder_selection = self.private_encoder_route(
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
            private_route_rows = prepare_zero_tree_routing_rows(
                selected_source_indices,
                content_document_offsets,
                scale_sequence_indices,
                descriptor_width=(
                    self.routing_prefix.codec.config.descriptor_width
                ),
            )
            private_route_tokens = self.routing_prefix.tokenize(
                private_route_rows
            )
            routing_fit_terms.append(private_route_tokens.codebook_fit_loss)
            encoder_routing_token_count = (
                private_route_tokens.token_ids.new_tensor(
                    private_route_tokens.token_ids.shape[0]
                )
            )
            routed_content = self.routing_prefix.embed_analysis(
                private_route_tokens,
                content_embeddings.index_select(
                    0,
                    selected_source_indices,
                ),
                selected_content_offsets,
            )
            packed_content, selected_metadata_positions = (
                _prepend_metadata_to_routed_content(
                    self.encoder.metadata_embedding,
                    metadata_tokens.token_ids,
                    metadata_tokens.document_token_offsets,
                    routed_content,
                )
            )
            selected_layout = PackedLiteralPrefixLayout(
                document_offsets=packed_content.document_offsets,
                local_ordinals=packed_content.local_ordinals,
                literal_positions=packed_content.literal_positions,
                continuous_positions=packed_content.continuous_positions,
            )
            selected_encoded = self.encoder.forward_packed_content_prepared(
                packed_content,
                selected_content_offsets,
                metadata_tokens,
                self.encoder.prepare_content_execution_layout(
                    selected_scale_indices,
                    selected_layout,
                ),
            )
            full_auxiliary_states = _full_encoder_auxiliary_states(
                full_embeddings,
                selected_encoded.auxiliary_states,
                selected_source_indices,
                selected_metadata_positions,
            )
        public_selection = None
        if self.public_decoder_route is None:
            if self.private_encoder_route is None:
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
            public_selection = self.public_decoder_route(
                self.epsilon_successor.teacher,
                full_auxiliary_states,
                selected_source_indices,
                selected_content_offsets,
            )
            public_source_indices = selected_source_indices.index_select(
                0,
                public_selection.rows.source_indices,
            )
            public_route_rows = prepare_zero_tree_routing_rows(
                public_source_indices,
                content_document_offsets,
                scale_sequence_indices,
                descriptor_width=(
                    self.routing_prefix.codec.config.descriptor_width
                ),
            )
            public_route_tokens = self.routing_prefix.tokenize(
                public_route_rows
            )
            routing_fit_terms.append(public_route_tokens.codebook_fit_loss)
            public_routing_token_count = (
                public_route_tokens.token_ids.new_tensor(
                    public_route_tokens.token_ids.shape[0]
                )
            )
            encoding = PublicRouteContinuousSITEncoding(
                metadata_token_ids=metadata_tokens.token_ids,
                metadata_document_offsets=(
                    metadata_tokens.document_token_offsets
                ),
                routing_token_ids=public_route_tokens.token_ids,
                routing_document_offsets=(
                    public_route_tokens.document_token_offsets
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
                private_encoder_route=encoder_selection,
                public_decoder_route=public_selection,
                encoder_routing_tokens=encoder_routing_token_count,
                public_routing_tokens=public_routing_token_count,
            ),
            routing_rvq_fit_loss=(
                metadata_tokens.codebook_fit_loss.new_zeros(())
                if not routing_fit_terms
                else torch.stack(tuple(routing_fit_terms)).mean()
            ),
        )

    def encode(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> ContinuousSITEncoding | PublicRouteContinuousSITEncoding:
        return self.encode_with_auxiliary(encoder_tensors).encoding

    def decode(
        self,
        encoding: ContinuousSITEncoding | PublicRouteContinuousSITEncoding,
        decoder_tensors: (
            DecoderExecutionTensorPacket
            | PublicRouteDecoderExecutionTensorPacket
        ),
    ):
        if self.public_decoder_route is None:
            return self.decoder(encoding, decoder_tensors)
        routed_content = self.routing_prefix.embed_synthesis(
            encoding.routing_token_ids,
            encoding.routing_document_offsets,
            self.decoder.latent_embedding(encoding.content_latents),
            encoding.content_document_offsets,
        )
        packed_content, metadata_positions = (
            _prepend_metadata_to_routed_content(
                self.decoder.metadata_embedding,
                encoding.metadata_token_ids,
                encoding.metadata_document_offsets,
                routed_content,
            )
        )
        selected = self.decoder.forward_packed_content(
            packed_content,
            decoder_tensors[0],
        )
        return densify_public_route_decoding(
            selected,
            metadata_positions,
            packed_content.continuous_positions,
            decoder_tensors,
        )

    def decode_routing_tokens(
        self,
        encoding: PublicRouteContinuousSITEncoding,
    ):
        """Recover the exact zero-tree row sequence from public token IDs."""

        return self.routing_prefix.codec.decode(
            encoding.routing_token_ids,
            encoding.routing_document_offsets,
        )

    def predict_epsilon_successors(
        self,
        encoded: ZTPSparseSITEncoderForward,
        decoding,
        decoder_tensors: (
            DecoderExecutionTensorPacket
            | PublicRouteDecoderExecutionTensorPacket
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
                encoded.sparsity.public_decoder_route.contextual_states,
                conditions,
            )
            if encoded.sparsity.public_decoder_route is not None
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
                    encoded.sparsity.private_encoder_route.contextual_states,
                    conditions,
                )
                if encoded.sparsity.private_encoder_route is not None
                else self.epsilon_successor.student(
                    observed_embedding,
                    states.document_offsets,
                    states.positions,
                    states.content_indices,
                    conditions,
                )
            )
        )
        if self.public_decoder_route is None:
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
    "PrivateEncoderRouteZTPSparsity",
    "PrivateEncoderRouteZTPSparsityConfig",
    "PublicDecoderRouteZTPSparsity",
    "PublicDecoderRouteZTPSparsityConfig",
    "ZTPCategoricalSelection",
    "ZTPCategoricalSparseContinuousSpectralImageTokenizer",
    "ZTPSITSparsityConfig",
    "ZTPSITSparsityObservations",
    "ZTPSparseSITEncoderForward",
]
