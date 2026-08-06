"""One causal ZTP support law shared by analysis and synthesis.

The shallow causal estimator proposes one coefficient topology.  A compact
document route projects that proposal into the topology actually executed by
both the encoder and decoder.  Dense meta-samples still fit the counterfactual
route without allowing an uncertain policy to control expensive computation.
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
    PackedLiteralPrefixEmbeddingResult,
    PackedLiteralPrefixLayout,
    prepare_packed_literal_prefix_layout,
)

from src.data import (
    DecoderExecutionTensorPacket,
    EncoderTensorPacket,
    PublicRouteDecoderExecutionTensorPacket,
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
from .ztp_document_route_rvq import ZTPDocumentRouteRVQ
from .ztp_mask_operand_rvq import (
    PackedZTPMaskOperandTokens,
    ZTPMaskOperandRVQ,
    ZTPMaskOperandRVQConfig,
    selected_probability_logit_bias,
)


@dataclass(frozen=True, slots=True)
class SharedCausalSupportRouteConfig:
    """One causal support decision reused by encoder and decoder."""

    relative_epsilon: float
    decision: str
    empty_category_id: int


@dataclass(frozen=True, slots=True)
class ZTPSITSparsityConfig:
    """Counterfactual shared support policy and its route vocabulary."""

    shared_support_route: SharedCausalSupportRouteConfig | None
    routing_rvq: ZTPMaskOperandRVQConfig
    routing_rvq_fit_loss_weight: float


class ZTPCategoricalSelection(NamedTuple):
    """Predicted categorical law plus its physically compact row stream."""

    contextual_states: torch.Tensor
    logits: torch.Tensor
    rows: PackedRowSelection


class ZTPSITSparsityObservations(NamedTuple):
    """One counterfactual selection and whether it controlled execution."""

    shared_support_route: ZTPCategoricalSelection | None
    routing_tokens: torch.Tensor
    routing_stage_tokens_per_image: torch.Tensor
    routing_residual_tokens_per_image: torch.Tensor
    sparse_route_executed: torch.Tensor


class ZTPSparseSITEncoderForward(NamedTuple):
    """Public encoding, full diagnostic states, and shared-route observations."""

    encoding: ContinuousSITEncoding | PublicRouteContinuousSITEncoding
    auxiliary_states: ContinuousSITEncoderAuxiliaryStates
    sparsity: ZTPSITSparsityObservations
    routing_rvq_fit_loss: torch.Tensor


class SharedCausalSupportRoute(torch.nn.Module):
    """Sample one shallow causal law for both physical sequence sides."""

    def __init__(self, config: SharedCausalSupportRouteConfig) -> None:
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

    layout = prepare_packed_literal_prefix_layout(
        metadata_document_offsets,
        routed.document_offsets,
    )
    packed = metadata_embedding.forward_prepared(
        metadata_token_ids,
        routed.values,
        layout,
    )
    routed_counts = routed.document_offsets.diff().to(torch.int64)
    routed_document_ids = torch.repeat_interleave(
        torch.arange(
            routed_counts.shape[0],
            dtype=torch.int64,
            device=routed.document_offsets.device,
        ),
        routed_counts,
        output_size=routed.values.shape[0],
    )
    local_ordinals = layout.local_ordinals.index_copy(
        0,
        layout.continuous_positions,
        routed.local_ordinals
        + metadata_document_offsets.diff().index_select(
            0,
            routed_document_ids,
        ),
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
            local_ordinals=local_ordinals,
            literal_positions=torch.cat(
                (packed.literal_positions, route_positions)
            ),
            continuous_positions=content_positions,
        ),
        packed.literal_positions,
    )


def _pack_route_embeddings(
    route_values: torch.Tensor,
    route_document_offsets: torch.Tensor,
    continuous_rows: torch.Tensor,
    continuous_document_offsets: torch.Tensor,
    continuous_local_ordinals: torch.Tensor,
) -> PackedLiteralPrefixEmbeddingResult:
    """Interleave factorized route-token embeddings with selected rows."""

    layout = prepare_packed_literal_prefix_layout(
        route_document_offsets,
        continuous_document_offsets,
    )
    values = continuous_rows.new_empty(
        route_values.shape[0] + continuous_rows.shape[0],
        continuous_rows.shape[-1],
    )
    values.index_copy_(
        0,
        layout.literal_positions,
        route_values.to(continuous_rows.dtype),
    )
    values.index_copy_(
        0,
        layout.continuous_positions,
        continuous_rows,
    )
    route_counts = route_document_offsets.diff().to(torch.int64)
    document_ids = torch.arange(
        route_counts.shape[0],
        dtype=torch.int64,
        device=route_document_offsets.device,
    )
    route_document_ids = torch.repeat_interleave(
        document_ids,
        route_counts,
        output_size=route_values.shape[0],
    )
    continuous_document_ids = torch.repeat_interleave(
        document_ids,
        continuous_document_offsets.diff().to(torch.int64),
        output_size=continuous_rows.shape[0],
    )
    route_local_ordinals = torch.arange(
        route_values.shape[0],
        dtype=torch.int64,
        device=route_values.device,
    ) - route_document_offsets[:-1].index_select(
        0,
        route_document_ids,
    )
    local_ordinals = layout.local_ordinals.index_copy(
        0,
        layout.literal_positions,
        route_local_ordinals,
    ).index_copy(
        0,
        layout.continuous_positions,
        continuous_local_ordinals
        + route_counts.index_select(0, continuous_document_ids),
    )
    return PackedLiteralPrefixEmbeddingResult(
        values=values,
        document_offsets=layout.document_offsets,
        local_ordinals=local_ordinals,
        literal_positions=layout.literal_positions,
        continuous_positions=layout.continuous_positions,
    )


def _sampled_route_tokens(
    codec: ZTPMaskOperandRVQ | ZTPDocumentRouteRVQ,
    selection: ZTPCategoricalSelection,
    source_indices: torch.Tensor,
    source_document_offsets: torch.Tensor,
) -> PackedZTPMaskOperandTokens:
    """Encode the exact nonempty categories chosen by an existing ZTP sampler."""

    selected = selection.rows.source_indices
    return codec.encode_selection(
        source_indices.index_select(0, selected),
        selection.rows.document_offsets,
        selection.rows.category_ids.index_select(0, selected),
        source_document_offsets,
    )


def _routing_token_partition(
    codec: ZTPMaskOperandRVQ | ZTPDocumentRouteRVQ,
    tokens: PackedZTPMaskOperandTokens,
) -> tuple[torch.Tensor, torch.Tensor]:
    stage_count = tokens.token_ids.lt(codec.residual_token_base).sum()
    document_count = stage_count.new_tensor(
        tokens.token_document_offsets.shape[0] - 1
    ).clamp_min(1)
    return (
        stage_count / document_count,
        (tokens.token_ids.shape[0] - stage_count) / document_count,
    )


def _selected_content_local_ordinals(
    selected_source_indices: torch.Tensor,
    selected_document_offsets: torch.Tensor,
    source_document_offsets: torch.Tensor,
) -> torch.Tensor:
    selected_counts = selected_document_offsets.diff().to(torch.int64)
    selected_document_ids = torch.repeat_interleave(
        torch.arange(
            selected_counts.shape[0],
            dtype=torch.int64,
            device=selected_document_offsets.device,
        ),
        selected_counts,
        output_size=selected_source_indices.shape[0],
    )
    return selected_source_indices - source_document_offsets[:-1].index_select(
        0,
        selected_document_ids,
    )


class ZTPCategoricalSparseContinuousSpectralImageTokenizer(
    ContinuousSpectralImageTokenizer
):
    """Compose the accepted SIT with one distribution-matching support route."""

    def __init__(
        self,
        config: ContinuousSITConfig,
        sparsity_config: ZTPSITSparsityConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__(config, device=device, dtype=dtype)
        self.support_route = (
            None
            if sparsity_config.shared_support_route is None
            else SharedCausalSupportRoute(
                sparsity_config.shared_support_route
            )
        )
        routing_codec_type = (
            ZTPDocumentRouteRVQ
            if sparsity_config.routing_rvq.layout == "document_global"
            else ZTPMaskOperandRVQ
        )
        self.routing_codec = (
            None
            if self.support_route is None
            else routing_codec_type(
                sparsity_config.routing_rvq,
                device=device,
                dtype=dtype,
            )
        )
        self.routing_rvq_fit_loss_weight = (
            sparsity_config.routing_rvq_fit_loss_weight
        )
        self.register_buffer(
            "support_route_activation_probability",
            torch.zeros((), dtype=torch.float32, device=device),
        )
        self.execute_sparse_route = False

    def sample_support_route_execution_(self, uniform: float) -> None:
        """Meta-sample sparse execution from the preceding support perplexity."""

        self.execute_sparse_route = (
            self.support_route is not None
            and uniform < float(self.support_route_activation_probability)
        )

    def update_support_route_activation_(self, perplexity: float) -> None:
        """Approach full sparse execution as the causal law becomes certain."""

        probability = (
            0.0
            if not math.isfinite(perplexity)
            else 1.0 / max(perplexity, 1.0)
        )
        self.support_route_activation_probability.fill_(
            min(max(probability, 0.0), 1.0)
        )

    @torch.no_grad()
    def initialize_support_route_from_targets_(self, targets) -> None:
        """Install observed mask priors before any policy controls execution."""

        valid = targets.validity.to(torch.float32)
        counts = valid.new_zeros(
            targets.conditions.shape[1],
            16,
        )
        counts.scatter_add_(
            1,
            targets.mask_ids.transpose(0, 1),
            valid.transpose(0, 1),
        )
        log_probability = (
            (counts + 1.0)
            / (counts.sum(dim=-1, keepdim=True) + 16.0)
        ).log()
        coordinates = targets.conditions[0, :, 0].float()
        centered = coordinates - coordinates.mean()
        slopes = (
            centered[:, None]
            * (log_probability - log_probability.mean(dim=0, keepdim=True))
        ).sum(dim=0) / centered.square().sum().clamp_min(1.0e-8)
        intercepts = log_probability.mean(dim=0) - slopes * coordinates.mean()
        for head in (
            self.epsilon_successor.teacher,
            self.epsilon_successor.student,
            self.epsilon_successor.decoder,
        ):
            if head is None:
                continue
            head.state_projection.weight.zero_()
            head.state_projection.bias.copy_(
                intercepts.to(head.state_projection.bias.dtype)
            )
            head.condition_projection.weight.copy_(
                slopes[:, None].to(head.condition_projection.weight.dtype)
            )
        epsilon_coordinate = targets.conditions[0, :, 0]
        requested = epsilon_coordinate.new_tensor(
            math.log(self.support_route.relative_epsilon)
        )
        epsilon_index = int(
            (epsilon_coordinate - requested).abs().argmin()
        )
        self.routing_codec.initialize_from_masks_(
            targets.mask_ids[:, epsilon_index],
            targets.document_offsets,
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
        zero = metadata_tokens.token_ids.new_zeros(())
        if self.support_route is None:
            dense = self.encoder.forward_with_tokenized_metadata(
                encoder_tensors,
                metadata_tokens,
            )
            return ZTPSparseSITEncoderForward(
                encoding=dense.encoding,
                auxiliary_states=dense.auxiliary_states,
                sparsity=ZTPSITSparsityObservations(
                    shared_support_route=None,
                    routing_tokens=zero,
                    routing_stage_tokens_per_image=zero,
                    routing_residual_tokens_per_image=zero,
                    sparse_route_executed=zero,
                ),
                routing_rvq_fit_loss=(
                    metadata_tokens.codebook_fit_loss.new_zeros(())
                ),
            )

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
        predicted = self.support_route(
            self.epsilon_successor.student,
            full_embeddings,
            content_document_offsets,
        )
        candidate_source_indices = torch.arange(
            content_embeddings.shape[0],
            dtype=torch.int64,
            device=content_document_offsets.device,
        )
        route_tokens = _sampled_route_tokens(
            self.routing_codec,
            predicted,
            candidate_source_indices,
            content_document_offsets,
        )
        routed_source_indices = route_tokens.selected_source_indices
        routed_document_offsets = route_tokens.selected_document_offsets
        routed_positions = full_embeddings.local_ordinals.index_select(
            0,
            full_embeddings.continuous_positions,
        ).index_select(0, routed_source_indices)
        routed_rows = PackedRowSelection(
            source_indices=routed_source_indices,
            document_offsets=routed_document_offsets,
            positions=routed_positions,
            category_ids=route_tokens.selected_mask_ids,
            live_probabilities=predicted.rows.live_probabilities,
            expected_retention=predicted.rows.expected_retention,
            realized_retention=(
                predicted.rows.realized_retention.new_tensor(
                    routed_source_indices.shape[0]
                )
                / max(content_embeddings.shape[0], 1)
            ),
        )
        shared_selection = ZTPCategoricalSelection(
            contextual_states=predicted.contextual_states,
            logits=predicted.logits,
            rows=routed_rows,
        )
        route_stage_tokens, route_residual_tokens = (
            _routing_token_partition(self.routing_codec, route_tokens)
        )
        analysis_route_token_embeddings = self.routing_codec.embed_analysis(
            route_tokens.token_ids
        )
        counterfactual_embedding_dependency = (
            analysis_route_token_embeddings.sum()
            + self.routing_codec.embed_synthesis(
                route_tokens.token_ids
            ).sum()
        ) * 0.0

        if not self.execute_sparse_route:
            packed_layout = PackedLiteralPrefixLayout(
                document_offsets=full_embeddings.document_offsets,
                local_ordinals=full_embeddings.local_ordinals,
                literal_positions=full_embeddings.literal_positions,
                continuous_positions=full_embeddings.continuous_positions,
            )
            dense = self.encoder.forward_packed_content_prepared(
                full_embeddings,
                content_document_offsets,
                metadata_tokens,
                self.encoder.prepare_content_execution_layout(
                    scale_sequence_indices,
                    packed_layout,
                ),
            )
            encoding = dense.encoding
            auxiliary_states = dense.auxiliary_states
            executed_route_tokens = zero
            executed_stage_tokens = zero
            executed_residual_tokens = zero
        else:
            routed_scale_indices = _selected_scale_sequence_indices(
                scale_sequence_indices,
                routed_source_indices,
            )
            routed_content = (
                content_embeddings.index_select(0, routed_source_indices)
                + selected_probability_logit_bias(
                    predicted.rows.live_probabilities,
                    routed_source_indices,
                )[:, None].to(content_embeddings.dtype)
            )
            route_embeddings = _pack_route_embeddings(
                analysis_route_token_embeddings,
                route_tokens.token_document_offsets,
                routed_content,
                routed_document_offsets,
                _selected_content_local_ordinals(
                    routed_source_indices,
                    routed_document_offsets,
                    content_document_offsets,
                ),
            )
            packed_content, selected_metadata_positions = (
                _prepend_metadata_to_routed_content(
                    self.encoder.metadata_embedding,
                    metadata_tokens.token_ids,
                    metadata_tokens.document_token_offsets,
                    route_embeddings,
                )
            )
            selected_layout = PackedLiteralPrefixLayout(
                document_offsets=packed_content.document_offsets,
                local_ordinals=packed_content.local_ordinals,
                literal_positions=packed_content.literal_positions,
                continuous_positions=packed_content.continuous_positions,
            )
            sparse = self.encoder.forward_packed_content_prepared(
                packed_content,
                routed_document_offsets,
                metadata_tokens,
                self.encoder.prepare_content_execution_layout(
                    routed_scale_indices,
                    selected_layout,
                ),
            )
            auxiliary_states = _full_encoder_auxiliary_states(
                full_embeddings,
                sparse.auxiliary_states,
                routed_source_indices,
                selected_metadata_positions,
            )
            encoding = PublicRouteContinuousSITEncoding(
                metadata_token_ids=metadata_tokens.token_ids,
                metadata_document_offsets=(
                    metadata_tokens.document_token_offsets
                ),
                routing_token_ids=route_tokens.token_ids,
                routing_document_offsets=(
                    route_tokens.token_document_offsets
                ),
                content_latents=sparse.encoding.content_latents,
                content_document_offsets=routed_document_offsets,
                metadata_rvq_fit_loss=metadata_tokens.codebook_fit_loss,
            )
            executed_route_tokens = route_tokens.token_ids.new_tensor(
                route_tokens.token_ids.shape[0]
            )
            executed_stage_tokens = route_stage_tokens
            executed_residual_tokens = route_residual_tokens

        return ZTPSparseSITEncoderForward(
            encoding=encoding,
            auxiliary_states=auxiliary_states,
            sparsity=ZTPSITSparsityObservations(
                shared_support_route=shared_selection,
                routing_tokens=executed_route_tokens,
                routing_stage_tokens_per_image=executed_stage_tokens,
                routing_residual_tokens_per_image=executed_residual_tokens,
                sparse_route_executed=zero.new_tensor(
                    float(self.execute_sparse_route)
                ),
            ),
            routing_rvq_fit_loss=(
                route_tokens.codebook_fit_loss
                + counterfactual_embedding_dependency
            ),
        )

    def ground_truth_support_route_fit_loss(self, targets) -> torch.Tensor:
        """Fit the six-token codec to corpus topology before trusting policy draws."""

        conditions = targets.conditions[0, :, 0]
        epsilon_index = int(
            (
                conditions
                - conditions.new_tensor(
                    self.support_route.relative_epsilon
                ).log()
            ).abs().argmin()
        )
        tokens = self.routing_codec.encode(
            targets.mask_ids[:, epsilon_index],
            targets.document_offsets,
        )
        embedding_dependency = (
            self.routing_codec.embed_analysis(tokens.token_ids).sum()
            + self.routing_codec.embed_synthesis(tokens.token_ids).sum()
        ) * 0.0
        return tokens.codebook_fit_loss + embedding_dependency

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
        if not isinstance(encoding, PublicRouteContinuousSITEncoding):
            return self.decoder(encoding, decoder_tensors)
        routed_content = _pack_route_embeddings(
            self.routing_codec.embed_synthesis(encoding.routing_token_ids),
            encoding.routing_document_offsets,
            self.decoder.latent_embedding(encoding.content_latents),
            encoding.content_document_offsets,
            decoder_tensors[7],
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
        candidate_document_offsets: torch.Tensor,
        candidate_positions: torch.Tensor,
    ):
        """Recover exact selection and mask-mod operands from public IDs."""

        return self.routing_codec.decode_operands(
            encoding.routing_token_ids,
            encoding.routing_document_offsets,
            candidate_document_offsets,
            candidate_positions,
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
        teacher_logits = self.epsilon_successor.teacher(
            observed_final,
            states.document_offsets,
            states.positions,
            states.content_indices,
            conditions,
        )
        student_logits = (
            None
            if self.epsilon_successor.student is None
            else (
                self.epsilon_successor.student.classify(
                    encoded.sparsity.shared_support_route.contextual_states,
                    conditions,
                )
                if encoded.sparsity.shared_support_route is not None
                else self.epsilon_successor.student(
                    observed_embedding,
                    states.document_offsets,
                    states.positions,
                    states.content_indices,
                    conditions,
                )
            )
        )
        if not isinstance(
            encoded.encoding,
            PublicRouteContinuousSITEncoding,
        ):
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
    "SharedCausalSupportRoute",
    "SharedCausalSupportRouteConfig",
    "ZTPCategoricalSelection",
    "ZTPCategoricalSparseContinuousSpectralImageTokenizer",
    "ZTPSITSparsityConfig",
    "ZTPSITSparsityObservations",
    "ZTPSparseSITEncoderForward",
]
