"""End-to-end composition of the MPSAE encoder, vocabulary, and decoder."""

import math
from typing import NamedTuple

import torch
from torch import nn

from de_fault_transformer.model import TransformerModel
from de_fault_transformer.sparse_cross import (
    DenseNormalizedCrossWriteLayer,
    DenseNormalizedCrossWriteLayerConfig,
    SparseCrossWriteLayer,
    SparseCrossWriteLayerConfig,
)

from src.data import (
    CoefficientBatch,
    CoefficientExecutionCapacity,
    CoefficientGeometry,
    EncoderCoefficientExecution,
    EncoderCoefficientStream,
    PackedTokenPrefixes,
    PackedTokenSchedule,
    coefficient_frame_header_tokens,
    coefficient_execution_capacity,
    coefficient_geometry,
    coefficient_geometry_from_frame_headers,
    frame_coefficient_content_tokens,
    pack_coefficient_morton_prefixes,
    pack_encoder_morton_prefixes,
    pack_token_fraction_prefixes_capacity,
    pack_token_prefixes,
    prefix_token_capacity_schedule,
    prefix_token_schedule,
    prepare_coefficient_destinations,
    prepare_decoder_input,
    prepare_encoder_input,
    prepare_framed_token_input,
    token_coefficient_pair_count,
    unframe_content_tokens,
)
from src.data.frame_header import OrderedFrameHeaderCodec

from .morton_embedding import (
    PackedFramedTokenEmbedding,
    PackedMortonFourierEmbedding,
    PackedSplitEmbedding,
)
from .mpsae_config import MPSAEConfig
from .mpsae_decoder import (
    MPSAECausalAttentionDecoder,
    MPSAEDecoder,
    MPSAEDecoderOutput,
)
from .mpsae_encoder import (
    CausalTokenLatentReadout,
    MPSAEEncoder,
    MPSAEEncoderOutput,
)
from .mpsae_intercode import MPSAEIntercode
from .mpsae_support import (
    EpsilonConditionalSupportHead,
    MPSAESupportPredictions,
)
from .finite_scalar import FiniteScalarTokenization


class MPSAEEncoding(NamedTuple):
    """Continuous causal states and the categorical public token stream."""

    encoder: MPSAEEncoderOutput
    tokens: FiniteScalarTokenization
    header_token_ids: torch.Tensor


class MPSAETrainingOutput(NamedTuple):
    """Differentiable hard-token reconstruction from one coefficient pack."""

    encoding: MPSAEEncoding
    decoding: MPSAEDecoderOutput
    targets: CoefficientBatch
    support: MPSAESupportPredictions | None


class MPSAEFramedDecode(NamedTuple):
    """Parsed public frame ready for one decoder tensor transaction."""

    header_token_ids: torch.Tensor
    content_token_ids: torch.Tensor
    content_token_offsets: torch.Tensor
    declared_content_counts: torch.Tensor
    geometry: CoefficientGeometry
    sparse_pair_count: int


class MPSAECodec(nn.Module):
    """Construct the approved MPSAE data flow entirely from shared modules."""

    def __init__(
        self,
        config: MPSAEConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        encoder_coefficient_addresses = PackedMortonFourierEmbedding(
            config.coefficient_address,
            device=device,
            dtype=dtype,
        )
        encoder_embedding = PackedSplitEmbedding(
            config.coefficient_dim,
            config.encoder_backbone.hidden_dim,
            encoder_coefficient_addresses,
            bias=config.projection_bias,
            device=device,
            dtype=dtype,
        )
        encoder_backbone = TransformerModel(
            config.encoder_backbone,
            device=device,
        ).to(dtype=dtype)
        encoder_token_addresses = PackedMortonFourierEmbedding(
            config.token_address,
            device=device,
            dtype=dtype,
        )
        encoder_readout = CausalTokenLatentReadout(
            config.encoder_backbone.hidden_dim,
            config.code_dim,
            encoder_token_addresses,
            bias=config.projection_bias,
            eps=config.vq_normalization_eps,
            device=device,
            dtype=dtype,
        )
        self.encoder = MPSAEEncoder(
            encoder_embedding,
            encoder_backbone,
            encoder_readout,
        )

        self.intercode = MPSAEIntercode(
            config.finite_scalar,
            device=device,
            dtype=dtype,
        )

        decoder_token_addresses = PackedMortonFourierEmbedding(
            config.token_address,
            device=device,
            dtype=dtype,
        )
        token_embedding = PackedFramedTokenEmbedding(
            config.code_dim,
            config.decoder_backbone.hidden_dim,
            decoder_token_addresses,
            bias=config.projection_bias,
            device=device,
            dtype=dtype,
        )
        decoder_backbone = TransformerModel(
            config.decoder_backbone,
            device=device,
        ).to(dtype=dtype)
        coefficient_write = (
            None
            if config.causal_attention_write is not None
            else DenseNormalizedCrossWriteLayer(
                DenseNormalizedCrossWriteLayerConfig(
                    source_dim=config.decoder_backbone.hidden_dim,
                    destination_dim=config.coefficient_address.dimension,
                    write_hidden_dim=config.dense_write.write_hidden_dim,
                    output_dim=config.coefficient_dim,
                    edge_chunk_size=config.dense_write.edge_chunk_size,
                    interaction=config.dense_write.interaction,
                    bias=config.dense_write.bias,
                ),
                device=device,
                dtype=dtype,
            )
            if config.dense_write is not None
            else SparseCrossWriteLayer(
                SparseCrossWriteLayerConfig(
                    source_dim=config.decoder_backbone.hidden_dim,
                    destination_dim=config.coefficient_address.dimension,
                    index_heads=config.routing.index_heads,
                    index_head_dim=config.routing.index_head_dim,
                    route_capacity=config.routing.route_capacity,
                    maximum_relaxed_support=(
                        config.routing.maximum_relaxed_support
                    ),
                    write_hidden_dim=config.routing.write_hidden_dim,
                    output_dim=config.coefficient_dim,
                    selection_mode=config.routing.selection_mode,
                    top_p=config.routing.top_p,
                    temperature=config.routing.temperature,
                    bias=config.routing.bias,
                    tile_launch_policy=config.routing.tile_launch_policy,
                    tile_program_capacity=(
                        config.routing.tile_program_capacity
                    ),
                    streamed_write_edge_chunk_size=(
                        config.routing.streamed_write_edge_chunk_size
                    ),
                ),
                device=device,
                dtype=dtype,
            )
        )
        decoder_coefficient_addresses = PackedMortonFourierEmbedding(
            config.coefficient_address,
            device=device,
            dtype=dtype,
        )
        self.decoder = (
            MPSAECausalAttentionDecoder(
                token_embedding,
                decoder_backbone,
                decoder_coefficient_addresses,
                nn.Linear(
                    config.decoder_backbone.hidden_dim,
                    config.coefficient_dim,
                    bias=config.causal_attention_write.bias,
                    device=device,
                    dtype=dtype,
                ),
            )
            if config.causal_attention_write is not None
            else MPSAEDecoder(
                token_embedding,
                decoder_backbone,
                decoder_coefficient_addresses,
                coefficient_write,
            )
        )
        support = config.support_head
        self.encoder_support_head = (
            None
            if support is None
            else EpsilonConditionalSupportHead(
                config.encoder_backbone.hidden_dim,
                support.hidden_dim,
                support.epsilon_values,
                minimum_precision=support.minimum_precision,
                bias=support.bias,
                device=device,
                dtype=dtype,
            )
        )
        self.decoder_support_head = (
            None
            if support is None
            else EpsilonConditionalSupportHead(
                config.coefficient_dim
                + config.coefficient_address.dimension,
                support.hidden_dim,
                support.epsilon_values,
                minimum_precision=support.minimum_precision,
                bias=support.bias,
                device=device,
                dtype=dtype,
            )
        )
        self.frame_header_codec = OrderedFrameHeaderCodec(
            maximum_width=config.frame.maximum_width,
            maximum_height=config.frame.maximum_height,
        )
        self.capture_encoder_indexer_distillation = (
            config.encoder_backbone.index_topk > 0
        )
        self.capture_decoder_indexer_distillation = (
            config.decoder_backbone.index_topk > 0
        )
        self.config = config

    def _support_predictions(
        self,
        encoder_states: torch.Tensor,
        decoder_states: torch.Tensor,
        document_offsets: torch.Tensor,
        content_token_counts: torch.Tensor,
    ) -> MPSAESupportPredictions | None:
        if (
            self.encoder_support_head is None
            or self.decoder_support_head is None
        ):
            return None
        return MPSAESupportPredictions(
            encoder=self.encoder_support_head(
                encoder_states,
                document_offsets,
                content_token_counts,
            ),
            decoder=self.decoder_support_head(
                decoder_states,
                document_offsets,
                content_token_counts,
            ),
        )

    def frame_header_tokens(
        self,
        content_token_counts: torch.Tensor,
        geometry: CoefficientGeometry,
    ) -> torch.Tensor:
        """Delegate public framing to the coefficient data module."""

        return coefficient_frame_header_tokens(
            self.frame_header_codec,
            content_token_counts,
            geometry,
        )

    def _geometry_from_header_tokens(
        self,
        header_token_ids: torch.Tensor,
    ) -> CoefficientGeometry:
        frame = self.config.frame
        return coefficient_geometry_from_frame_headers(
            self.frame_header_codec,
            header_token_ids,
            channels=frame.channels,
            levels=frame.levels,
            cells_per_brick=frame.cells_per_brick,
            maximum_blocks=(
                self.config.encoder_context_maximum_blocks
            ),
            context_fraction=self.config.encoder_context_fraction,
        )

    def coefficient_stream_geometry(
        self,
        geometry: CoefficientGeometry,
    ) -> CoefficientGeometry:
        """Derive the coefficient document promised by this codec frame."""

        return coefficient_geometry(
            geometry.layouts,
            device=geometry.document_offsets.device,
            document_block_counts=tuple(
                min(
                    self.config.encoder_context_maximum_blocks,
                    max(
                        1,
                        math.ceil(
                            count
                            * self.config.encoder_context_fraction
                        ),
                    ),
                )
                for count in geometry.document_block_counts
            ),
        )

    def prepare_compiled_execution_(self) -> "MPSAECodec":
        """Materialize configured transformer operands before graph capture."""

        self.encoder.backbone.prepare_compiled_execution_()
        self.decoder.backbone.prepare_compiled_execution_()
        return self

    def prepare_encoder_stream(
        self,
        coefficients: CoefficientBatch,
        token_counts: tuple[int, ...],
    ) -> tuple[EncoderCoefficientStream, PackedTokenSchedule]:
        """Apply the configured value-blind Morton context depth."""

        stream = pack_encoder_morton_prefixes(
            coefficients,
            self.config.encoder_context_maximum_blocks,
            self.config.encoder_context_fraction,
        )
        return stream, prefix_token_schedule(stream, token_counts)

    def encode_stream(
        self,
        coefficients: EncoderCoefficientStream,
        schedule: PackedTokenSchedule,
        header_token_ids: torch.Tensor,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEEncoding:
        encoder = self.encoder(
            prepare_encoder_input(coefficients, schedule),
            routed_interaction_fraction,
            capture_indexer_distillation,
        )
        return MPSAEEncoding(
            encoder=encoder,
            tokens=self.intercode(encoder.code_latents),
            header_token_ids=header_token_ids,
        )

    def encode_execution_capacity(
        self,
        coefficients: EncoderCoefficientExecution,
        schedule: PackedTokenSchedule,
        header_token_ids: torch.Tensor,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEEncoding:
        """Encode fixed storage whose semantics live in packed mask geometry."""

        encoder = self.encoder(
            prepare_encoder_input(coefficients, schedule),
            routed_interaction_fraction,
            capture_indexer_distillation,
        )
        return MPSAEEncoding(
            encoder=encoder,
            tokens=self.intercode(encoder.code_latents),
            header_token_ids=header_token_ids,
        )

    def encode(
        self,
        coefficients: CoefficientBatch,
        token_counts: tuple[int, ...],
        routed_interaction_fraction=None,
    ) -> MPSAEEncoding:
        """Encode only the configured causal prefix of complete documents."""

        stream, schedule = self.prepare_encoder_stream(
            coefficients,
            token_counts,
        )
        return self.encode_stream(
            stream,
            schedule,
            self.frame_header_tokens(
                torch.tensor(
                    token_counts,
                    dtype=torch.int64,
                    device=coefficients.bricks.device,
                ),
                coefficients.geometry,
            ),
            routed_interaction_fraction,
        )

    def encode_stream_ids(
        self,
        coefficients: EncoderCoefficientStream,
        schedule: PackedTokenSchedule,
        routed_interaction_fraction=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a prepared prefix stream to categorical IDs."""

        code_latents = self.encoder.code_latents(
            prepare_encoder_input(coefficients, schedule),
            routed_interaction_fraction,
        )
        return (
            self.intercode.quantize_validated_latents_to_ids(code_latents),
            schedule.token_offsets,
        )

    def encode_ids(
        self,
        coefficients: CoefficientBatch,
        token_counts: tuple[int, ...],
        routed_interaction_fraction=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode to only categorical IDs and their packed document offsets."""

        stream, schedule = self.prepare_encoder_stream(
            coefficients,
            token_counts,
        )
        content_token_ids, content_offsets = self.encode_stream_ids(
            stream,
            schedule,
            routed_interaction_fraction,
        )
        framed = frame_coefficient_content_tokens(
            self.frame_header_codec,
            content_token_ids,
            content_offsets,
            coefficients.geometry,
        )
        return framed.token_ids, framed.document_offsets

    def prepare_frozen_serving_factors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare exact VQ operands outside compiled serving programs."""

        return self.intercode.prepare_frozen_serving_factors()

    def encode_stream_ids_with_frozen_factors(
        self,
        coefficients: EncoderCoefficientStream,
        schedule: PackedTokenSchedule,
        factors: tuple[torch.Tensor, torch.Tensor],
        routed_interaction_fraction=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode IDs using only caller-prepared VQ factor tensors."""

        code_latents = self.encoder.code_latents(
            prepare_encoder_input(coefficients, schedule),
            routed_interaction_fraction,
        )
        token_ids = (
            self.intercode.quantize_validated_latents_to_ids_with_frozen_factors(
                code_latents, factors
            )
        )
        return token_ids, schedule.token_offsets

    def validate_token_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Validate categorical ingress outside a compiled decoder body."""

        return self.intercode.validate_ids(token_ids)

    def decode_coefficients_from_validated_ids(
        self,
        token_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        header_token_ids: torch.Tensor,
        geometry: CoefficientGeometry,
        *,
        sparse_pair_count: int,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Decode validated IDs to only packed coefficient bricks."""

        declared_content_counts = self.frame_header_codec.decode(
            header_token_ids
        ).content_token_budget
        return self.decoder.coefficient_tensor(
            prepare_decoder_input(
                prepare_framed_token_input(
                    self.intercode.lookup_validated_ids(token_ids),
                    token_offsets,
                    header_token_ids,
                    declared_content_counts,
                    geometry.layout_coordinates,
                ),
                prepare_coefficient_destinations(geometry),
            ),
            pair_count=sparse_pair_count,
            routed_interaction_fraction=routed_interaction_fraction,
        )

    def decode_coefficients_from_validated_ids_with_frozen_factors(
        self,
        token_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        header_token_ids: torch.Tensor,
        geometry: CoefficientGeometry,
        factors: tuple[torch.Tensor, torch.Tensor],
        *,
        sparse_pair_count: int,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Decode validated IDs using only frozen VQ factor tensors."""

        declared_content_counts = self.frame_header_codec.decode(
            header_token_ids
        ).content_token_budget
        return self.decoder.coefficient_tensor(
            prepare_decoder_input(
                prepare_framed_token_input(
                    self.intercode.lookup_validated_ids_with_frozen_factors(
                        token_ids,
                        factors,
                    ),
                    token_offsets,
                    header_token_ids,
                    declared_content_counts,
                    geometry.layout_coordinates,
                ),
                prepare_coefficient_destinations(geometry),
            ),
            pair_count=sparse_pair_count,
            routed_interaction_fraction=routed_interaction_fraction,
        )

    def decode_coefficients_from_ids(
        self,
        token_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        header_token_ids: torch.Tensor,
        geometry: CoefficientGeometry,
        *,
        sparse_pair_count: int,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Validate categorical ingress, then decode only coefficients."""

        return self.decode_coefficients_from_validated_ids(
            self.validate_token_ids(token_ids),
            token_offsets,
            header_token_ids,
            geometry,
            sparse_pair_count=sparse_pair_count,
            routed_interaction_fraction=routed_interaction_fraction,
        )

    def decode_ids(
        self,
        framed_token_ids: torch.Tensor,
        framed_token_offsets: torch.Tensor,
        routed_interaction_fraction=None,
    ) -> MPSAEDecoderOutput:
        """Decode strictly from one self-describing categorical bitstream."""

        prepared = self.prepare_framed_decode(
            framed_token_ids,
            framed_token_offsets,
        )
        return self.decode_prepared_framed_ids(
            prepared,
            routed_interaction_fraction,
        )

    def prepare_framed_decode(
        self,
        framed_token_ids: torch.Tensor,
        framed_token_offsets: torch.Tensor,
    ) -> MPSAEFramedDecode:
        """Parse exact metadata outside the compiled decoder transaction."""

        stream = unframe_content_tokens(
            framed_token_ids,
            framed_token_offsets,
        )
        geometry = self._geometry_from_header_tokens(
            stream.header_token_ids
        )
        token_counts = tuple(
            int(value)
            for value in stream.content_document_offsets.diff()
        )
        return MPSAEFramedDecode(
            header_token_ids=stream.header_token_ids,
            content_token_ids=stream.content_token_ids,
            content_token_offsets=stream.content_document_offsets,
            declared_content_counts=(
                self.frame_header_codec.decode(
                    stream.header_token_ids
                ).content_token_budget
            ),
            geometry=geometry,
            sparse_pair_count=token_coefficient_pair_count(
                geometry,
                token_counts,
            ),
        )

    def decode_prepared_framed_ids(
        self,
        prepared: MPSAEFramedDecode,
        routed_interaction_fraction=None,
    ) -> MPSAEDecoderOutput:
        """Run the tensor decoder after exact public frame parsing."""

        return self.decoder(
            prepare_decoder_input(
                prepare_framed_token_input(
                    self.intercode.lookup(prepared.content_token_ids),
                    prepared.content_token_offsets,
                    prepared.header_token_ids,
                    prepared.declared_content_counts,
                    prepared.geometry.layout_coordinates,
                ),
                prepare_coefficient_destinations(prepared.geometry),
            ),
            prepared.geometry,
            pair_count=prepared.sparse_pair_count,
            routed_interaction_fraction=routed_interaction_fraction,
        )

    def decode_prefixes(
        self,
        encoding: MPSAEEncoding,
        coefficients: CoefficientBatch,
        source_documents: tuple[int, ...],
        prefix_counts: tuple[int, ...],
        routed_interaction_fraction=None,
    ) -> tuple[MPSAEDecoderOutput, CoefficientBatch]:
        """Decode heterogeneous training prefixes in one packed sparse pass."""

        prefixes: PackedTokenPrefixes = pack_token_prefixes(
            self.intercode.read_tokenization(encoding.tokens),
            encoding.encoder.token_offsets,
            coefficients,
            source_documents,
            prefix_counts,
        )
        prefix_count_tensor = torch.tensor(
            prefix_counts,
            dtype=prefixes.token_offsets.dtype,
            device=prefixes.token_offsets.device,
        )
        header_token_ids = self.frame_header_tokens(
            prefix_count_tensor,
            prefixes.geometry,
        )
        return (
            self.decoder(
                prepare_decoder_input(
                    prepare_framed_token_input(
                        prefixes.values,
                        prefixes.token_offsets,
                        header_token_ids,
                        prefix_count_tensor,
                        prefixes.geometry.layout_coordinates,
                    ),
                    prepare_coefficient_destinations(prefixes.geometry),
                ),
                prefixes.geometry,
                pair_count=prefixes.decoder_sparse_pair_count,
                routed_interaction_fraction=(
                    routed_interaction_fraction
                ),
            ),
            prefixes.targets,
        )

    def forward(
        self,
        coefficients: CoefficientBatch,
        token_counts: tuple[int, ...],
        routed_interaction_fraction=None,
    ) -> MPSAETrainingOutput:
        targets = pack_coefficient_morton_prefixes(
            coefficients,
            self.config.encoder_context_maximum_blocks,
            self.config.encoder_context_fraction,
        )
        stream = pack_encoder_morton_prefixes(
            targets,
            self.config.encoder_context_maximum_blocks,
        )
        schedule = prefix_token_schedule(stream, token_counts)
        encoding = self.encode_stream(
            stream,
            schedule,
            self.frame_header_tokens(
                torch.tensor(
                    token_counts,
                    dtype=torch.int64,
                    device=coefficients.bricks.device,
                ),
                targets.geometry,
            ),
            routed_interaction_fraction,
            self.capture_encoder_indexer_distillation,
        )
        decoding = self.decoder(
            prepare_decoder_input(
                prepare_framed_token_input(
                    self.intercode.read_tokenization(encoding.tokens),
                    encoding.encoder.token_offsets,
                    encoding.header_token_ids,
                    encoding.encoder.token_offsets.diff(),
                    targets.layout_coordinates,
                ),
                prepare_coefficient_destinations(targets.geometry),
            ),
            targets.geometry,
            pair_count=token_coefficient_pair_count(
                targets.geometry,
                token_counts,
            ),
            routed_interaction_fraction=routed_interaction_fraction,
            capture_indexer_distillation=(
                self.capture_decoder_indexer_distillation
            ),
        )
        return MPSAETrainingOutput(
            encoding=encoding,
            decoding=decoding,
            targets=targets,
            support=self._support_predictions(
                encoding.encoder.coefficient_states,
                decoding.coefficient_states,
                targets.document_offsets,
                encoding.encoder.token_offsets.diff(),
            ),
        )

    def forward_capacity(
        self,
        coefficients: CoefficientBatch,
        token_counts: torch.Tensor,
        *,
        token_capacity: int,
        sparse_pair_capacity: int,
        per_document_brick_capacity: int,
        routed_interaction_fraction=None,
    ) -> MPSAETrainingOutput:
        """Train variable token rates in one fixed masked execution lattice."""

        targets = pack_coefficient_morton_prefixes(
            coefficients,
            self.config.encoder_context_maximum_blocks,
            self.config.encoder_context_fraction,
        )
        stream = pack_encoder_morton_prefixes(
            targets,
            self.config.encoder_context_maximum_blocks,
        )
        schedule = prefix_token_capacity_schedule(
            stream,
            token_counts,
            token_capacity,
        )
        encoding = self.encode_stream(
            stream,
            schedule,
            self.frame_header_tokens(
                token_counts,
                targets.geometry,
            ),
            routed_interaction_fraction,
            self.capture_encoder_indexer_distillation,
        )
        coefficient_capacity = coefficient_execution_capacity(
            targets,
            per_document_brick_capacity,
        )
        decoding = self.decoder.forward_capacity(
            prepare_decoder_input(
                prepare_framed_token_input(
                    self.intercode.read_tokenization(encoding.tokens),
                    encoding.encoder.token_offsets,
                    encoding.header_token_ids,
                    encoding.encoder.token_offsets.diff(),
                    targets.layout_coordinates,
                ),
                prepare_coefficient_destinations(
                    targets.geometry,
                    coefficient_capacity,
                ),
            ),
            targets.geometry,
            coefficient_capacity,
            pair_capacity=sparse_pair_capacity,
            routed_interaction_fraction=routed_interaction_fraction,
            capture_indexer_distillation=(
                self.capture_decoder_indexer_distillation
            ),
        )
        return MPSAETrainingOutput(
            encoding=encoding,
            decoding=decoding,
            targets=targets,
            support=self._support_predictions(
                encoding.encoder.coefficient_states[
                    : targets.bricks.shape[0]
                ],
                decoding.coefficient_states,
                targets.document_offsets,
                encoding.encoder.token_offsets.diff(),
            ),
        )

    def forward_prepared_capacity(
        self,
        coefficients: CoefficientBatch,
        stream: EncoderCoefficientExecution,
        schedule: PackedTokenSchedule,
        coefficient_capacity: CoefficientExecutionCapacity,
        *,
        sparse_pair_capacity: int,
        prefix_numerators: tuple[int, ...],
        prefix_denominator: int,
        routed_interaction_fraction=None,
    ) -> MPSAETrainingOutput:
        """Consume fixed execution framing whose storage outlives the call."""

        encoding = self.encode_execution_capacity(
            stream,
            schedule,
            self.frame_header_tokens(
                schedule.token_offsets.diff(),
                coefficients.geometry,
            ),
            routed_interaction_fraction,
            self.capture_encoder_indexer_distillation,
        )
        prefixes = pack_token_fraction_prefixes_capacity(
            self.intercode.read_tokenization(encoding.tokens),
            encoding.encoder.token_offsets,
            self.frame_header_codec,
            coefficients,
            prefix_numerators,
            prefix_denominator,
        )
        prefix_coefficient_capacity = coefficient_execution_capacity(
            prefixes.targets,
            self.config.encoder_context_maximum_blocks,
        )
        decoding = self.decoder.forward_capacity(
            prepare_decoder_input(
                prepare_framed_token_input(
                    prefixes.values,
                    prefixes.token_offsets,
                    prefixes.header_token_ids,
                    prefixes.declared_content_counts,
                    prefixes.targets.layout_coordinates,
                ),
                prepare_coefficient_destinations(
                    prefixes.targets.geometry,
                    prefix_coefficient_capacity,
                ),
            ),
            prefixes.targets.geometry,
            prefix_coefficient_capacity,
            pair_capacity=sparse_pair_capacity,
            routed_interaction_fraction=routed_interaction_fraction,
            capture_indexer_distillation=(
                self.capture_decoder_indexer_distillation
            ),
        )
        return MPSAETrainingOutput(
            encoding=encoding,
            decoding=decoding,
            targets=prefixes.targets,
            support=self._support_predictions(
                encoding.encoder.coefficient_states.index_select(
                    0,
                    prefixes.source_coefficient_indices,
                ),
                decoding.coefficient_states,
                prefixes.targets.document_offsets,
                prefixes.declared_content_counts,
            ),
        )


class MPSAETrainingProgram(nn.Module):
    """Construction-sized masked execution wrapper around one codec."""

    def __init__(
        self,
        codec: MPSAECodec,
        *,
        token_capacity: int,
        sparse_pair_capacity: int,
        prefix_numerators: tuple[int, ...],
        prefix_denominator: int,
    ) -> None:
        super().__init__()
        self.codec = codec
        self.token_capacity = token_capacity
        self.sparse_pair_capacity = sparse_pair_capacity
        self.prefix_numerators = prefix_numerators
        self.prefix_denominator = prefix_denominator

    def forward(
        self,
        coefficients: CoefficientBatch,
        stream: EncoderCoefficientExecution,
        token_counts: torch.Tensor,
        coefficient_capacity: CoefficientExecutionCapacity,
    ) -> MPSAETrainingOutput:
        schedule = prefix_token_capacity_schedule(
            stream,
            token_counts,
            self.token_capacity,
        )
        return self.codec.forward_prepared_capacity(
            coefficients,
            stream,
            schedule,
            coefficient_capacity,
            sparse_pair_capacity=self.sparse_pair_capacity,
            prefix_numerators=self.prefix_numerators,
            prefix_denominator=self.prefix_denominator,
        )


__all__ = [
    "MPSAECodec",
    "MPSAEEncoding",
    "MPSAEFramedDecode",
    "MPSAETrainingOutput",
    "MPSAETrainingProgram",
]
