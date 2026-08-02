"""End-to-end composition of the MPSAE encoder, vocabulary, and decoder."""

import math
from typing import NamedTuple

import torch
from torch import nn

from de_fault_transformer.model import TransformerModel
from src.data import (
    CoefficientBatch,
    CoefficientGeometry,
    EncoderCoefficientExecution,
    EncoderCoefficientStream,
    PackedTokenPrefixes,
    coefficient_frame_header_tokens,
    coefficient_geometry,
    coefficient_geometry_from_frame_headers,
    frame_coefficient_content_tokens,
    pack_coefficient_morton_prefixes,
    pack_coefficient_prefix_counts,
    pack_encoder_morton_prefixes,
    pack_token_prefixes,
    prepare_encoder_input,
    prepare_framed_token_input,
    unframe_content_tokens,
)
from src.data.frame_header import OrderedFrameHeaderCodec

from .morton_embedding import (
    PackedFramedTokenEmbedding,
    PackedMortonFourierEmbedding,
    PackedSplitEmbedding,
)
from .mpsae_config import MPSAEConfig
from .mpsae_decoder import MPSAEDecoder, MPSAEDecoderOutput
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
        self.decoder = MPSAEDecoder(
            token_embedding,
            decoder_backbone,
            nn.Linear(
                config.decoder_backbone.hidden_dim,
                config.coefficient_dim,
                bias=config.projection_bias,
                device=device,
                dtype=dtype,
            ),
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
                config.decoder_backbone.hidden_dim,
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
        block_counts: tuple[int, ...] | None = None,
    ) -> EncoderCoefficientStream:
        """Apply one caller-visible Morton prefix without resampling rows."""

        targets = pack_coefficient_morton_prefixes(
            coefficients,
            self.config.encoder_context_maximum_blocks,
            self.config.encoder_context_fraction,
        )
        if block_counts is not None:
            targets = pack_coefficient_prefix_counts(targets, block_counts)
        return pack_encoder_morton_prefixes(
            targets,
            self.config.encoder_context_maximum_blocks,
        )

    def encode_stream(
        self,
        coefficients: EncoderCoefficientStream,
        header_token_ids: torch.Tensor,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEEncoding:
        encoder = self.encoder(
            prepare_encoder_input(coefficients),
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
        header_token_ids: torch.Tensor,
        routed_interaction_fraction=None,
        capture_indexer_distillation: bool = False,
    ) -> MPSAEEncoding:
        """Encode fixed storage whose semantics live in packed mask geometry."""

        encoder = self.encoder(
            prepare_encoder_input(coefficients),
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
        block_counts: tuple[int, ...] | None = None,
        routed_interaction_fraction=None,
    ) -> MPSAEEncoding:
        """Encode only the configured causal prefix of complete documents."""

        stream = self.prepare_encoder_stream(
            coefficients,
            block_counts,
        )
        return self.encode_stream(
            stream,
            self.frame_header_tokens(
                stream.document_offsets.diff(),
                coefficients.geometry,
            ),
            routed_interaction_fraction,
        )

    def encode_stream_ids(
        self,
        coefficients: EncoderCoefficientStream,
        routed_interaction_fraction=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a prepared prefix stream to categorical IDs."""

        code_latents = self.encoder.code_latents(
            prepare_encoder_input(coefficients),
            routed_interaction_fraction,
        )
        return (
            self.intercode.quantize_validated_latents_to_ids(code_latents),
            coefficients.document_offsets,
        )

    def encode_ids(
        self,
        coefficients: CoefficientBatch,
        block_counts: tuple[int, ...] | None = None,
        routed_interaction_fraction=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode to only categorical IDs and their packed document offsets."""

        stream = self.prepare_encoder_stream(
            coefficients,
            block_counts,
        )
        content_token_ids, content_offsets = self.encode_stream_ids(
            stream,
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
        factors: tuple[torch.Tensor, torch.Tensor],
        routed_interaction_fraction=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode IDs using only caller-prepared VQ factor tensors."""

        code_latents = self.encoder.code_latents(
            prepare_encoder_input(coefficients),
            routed_interaction_fraction,
        )
        token_ids = (
            self.intercode.quantize_validated_latents_to_ids_with_frozen_factors(
                code_latents, factors
            )
        )
        return token_ids, coefficients.document_offsets

    def validate_token_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Validate categorical ingress outside a compiled decoder body."""

        return self.intercode.validate_ids(token_ids)

    def decode_coefficients_from_validated_ids(
        self,
        token_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        header_token_ids: torch.Tensor,
        geometry: CoefficientGeometry,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Decode validated IDs to only packed coefficient bricks."""

        declared_content_counts = self.frame_header_codec.decode(
            header_token_ids
        ).content_token_budget
        return self.decoder.coefficient_tensor(
            prepare_framed_token_input(
                self.intercode.lookup_validated_ids(token_ids),
                token_offsets,
                header_token_ids,
                declared_content_counts,
                geometry.layout_coordinates,
            ),
            routed_interaction_fraction=routed_interaction_fraction,
        )

    def decode_coefficients_from_validated_ids_with_frozen_factors(
        self,
        token_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        header_token_ids: torch.Tensor,
        geometry: CoefficientGeometry,
        factors: tuple[torch.Tensor, torch.Tensor],
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Decode validated IDs using only frozen VQ factor tensors."""

        declared_content_counts = self.frame_header_codec.decode(
            header_token_ids
        ).content_token_budget
        return self.decoder.coefficient_tensor(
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
            routed_interaction_fraction=routed_interaction_fraction,
        )

    def decode_coefficients_from_ids(
        self,
        token_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        header_token_ids: torch.Tensor,
        geometry: CoefficientGeometry,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Validate categorical ingress, then decode only coefficients."""

        return self.decode_coefficients_from_validated_ids(
            self.validate_token_ids(token_ids),
            token_offsets,
            header_token_ids,
            geometry,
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
        )

    def decode_prepared_framed_ids(
        self,
        prepared: MPSAEFramedDecode,
        routed_interaction_fraction=None,
    ) -> MPSAEDecoderOutput:
        """Run the tensor decoder after exact public frame parsing."""

        return self.decoder(
            prepare_framed_token_input(
                self.intercode.lookup(prepared.content_token_ids),
                prepared.content_token_offsets,
                prepared.header_token_ids,
                prepared.declared_content_counts,
                prepared.geometry.layout_coordinates,
            ),
            prepared.geometry,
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
                prepare_framed_token_input(
                    prefixes.values,
                    prefixes.token_offsets,
                    header_token_ids,
                    prefix_count_tensor,
                    prefixes.geometry.layout_coordinates,
                ),
                prefixes.geometry,
                routed_interaction_fraction=(
                    routed_interaction_fraction
                ),
            ),
            prefixes.targets,
        )

    def forward(
        self,
        coefficients: CoefficientBatch,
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
        encoding = self.encode_stream(
            stream,
            self.frame_header_tokens(
                stream.document_offsets.diff(),
                targets.geometry,
            ),
            routed_interaction_fraction,
            self.capture_encoder_indexer_distillation,
        )
        decoding = self.decoder(
            prepare_framed_token_input(
                self.intercode.read_tokenization(encoding.tokens),
                encoding.encoder.token_offsets,
                encoding.header_token_ids,
                encoding.encoder.token_offsets.diff(),
                targets.layout_coordinates,
            ),
            targets.geometry,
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

    def forward_prepared_capacity(
        self,
        coefficients: CoefficientBatch,
        stream: EncoderCoefficientExecution,
        routed_interaction_fraction=None,
    ) -> MPSAETrainingOutput:
        """Reconstruct each live coefficient row from its aligned token row."""

        encoding = self.encode_prepared_training(
            coefficients,
            stream,
            routed_interaction_fraction,
        )
        decoding = self.decoder(
            prepare_framed_token_input(
                self.intercode.read_tokenization(encoding.tokens),
                encoding.encoder.token_offsets,
                encoding.header_token_ids,
                encoding.encoder.token_offsets.diff(),
                coefficients.layout_coordinates,
            ),
            coefficients.geometry,
            routed_interaction_fraction=routed_interaction_fraction,
            capture_indexer_distillation=(
                self.capture_decoder_indexer_distillation
            ),
        )
        return MPSAETrainingOutput(
            encoding=encoding,
            decoding=decoding,
            targets=coefficients,
            support=self._support_predictions(
                encoding.encoder.coefficient_states[
                    : coefficients.bricks.shape[0]
                ],
                decoding.coefficient_states,
                coefficients.document_offsets,
                coefficients.document_offsets.diff(),
            ),
        )

    def encode_prepared_training(
        self,
        coefficients: CoefficientBatch,
        stream: EncoderCoefficientExecution,
        routed_interaction_fraction=None,
    ) -> MPSAEEncoding:
        """Encode one token at every live coefficient sequence position."""

        return self.encode_execution_capacity(
            stream,
            self.frame_header_tokens(
                stream.document_offsets.diff(),
                coefficients.geometry,
            ),
            routed_interaction_fraction,
            self.capture_encoder_indexer_distillation,
        )


class MPSAETrainingProgram(nn.Module):
    """Construction-sized masked execution wrapper around one codec."""

    def __init__(
        self,
        codec: MPSAECodec,
    ) -> None:
        super().__init__()
        self.codec = codec

    def forward(
        self,
        coefficients: CoefficientBatch,
        stream: EncoderCoefficientExecution,
        routed_interaction_fraction: torch.Tensor | None,
    ) -> MPSAETrainingOutput:
        return self.codec.forward_prepared_capacity(
            coefficients,
            stream,
            routed_interaction_fraction,
        )


__all__ = [
    "MPSAECodec",
    "MPSAEEncoding",
    "MPSAEFramedDecode",
    "MPSAETrainingOutput",
    "MPSAETrainingProgram",
]
