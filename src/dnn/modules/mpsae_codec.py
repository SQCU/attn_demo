"""End-to-end composition of the MPSAE encoder, vocabulary, and decoder."""

from typing import NamedTuple

import torch
from torch import nn

from de_fault_transformer.model import TransformerModel
from de_fault_transformer.sparse_cross import (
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
    coefficient_execution_capacity,
    pack_encoder_morton_prefixes,
    pack_token_prefixes,
    prefix_token_capacity_schedule,
    prefix_token_schedule,
    token_coefficient_pair_count,
)

from .morton_embedding import (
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
from .sparse_vq import CodexIIITokenization


class MPSAEEncoding(NamedTuple):
    """Continuous causal states and the categorical public token stream."""

    encoder: MPSAEEncoderOutput
    tokens: CodexIIITokenization


class MPSAETrainingOutput(NamedTuple):
    """Differentiable hard-token reconstruction from one coefficient pack."""

    encoding: MPSAEEncoding
    decoding: MPSAEDecoderOutput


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
        encoder_addresses = PackedMortonFourierEmbedding(
            config.coefficient_address,
            device=device,
            dtype=dtype,
        )
        encoder_embedding = PackedSplitEmbedding(
            config.coefficient_dim,
            config.encoder_backbone.hidden_dim,
            encoder_addresses,
            bias=config.projection_bias,
            device=device,
            dtype=dtype,
        )
        encoder_backbone = TransformerModel(
            config.encoder_backbone,
            device=device,
        ).to(dtype=dtype)
        encoder_readout = CausalTokenLatentReadout(
            config.encoder_backbone.hidden_dim,
            config.code_dim,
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
            config.code_dim,
            config.vocabulary,
            device=device,
            dtype=dtype,
        )

        token_addresses = PackedMortonFourierEmbedding(
            config.token_address,
            device=device,
            dtype=dtype,
        )
        token_embedding = PackedSplitEmbedding(
            config.code_dim,
            config.decoder_backbone.hidden_dim,
            token_addresses,
            bias=config.projection_bias,
            device=device,
            dtype=dtype,
        )
        decoder_backbone = TransformerModel(
            config.decoder_backbone,
            device=device,
        ).to(dtype=dtype)
        decoder_addresses = PackedMortonFourierEmbedding(
            config.coefficient_address,
            device=device,
            dtype=dtype,
        )
        coefficient_write = SparseCrossWriteLayer(
            SparseCrossWriteLayerConfig(
                source_dim=config.decoder_backbone.hidden_dim,
                destination_dim=config.coefficient_address.dimension,
                index_heads=config.routing.index_heads,
                index_head_dim=config.routing.index_head_dim,
                route_capacity=config.routing.route_capacity,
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
            ),
            device=device,
            dtype=dtype,
        )
        self.decoder = MPSAEDecoder(
            token_embedding,
            decoder_backbone,
            decoder_addresses,
            coefficient_write,
        )
        self.config = config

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
        )
        return stream, prefix_token_schedule(stream, token_counts)

    def encode_stream(
        self,
        coefficients: EncoderCoefficientStream,
        schedule: PackedTokenSchedule,
        routed_interaction_fraction=None,
    ) -> MPSAEEncoding:
        encoder = self.encoder(
            coefficients,
            schedule,
            routed_interaction_fraction,
        )
        return MPSAEEncoding(
            encoder=encoder,
            tokens=self.intercode(encoder.code_latents),
        )

    def encode_execution_capacity(
        self,
        coefficients: EncoderCoefficientExecution,
        schedule: PackedTokenSchedule,
        routed_interaction_fraction=None,
    ) -> MPSAEEncoding:
        """Encode fixed storage whose semantics live in packed mask geometry."""

        encoder = self.encoder.forward_execution_capacity(
            coefficients,
            schedule,
            routed_interaction_fraction,
        )
        return MPSAEEncoding(
            encoder=encoder,
            tokens=self.intercode(encoder.code_latents),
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
            coefficients,
            schedule,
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
        return self.encode_stream_ids(
            stream,
            schedule,
            routed_interaction_fraction,
        )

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
            coefficients,
            schedule,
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
        geometry: CoefficientGeometry,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Decode validated IDs to only packed coefficient bricks."""

        return self.decoder.coefficient_tensor(
            self.intercode.lookup_validated_ids(token_ids),
            token_offsets,
            geometry,
            pair_count=pair_count,
            routed_interaction_fraction=routed_interaction_fraction,
        )

    def decode_coefficients_from_validated_ids_with_frozen_factors(
        self,
        token_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        geometry: CoefficientGeometry,
        factors: tuple[torch.Tensor, torch.Tensor],
        *,
        pair_count: int,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Decode validated IDs using only frozen VQ factor tensors."""

        return self.decoder.coefficient_tensor(
            self.intercode.lookup_validated_ids_with_frozen_factors(
                token_ids,
                factors,
            ),
            token_offsets,
            geometry,
            pair_count=pair_count,
            routed_interaction_fraction=routed_interaction_fraction,
        )

    def decode_coefficients_from_ids(
        self,
        token_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        geometry: CoefficientGeometry,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
    ) -> torch.Tensor:
        """Validate categorical ingress, then decode only coefficients."""

        return self.decode_coefficients_from_validated_ids(
            self.validate_token_ids(token_ids),
            token_offsets,
            geometry,
            pair_count=pair_count,
            routed_interaction_fraction=routed_interaction_fraction,
        )

    def decode_ids(
        self,
        token_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        geometry: CoefficientGeometry,
        *,
        pair_count: int,
        routed_interaction_fraction=None,
    ) -> MPSAEDecoderOutput:
        """Decode strictly from categorical IDs and public document framing."""

        return self.decoder(
            self.intercode.lookup(token_ids),
            token_offsets,
            geometry,
            pair_count=pair_count,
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
        return (
            self.decoder(
                prefixes.values,
                prefixes.token_offsets,
                prefixes.geometry,
                pair_count=prefixes.decoder_sparse_cross_pair_count,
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
        stream, schedule = self.prepare_encoder_stream(
            coefficients,
            token_counts,
        )
        encoding = self.encode_stream(
            stream,
            schedule,
            routed_interaction_fraction,
        )
        decoding = self.decoder(
            self.intercode.read_tokenization(encoding.tokens),
            encoding.encoder.token_offsets,
            coefficients.geometry,
            pair_count=token_coefficient_pair_count(
                coefficients.geometry,
                token_counts,
            ),
            routed_interaction_fraction=routed_interaction_fraction,
        )
        return MPSAETrainingOutput(
            encoding=encoding,
            decoding=decoding,
        )

    def forward_capacity(
        self,
        coefficients: CoefficientBatch,
        token_counts: torch.Tensor,
        *,
        token_capacity: int,
        pair_capacity: int,
        per_document_brick_capacity: int,
        routed_interaction_fraction=None,
    ) -> MPSAETrainingOutput:
        """Train variable token rates in one fixed masked execution lattice."""

        stream = pack_encoder_morton_prefixes(
            coefficients,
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
            routed_interaction_fraction,
        )
        decoding = self.decoder.forward_capacity(
            self.intercode.read_tokenization(encoding.tokens),
            encoding.encoder.token_offsets,
            encoding.encoder.token_valid,
            coefficients.geometry,
            coefficient_execution_capacity(
                coefficients,
                per_document_brick_capacity,
            ),
            pair_capacity=pair_capacity,
            routed_interaction_fraction=routed_interaction_fraction,
        )
        return MPSAETrainingOutput(
            encoding=encoding,
            decoding=decoding,
        )

    def forward_prepared_capacity(
        self,
        coefficients: CoefficientBatch,
        stream: EncoderCoefficientExecution,
        schedule: PackedTokenSchedule,
        coefficient_capacity: CoefficientExecutionCapacity,
        *,
        pair_capacity: int,
        routed_interaction_fraction=None,
    ) -> MPSAETrainingOutput:
        """Consume fixed execution framing whose storage outlives the call."""

        encoding = self.encode_execution_capacity(
            stream,
            schedule,
            routed_interaction_fraction,
        )
        decoding = self.decoder.forward_capacity(
            self.intercode.read_tokenization(encoding.tokens),
            encoding.encoder.token_offsets,
            encoding.encoder.token_valid,
            coefficients.geometry,
            coefficient_capacity,
            pair_capacity=pair_capacity,
            routed_interaction_fraction=routed_interaction_fraction,
        )
        return MPSAETrainingOutput(
            encoding=encoding,
            decoding=decoding,
        )


class MPSAETrainingProgram(nn.Module):
    """Construction-sized masked execution wrapper around one codec."""

    def __init__(
        self,
        codec: MPSAECodec,
        *,
        token_capacity: int,
        pair_capacity: int,
    ) -> None:
        super().__init__()
        self.codec = codec
        self.token_capacity = token_capacity
        self.pair_capacity = pair_capacity

    def forward(
        self,
        coefficients: CoefficientBatch,
        stream: EncoderCoefficientExecution,
        token_counts: torch.Tensor,
        coefficient_capacity: CoefficientExecutionCapacity,
        routed_interaction_fraction: torch.Tensor,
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
            pair_capacity=self.pair_capacity,
            routed_interaction_fraction=routed_interaction_fraction,
        )


__all__ = [
    "MPSAECodec",
    "MPSAEEncoding",
    "MPSAETrainingOutput",
    "MPSAETrainingProgram",
]
