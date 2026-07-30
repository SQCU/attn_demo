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
    CoefficientGeometry,
    PackedTokenPrefixes,
    PackedTokenSchedule,
    pack_token_prefixes,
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

    def encode(
        self,
        coefficients: CoefficientBatch,
        schedule: PackedTokenSchedule,
    ) -> MPSAEEncoding:
        encoder = self.encoder(coefficients, schedule)
        return MPSAEEncoding(
            encoder=encoder,
            tokens=self.intercode(encoder.code_latents),
        )

    def encode_ids(
        self,
        coefficients: CoefficientBatch,
        schedule: PackedTokenSchedule,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode to only categorical IDs and their packed document offsets."""

        code_latents = self.encoder.code_latents(coefficients, schedule)
        return (
            self.intercode.quantize_validated_latents_to_ids(code_latents),
            schedule.token_offsets,
        )

    def prepare_frozen_serving_factors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare exact VQ operands outside compiled serving programs."""

        return self.intercode.prepare_frozen_serving_factors()

    def encode_ids_with_frozen_factors(
        self,
        coefficients: CoefficientBatch,
        schedule: PackedTokenSchedule,
        factors: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode IDs using only caller-prepared VQ factor tensors."""

        code_latents = self.encoder.code_latents(coefficients, schedule)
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
    ) -> torch.Tensor:
        """Decode validated IDs to only packed coefficient bricks."""

        return self.decoder.coefficient_tensor(
            self.intercode.lookup_validated_ids(token_ids),
            token_offsets,
            geometry,
            pair_count=pair_count,
        )

    def decode_coefficients_from_validated_ids_with_frozen_factors(
        self,
        token_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        geometry: CoefficientGeometry,
        factors: tuple[torch.Tensor, torch.Tensor],
        *,
        pair_count: int,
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
        )

    def decode_coefficients_from_ids(
        self,
        token_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        geometry: CoefficientGeometry,
        *,
        pair_count: int,
    ) -> torch.Tensor:
        """Validate categorical ingress, then decode only coefficients."""

        return self.decode_coefficients_from_validated_ids(
            self.validate_token_ids(token_ids),
            token_offsets,
            geometry,
            pair_count=pair_count,
        )

    def decode_ids(
        self,
        token_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        geometry: CoefficientGeometry,
        *,
        pair_count: int,
    ) -> MPSAEDecoderOutput:
        """Decode strictly from categorical IDs and public document framing."""

        return self.decoder(
            self.intercode.lookup(token_ids),
            token_offsets,
            geometry,
            pair_count=pair_count,
        )

    def decode_prefixes(
        self,
        encoding: MPSAEEncoding,
        coefficients: CoefficientBatch,
        source_documents: tuple[int, ...],
        prefix_counts: tuple[int, ...],
    ) -> tuple[MPSAEDecoderOutput, CoefficientBatch]:
        """Decode heterogeneous training prefixes in one packed sparse pass."""

        prefixes: PackedTokenPrefixes = pack_token_prefixes(
            encoding.tokens.passthrough,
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
                pair_count=prefixes.sparse_cross_pair_count,
            ),
            prefixes.targets,
        )

    def forward(
        self,
        coefficients: CoefficientBatch,
        schedule: PackedTokenSchedule,
    ) -> MPSAETrainingOutput:
        encoding = self.encode(coefficients, schedule)
        decoding = self.decoder(
            encoding.tokens.passthrough,
            encoding.encoder.token_offsets,
            coefficients.geometry,
            pair_count=schedule.sparse_cross_pair_count,
        )
        return MPSAETrainingOutput(
            encoding=encoding,
            decoding=decoding,
        )


__all__ = [
    "MPSAECodec",
    "MPSAEEncoding",
    "MPSAETrainingOutput",
]
