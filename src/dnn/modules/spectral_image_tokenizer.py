"""Continuous scale-major Morton-causal Spectral Image Tokenizer."""

from typing import NamedTuple

import torch
from torch import nn
from de_fault_transformer.factorized_projection import (
    FactorizedProjectionRegularization,
)
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
)

from src.data import PackedSpectralPatches, SpectralMetadataTokenInput

from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_decoder import (
    ContinuousSITDecoder,
    ContinuousSITDecoding,
)
from .spectral_image_tokenizer_encoder import (
    ContinuousSITEncoder,
    ContinuousSITEncoding,
)


class ContinuousSITOutput(NamedTuple):
    """Continuous latents and scale-local decoder outputs."""

    encoding: ContinuousSITEncoding
    decoding: ContinuousSITDecoding


class ContinuousSpectralImageTokenizer(nn.Module):
    """Compose the paper's tokenizer without a discrete quantizer."""

    def __init__(
        self,
        config: ContinuousSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = ContinuousSITEncoder(
            config,
            device=device,
            dtype=dtype,
        )
        self.decoder = ContinuousSITDecoder(
            config,
            device=device,
            dtype=dtype,
        )
        self.config = config

    def prepare_compiled_execution_(
        self,
        *,
        maximum_documents: int | None = None,
    ) -> "ContinuousSpectralImageTokenizer":
        self.encoder.prepare_compiled_execution_(
            maximum_documents=maximum_documents,
        )
        self.decoder.prepare_compiled_execution_(
            maximum_documents=maximum_documents,
        )
        return self

    def update_sparse_router_bias_(self) -> None:
        self.encoder.update_sparse_router_bias_()
        self.decoder.update_sparse_router_bias_()

    def refresh_low_precision_training_state_(self) -> None:
        self.encoder.refresh_low_precision_training_state_()
        self.decoder.refresh_low_precision_training_state_()

    def projection_regularization(
        self,
    ) -> FactorizedProjectionRegularization:
        encoder = self.encoder.projection_regularization()
        decoder = self.decoder.projection_regularization()
        return FactorizedProjectionRegularization(
            total=0.5 * (encoder.total + decoder.total),
            strips=0.5 * (encoder.strips + decoder.strips),
            bases=0.5 * (encoder.bases + decoder.bases),
        )

    def encode(
        self,
        patches: PackedSpectralPatches,
        metadata_rows: PackedIntegerDescriptorRows,
    ) -> ContinuousSITEncoding:
        return self.encoder(patches, metadata_rows)

    def decode_metadata_tokens(
        self,
        encoding: ContinuousSITEncoding,
    ) -> PackedIntegerDescriptorRows:
        """Recover exact public descriptor rows from literal prefix IDs."""

        return self.encoder.metadata_rvq.decode(
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
        )

    def decode(
        self,
        encoding: ContinuousSITEncoding,
        prepared: SpectralMetadataTokenInput,
    ) -> ContinuousSITDecoding:
        return self.decoder(encoding, prepared)

    def forward(
        self,
        encoding: ContinuousSITEncoding,
        prepared: SpectralMetadataTokenInput,
    ) -> ContinuousSITOutput:
        decoding = self.decode(encoding, prepared)
        return ContinuousSITOutput(
            encoding=encoding,
            decoding=decoding,
        )


__all__ = [
    "ContinuousSITOutput",
    "ContinuousSpectralImageTokenizer",
]
