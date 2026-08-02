"""Continuous scale-major Morton-causal Spectral Image Tokenizer."""

from typing import NamedTuple

import torch
from torch import nn

from src.data import (
    CoefficientBatch,
    PackedSpectralPatches,
    reconstruct_spectral_patches,
)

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
    """Continuous latents, scale patches, and reconstructed coefficients."""

    encoding: ContinuousSITEncoding
    decoding: ContinuousSITDecoding
    coefficients: CoefficientBatch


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

    def encode(
        self,
        patches: PackedSpectralPatches,
    ) -> ContinuousSITEncoding:
        return self.encoder(patches)

    def decode(
        self,
        encoding: ContinuousSITEncoding,
    ) -> ContinuousSITDecoding:
        return self.decoder(encoding)

    def forward(
        self,
        patches: PackedSpectralPatches,
    ) -> ContinuousSITOutput:
        encoding = self.encode(patches)
        decoding = self.decode(encoding)
        return ContinuousSITOutput(
            encoding=encoding,
            decoding=decoding,
            coefficients=reconstruct_spectral_patches(
                decoding.scale_values,
                decoding.framing,
            ),
        )


__all__ = [
    "ContinuousSITOutput",
    "ContinuousSpectralImageTokenizer",
]
