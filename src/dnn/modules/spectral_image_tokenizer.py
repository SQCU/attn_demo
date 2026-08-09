"""Continuous scale-major Morton-causal Spectral Image Tokenizer."""

from typing import NamedTuple

import torch
from torch import nn
from de_fault_transformer.factorized_projection import (
    FactorizedProjectionRegularization,
    Scalar2Of4OptimizerParameter,
)
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from src.data import DecoderExecutionTensorPacket, EncoderTensorPacket

from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_decoder import (
    ContinuousSITDecoder,
    ContinuousSITDecoding,
)
from .spectral_image_tokenizer_encoder import (
    ContinuousSITEncoder,
    ContinuousSITEncoderForward,
    ContinuousSITEncoding,
)
from .epsilon_successor import (
    EpsilonSuccessorPredictions,
    EpsilonSuccessorPredictor,
)


def _identity_states(value: torch.Tensor) -> torch.Tensor:
    """Return trunk states unchanged so support heads act as a control."""

    return value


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
        self.epsilon_successor = (
            None
            if config.epsilon_successor is None
            else EpsilonSuccessorPredictor(
                config.epsilon_successor,
                input_dim=config.hidden_dim,
                device=device,
                dtype=dtype,
            )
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
        if self.epsilon_successor is not None:
            self.epsilon_successor.prepare_compiled_execution_()
        return self

    def update_sparse_router_bias_(self) -> None:
        self.encoder.update_sparse_router_bias_()
        self.decoder.update_sparse_router_bias_()

    def refresh_low_precision_training_state_(self) -> None:
        self.encoder.refresh_low_precision_training_state_()
        self.decoder.refresh_low_precision_training_state_()

    def initialize_metadata_rvq_from_rows_(
        self,
        metadata_rvq_values: torch.Tensor,
    ) -> None:
        """Initialize the public metadata vocabulary from prepared rows."""

        self.encoder.initialize_metadata_rvq_from_rows_(
            metadata_rvq_values
        )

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

    def scalar_2of4_optimizer_parameters(
        self,
    ) -> tuple[Scalar2Of4OptimizerParameter, ...]:
        return tuple(
            Scalar2Of4OptimizerParameter(
                parameter=specification.parameter,
                weight=0.5 * specification.weight,
                component=specification.component,
                snap_to_support=specification.snap_to_support,
            )
            for specification in (
                self.encoder.scalar_2of4_optimizer_parameters()
                + self.decoder.scalar_2of4_optimizer_parameters()
            )
        )

    def fused_optimizer_epilogues(self):
        epilogues = []
        for module in self.modules():
            if module is self:
                continue
            producer = getattr(module, "fused_optimizer_epilogues", None)
            if producer is not None:
                epilogues.extend(producer())
        return tuple(epilogues)

    def encode(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> ContinuousSITEncoding:
        return self.encoder(encoder_tensors)

    def encode_with_auxiliary(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> ContinuousSITEncoderForward:
        return self.encoder.forward_with_auxiliary(encoder_tensors)

    def predict_epsilon_successors(
        self,
        encoded: ContinuousSITEncoderForward,
        decoding: ContinuousSITDecoding,
        decoder_tensors: DecoderExecutionTensorPacket,
        conditions: torch.Tensor,
    ) -> EpsilonSuccessorPredictions:
        states = encoded.auxiliary_states
        (
            decoder_document_offsets,
            decoder_positions,
            decoder_content_indices,
            _decoder_scale_sequence_indices,
        ) = decoder_tensors
        observe = (
            torch.Tensor.detach
            if self.config.epsilon_successor.probe_only
            else _identity_states
        )
        return self.epsilon_successor(
            observe(states.final_states),
            observe(states.embedding_states),
            states.document_offsets,
            states.positions,
            states.content_indices,
            observe(decoding.states),
            decoder_document_offsets,
            decoder_positions,
            decoder_content_indices,
            conditions,
        )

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
        decoder_tensors: DecoderExecutionTensorPacket,
    ) -> ContinuousSITDecoding:
        return self.decoder(encoding, decoder_tensors)

    def forward(
        self,
        encoding: ContinuousSITEncoding,
        decoder_tensors: DecoderExecutionTensorPacket,
    ) -> ContinuousSITOutput:
        decoding = self.decode(encoding, decoder_tensors)
        return ContinuousSITOutput(
            encoding=encoding,
            decoding=decoding,
        )


__all__ = [
    "ContinuousSITOutput",
    "ContinuousSpectralImageTokenizer",
]
