"""Opt-in stochastic support and latent routing around continuous SIT.

The accepted continuous SIT encoder and decoder remain unchanged.  This module
constructs successor configurations which sample coefficient support before
that encoder or sample exact-zero latent rows between that encoder and decoder.
The first experiment deliberately retains sequence geometry: it measures
whether learned information selection is trainable before introducing a sparse
address serialization.
"""

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from de_fault_transformer.causal_auxiliary_head import (
    CausalAuxiliaryHead,
    CausalAuxiliaryHeadConfig,
)
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQTokenLayout,
    PackedIntegerMetadataTokens,
)
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingConfig,
    prepare_packed_literal_prefix_layout,
)

from src.data import EncoderTensorPacket

from .spectral_image_tokenizer import ContinuousSpectralImageTokenizer
from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_encoder import (
    ContinuousSITEncoderAuxiliaryStates,
    ContinuousSITEncoding,
)


@dataclass(frozen=True, slots=True)
class StochasticCoefficientSupportConfig:
    """Configuration for sampled four-successor coefficient support."""

    head: CausalAuxiliaryHeadConfig
    relative_epsilon: float
    target_epsilon_index: int
    temperature: float
    initial_full_mask_probability: float
    scale_cells_per_patch: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class StochasticLatentEmissionConfig:
    """Configuration for exact-zero central latent emission gates."""

    temperature: float
    initial_retention_probability: float
    normalization_epsilon: float


@dataclass(frozen=True, slots=True)
class StochasticSITRoutingConfig:
    """Independent A and B routing attachments."""

    coefficient_support: StochasticCoefficientSupportConfig | None
    latent_emission: StochasticLatentEmissionConfig | None


class StraightThroughCategoricalRouting(NamedTuple):
    """One sampled categorical row and its differentiable distribution."""

    selection: torch.Tensor
    probabilities: torch.Tensor
    category_ids: torch.Tensor


class StraightThroughBinaryRouting(NamedTuple):
    """One sampled binary row and its differentiable probability."""

    gates: torch.Tensor
    probabilities: torch.Tensor


class StochasticCoefficientSupportRouting(NamedTuple):
    """Sampled local successor support and retained coefficient packet."""

    encoder_tensors: EncoderTensorPacket
    logits: torch.Tensor
    probabilities: torch.Tensor
    sampled_mask_ids: torch.Tensor
    child_gates: torch.Tensor
    expected_child_retention: torch.Tensor
    sampled_child_retention: torch.Tensor


class StochasticLatentEmissionRouting(NamedTuple):
    """Sampled exact-zero rows in the continuous latent sequence."""

    logits: torch.Tensor
    probabilities: torch.Tensor
    gates: torch.Tensor
    expected_retention: torch.Tensor
    sampled_retention: torch.Tensor


class StochasticSITRouting(NamedTuple):
    """Optional A and B observations from one encoder call."""

    coefficient_support: StochasticCoefficientSupportRouting | None
    latent_emission: StochasticLatentEmissionRouting | None


class StochasticSITEncoderForward(NamedTuple):
    """Reference encoder result plus opt-in routing observations."""

    encoding: ContinuousSITEncoding
    auxiliary_states: ContinuousSITEncoderAuxiliaryStates
    routing: StochasticSITRouting


class StraightThroughCategoricalSampler(nn.Module):
    """Sample categorical routes with a hard forward and soft backward."""

    def __init__(self, temperature: float) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, logits: torch.Tensor) -> StraightThroughCategoricalRouting:
        probabilities = logits.float().softmax(dim=-1)
        if self.training:
            epsilon = torch.finfo(probabilities.dtype).eps
            uniform = torch.rand_like(probabilities).clamp(
                epsilon,
                1.0 - epsilon,
            )
            gumbel = -torch.log(-torch.log(uniform))
            relaxed = ((logits.float() + gumbel) / self.temperature).softmax(
                dim=-1
            )
        else:
            relaxed = probabilities
        category_ids = relaxed.argmax(dim=-1)
        hard = F.one_hot(
            category_ids,
            num_classes=logits.shape[-1],
        ).to(relaxed.dtype)
        selection = relaxed + (hard - relaxed).detach()
        return StraightThroughCategoricalRouting(
            selection=selection,
            probabilities=probabilities,
            category_ids=category_ids,
        )


class StraightThroughBinarySampler(nn.Module):
    """Sample Bernoulli routes with a hard forward and soft backward."""

    def __init__(self, temperature: float) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, logits: torch.Tensor) -> StraightThroughBinaryRouting:
        probabilities = logits.float().sigmoid()
        if self.training:
            epsilon = torch.finfo(probabilities.dtype).eps
            uniform = torch.rand_like(probabilities).clamp(
                epsilon,
                1.0 - epsilon,
            )
            logistic = torch.log(uniform) - torch.log1p(-uniform)
            relaxed = ((logits.float() + logistic) / self.temperature).sigmoid()
        else:
            relaxed = probabilities
        hard = relaxed.ge(0.5).to(relaxed.dtype)
        gates = relaxed + (hard - relaxed).detach()
        return StraightThroughBinaryRouting(
            gates=gates,
            probabilities=probabilities,
        )


class StochasticCoefficientSupportRouter(nn.Module):
    """Sample the learned four-child epsilon-support law before SIT."""

    def __init__(
        self,
        config: StochasticCoefficientSupportConfig,
        sit_config: ContinuousSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        maximum_patch_dimension = max(sit_config.patch_dimensions)
        self.patch_projection = nn.Linear(
            maximum_patch_dimension,
            sit_config.hidden_dim,
            bias=sit_config.projection_bias,
            device=device,
            dtype=dtype,
        )
        metadata_layout = IntegerMetadataRVQTokenLayout.from_config(
            sit_config.metadata_rvq
        )
        self.metadata_embedding = PackedLiteralPrefixEmbedding(
            PackedLiteralPrefixEmbeddingConfig(
                vocabulary_size=metadata_layout.vocabulary_limit,
                hidden_dim=sit_config.hidden_dim,
            ),
            device=device,
            dtype=dtype,
        )
        self.head = CausalAuxiliaryHead(
            config.head,
            device=device,
            dtype=dtype,
        )
        self.sampler = StraightThroughCategoricalSampler(config.temperature)
        child_bits = (
            torch.arange(16, dtype=torch.int64, device=device)[:, None]
            .bitwise_and(
                torch.tensor((1, 2, 4, 8), dtype=torch.int64, device=device)[
                    None, :
                ]
            )
            .ne(0)
            .to(torch.float32)
        )
        self.register_buffer("child_bits", child_bits, persistent=False)
        self.maximum_patch_dimension = maximum_patch_dimension
        self.relative_epsilon = config.relative_epsilon
        self.target_epsilon_index = config.target_epsilon_index
        self.scale_cells_per_patch = config.scale_cells_per_patch
        initial_other_probability = (
            1.0 - config.initial_full_mask_probability
        ) / 15.0
        with torch.no_grad():
            self.head.state_projection.weight.zero_()
            self.head.state_projection.bias.fill_(
                math.log(initial_other_probability)
            )
            self.head.state_projection.bias[15] = math.log(
                config.initial_full_mask_probability
            )

    def prepare_compiled_execution_(self) -> None:
        self.head.prepare_compiled_execution_()

    def forward(
        self,
        encoder_tensors: EncoderTensorPacket,
        metadata_tokens: PackedIntegerMetadataTokens,
    ) -> StochasticCoefficientSupportRouting:
        (
            scale_values,
            content_document_offsets,
            scale_sequence_indices,
            metadata_rvq_values,
            metadata_rvq_document_row_offsets,
        ) = encoder_tensors
        projected = tuple(
            self.patch_projection(
                F.pad(
                    values,
                    (0, self.maximum_patch_dimension - values.shape[-1]),
                )
            )
            for values in scale_values
        )
        projected_rows = torch.cat(projected, dim=0)
        projected_positions = torch.cat(scale_sequence_indices, dim=0)
        content_states = projected_rows.new_empty(
            projected_rows.shape[0],
            projected_rows.shape[-1],
        ).index_copy(0, projected_positions, projected_rows)
        layout = prepare_packed_literal_prefix_layout(
            metadata_tokens.document_token_offsets,
            content_document_offsets,
        )
        packed = self.metadata_embedding.forward_prepared(
            metadata_tokens.token_ids,
            content_states,
            layout,
        )
        conditions = content_states.new_full(
            (content_states.shape[0], 1, 1),
            math.log(self.relative_epsilon),
        )
        logits = self.head(
            packed.values,
            packed.document_offsets,
            packed.local_ordinals,
            packed.continuous_positions,
            conditions,
        )[:, 0, :]
        sampled = self.sampler(logits)
        child_gates = sampled.selection @ self.child_bits
        expected_child_retention = (
            sampled.probabilities @ self.child_bits
        ).mean()
        routed_scale_values = []
        for values, sequence_indices, cells in zip(
            scale_values,
            scale_sequence_indices,
            self.scale_cells_per_patch,
            strict=True,
        ):
            scale_gates = child_gates.index_select(
                0,
                sequence_indices,
            ).to(values.dtype)
            group_count = values.shape[-1] // cells
            routed_scale_values.append(
                (
                    values.reshape(
                        values.shape[0],
                        group_count,
                        4,
                        cells // 4,
                    )
                    * scale_gates[:, None, :, None]
                ).reshape_as(values)
            )
        routed_tensors = (
            tuple(routed_scale_values),
            content_document_offsets,
            scale_sequence_indices,
            metadata_rvq_values,
            metadata_rvq_document_row_offsets,
        )
        return StochasticCoefficientSupportRouting(
            encoder_tensors=routed_tensors,
            logits=logits,
            probabilities=sampled.probabilities,
            sampled_mask_ids=sampled.category_ids,
            child_gates=child_gates,
            expected_child_retention=expected_child_retention,
            sampled_child_retention=child_gates.mean(),
        )


class StochasticLatentEmissionRouter(nn.Module):
    """Produce exact-zero continuous latent rows from causal encoder states."""

    def __init__(
        self,
        config: StochasticLatentEmissionConfig,
        hidden_dim: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(
            hidden_dim,
            eps=config.normalization_epsilon,
            device=device,
            dtype=dtype,
        )
        self.logits = nn.Linear(
            hidden_dim,
            1,
            bias=True,
            device=device,
            dtype=dtype,
        )
        self.sampler = StraightThroughBinarySampler(config.temperature)
        initial_logit = math.log(
            config.initial_retention_probability
            / (1.0 - config.initial_retention_probability)
        )
        with torch.no_grad():
            self.logits.weight.zero_()
            self.logits.bias.fill_(initial_logit)

    def forward(
        self,
        encoding: ContinuousSITEncoding,
        auxiliary_states: ContinuousSITEncoderAuxiliaryStates,
    ) -> tuple[ContinuousSITEncoding, StochasticLatentEmissionRouting]:
        content_states = auxiliary_states.final_states.index_select(
            0,
            auxiliary_states.content_indices,
        )
        logits = self.logits(self.norm(content_states)).squeeze(-1)
        sampled = self.sampler(logits)
        routed_encoding = ContinuousSITEncoding(
            metadata_token_ids=encoding.metadata_token_ids,
            metadata_document_offsets=encoding.metadata_document_offsets,
            content_latents=(
                encoding.content_latents
                * sampled.gates.to(encoding.content_latents.dtype)[:, None]
            ),
            content_document_offsets=encoding.content_document_offsets,
            metadata_rvq_fit_loss=encoding.metadata_rvq_fit_loss,
        )
        return routed_encoding, StochasticLatentEmissionRouting(
            logits=logits,
            probabilities=sampled.probabilities,
            gates=sampled.gates,
            expected_retention=sampled.probabilities.mean(),
            sampled_retention=sampled.gates.mean(),
        )


class StochasticRoutedContinuousSpectralImageTokenizer(
    ContinuousSpectralImageTokenizer
):
    """Compose opt-in stochastic routing around the frozen SIT reference."""

    def __init__(
        self,
        config: ContinuousSITConfig,
        routing_config: StochasticSITRoutingConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__(config, device=device, dtype=dtype)
        self.coefficient_support_router = (
            None
            if routing_config.coefficient_support is None
            else StochasticCoefficientSupportRouter(
                routing_config.coefficient_support,
                config,
                device=device,
                dtype=dtype,
            )
        )
        self.latent_emission_router = (
            None
            if routing_config.latent_emission is None
            else StochasticLatentEmissionRouter(
                routing_config.latent_emission,
                config.hidden_dim,
                device=device,
                dtype=dtype,
            )
        )

    def prepare_compiled_execution_(
        self,
        *,
        maximum_documents: int | None = None,
    ) -> "StochasticRoutedContinuousSpectralImageTokenizer":
        super().prepare_compiled_execution_(
            maximum_documents=maximum_documents,
        )
        if self.coefficient_support_router is not None:
            self.coefficient_support_router.prepare_compiled_execution_()
        return self

    def encode(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> ContinuousSITEncoding:
        return self.encode_with_auxiliary(encoder_tensors).encoding

    def encode_with_auxiliary(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> StochasticSITEncoderForward:
        coefficient_routing = None
        if self.coefficient_support_router is None:
            encoded = self.encoder.forward_with_auxiliary(encoder_tensors)
        else:
            metadata_tokens = self.encoder.tokenize_metadata(encoder_tensors)
            coefficient_routing = self.coefficient_support_router(
                encoder_tensors,
                metadata_tokens,
            )
            encoded = self.encoder.forward_with_tokenized_metadata(
                coefficient_routing.encoder_tensors,
                metadata_tokens,
            )
        latent_routing = None
        encoding = encoded.encoding
        if self.latent_emission_router is not None:
            encoding, latent_routing = self.latent_emission_router(
                encoding,
                encoded.auxiliary_states,
            )
        return StochasticSITEncoderForward(
            encoding=encoding,
            auxiliary_states=encoded.auxiliary_states,
            routing=StochasticSITRouting(
                coefficient_support=coefficient_routing,
                latent_emission=latent_routing,
            ),
        )


__all__ = [
    "StochasticCoefficientSupportConfig",
    "StochasticCoefficientSupportRouter",
    "StochasticCoefficientSupportRouting",
    "StochasticLatentEmissionConfig",
    "StochasticLatentEmissionRouter",
    "StochasticLatentEmissionRouting",
    "StochasticRoutedContinuousSpectralImageTokenizer",
    "StochasticSITEncoderForward",
    "StochasticSITRouting",
    "StochasticSITRoutingConfig",
    "StraightThroughBinaryRouting",
    "StraightThroughBinarySampler",
    "StraightThroughCategoricalRouting",
    "StraightThroughCategoricalSampler",
]
