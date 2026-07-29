"""Intercode V composed from the established packed radial and sparse VQ.

This module does not define a second approximation to the codec's known
numerics.  The continuous map is the exact Intercode IV implementation and
the categorical map is the exact Codex III zero-inclusive, variable-support
sparse vocabulary/tokenizer.  Intercode V only joins those two existing
operators behind one stable data-flow interface:

    vector
      -> packed radial encode
      -> one scalar sparse-VQ row ID
      -> private row slices
      -> packed radial decode
      -> vector'

The public stream contains one integer ID per vector.  Its private slice axis
is the factorization of one embedding row, not an additional token axis.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .packed_radial import (
    IntercodeIV,
    IntercodeIVContext,
    PackedDeltaReadout,
)
from .sparse_vq import (
    CodexIIITokenization,
    CodexIIITokenizer,
    CodexIIIVocabulary,
)


IntercodeVContext = IntercodeIVContext


class IntercodeVAux(NamedTuple):
    """Differentiable diagnostics already produced by sparse row selection."""

    route_entropy: torch.Tensor
    selected_route_probability: torch.Tensor
    mean_route_probabilities: torch.Tensor
    support_logits: torch.Tensor
    support_probabilities: torch.Tensor
    expected_support: torch.Tensor
    final_residual: torch.Tensor


class IntercodeVEncoding(NamedTuple):
    """One public token stream plus its private embedding-row views."""

    ids: torch.Tensor
    hard_vector: torch.Tensor
    ste_vector: torch.Tensor
    hard_slices: torch.Tensor
    ste_slices: torch.Tensor
    support_count: torch.Tensor
    active_mask: torch.Tensor
    commitment_residual: torch.Tensor
    codebook_residual: torch.Tensor
    aux: IntercodeVAux
    context: IntercodeVContext


class IntercodeVCore(torch.nn.Module):
    """Exact established conditioning plus learned variable-support sparse VQ."""

    def __init__(
        self,
        dimension: int,
        slots: int,
        amplitudes: torch.Tensor,
        *,
        positions: int | None = None,
        maximum_amplitude: float | None = None,
        temperature: float = 0.4,
        router_strength: float = 0.5,
        radius_knee: float = 1.0,
        companding_scale: float = 0.1,
        output_radius: float = 1.0,
        maximum_decoded_radius: float = 8.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        maximum_tokens = 0 if positions is None else int(positions)
        self.conditioner = IntercodeIV(
            int(dimension),
            maximum_tokens=maximum_tokens,
            components=int(slots),
            radius_knee=float(radius_knee),
            companding_scale=float(companding_scale),
            output_radius=float(output_radius),
            maximum_decoded_radius=float(maximum_decoded_radius),
            eps=float(eps),
        )
        vocabulary = CodexIIIVocabulary(
            dimension=int(dimension),
            max_components=int(slots),
            amplitudes=amplitudes,
            trainable_amplitudes=True,
            maximum_amplitude=maximum_amplitude,
        )
        self.tokenizer = CodexIIITokenizer(
            vocabulary,
            temperature=float(temperature),
            router_strength=float(router_strength),
            eps=float(eps),
        )
        self.dimension = int(dimension)
        self.slots = int(slots)

    @property
    def vocabulary(self) -> CodexIIIVocabulary:
        return self.tokenizer.vocabulary

    @property
    def vocabulary_size(self) -> int:
        return self.tokenizer.vocabulary_size

    @property
    def bits_per_token(self) -> float:
        return self.tokenizer.bits_per_token

    def continuous_encode(
        self,
        vectors: torch.Tensor,
        *,
        context: IntercodeVContext | None = None,
    ) -> torch.Tensor:
        return self.conditioner.encode(vectors, context=context)

    def continuous_decode(
        self,
        vectors: torch.Tensor,
        *,
        context: IntercodeVContext | None = None,
        project: bool = False,
    ) -> torch.Tensor:
        return self.conditioner.decode(
            vectors,
            project=project,
            context=context,
        )

    def encode(self, vectors: torch.Tensor) -> IntercodeVEncoding:
        context = self.conditioner.context(vectors)
        conditioned = self.continuous_encode(vectors, context=context)
        tokenization = self.tokenizer(conditioned)
        active_mask = self.vocabulary.row_components(
            tokenization.ids
        ).ne(0)
        return IntercodeVEncoding(
            ids=tokenization.ids,
            hard_vector=tokenization.quantized,
            ste_vector=tokenization.passthrough,
            hard_slices=tokenization.quantized_slices,
            ste_slices=tokenization.passthrough_slices,
            support_count=tokenization.active_components,
            active_mask=active_mask,
            commitment_residual=tokenization.commitment_residual,
            codebook_residual=tokenization.codebook_residual,
            aux=IntercodeVAux(
                route_entropy=tokenization.route_entropy,
                selected_route_probability=(
                    tokenization.selected_route_probability
                ),
                mean_route_probabilities=(
                    tokenization.mean_route_probabilities
                ),
                support_logits=tokenization.support_logits,
                support_probabilities=(
                    tokenization.support_probabilities
                ),
                expected_support=tokenization.expected_support,
                final_residual=tokenization.final_residual,
            ),
            context=context,
        )

    def decode_slices(
        self,
        slices: torch.Tensor,
        *,
        project: bool = True,
        context: IntercodeVContext | None = None,
    ) -> torch.Tensor:
        return self.conditioner.decode_slices(
            slices,
            project=project,
            context=context,
        )

    def decode_ids(
        self,
        token_ids: torch.Tensor,
        *,
        project: bool = True,
        context: IntercodeVContext | None = None,
    ) -> torch.Tensor:
        return self.decode_slices(
            self.vocabulary.embedding_slices(token_ids),
            project=project,
            context=context,
        )

    def continuous_round_trip(self, vectors: torch.Tensor) -> torch.Tensor:
        context = self.conditioner.context(vectors)
        return self.continuous_decode(
            self.continuous_encode(vectors, context=context),
            project=False,
            context=context,
        )

    def forward(self, vectors: torch.Tensor) -> IntercodeVEncoding:
        return self.encode(vectors)


# Stable public names retained without maintaining duplicate implementations.
LearnedRadialRMSConditioner = IntercodeIV
FactorizedSparseVocabulary = CodexIIIVocabulary
FactorizedSliceReadout = PackedDeltaReadout
FactorizedTokenization = CodexIIITokenization
VariableSupportTokenizer = CodexIIITokenizer
SparseTokenBottleneck = IntercodeVCore


__all__ = (
    "FactorizedSliceReadout",
    "FactorizedSparseVocabulary",
    "FactorizedTokenization",
    "IntercodeVAux",
    "IntercodeVContext",
    "IntercodeVCore",
    "IntercodeVEncoding",
    "LearnedRadialRMSConditioner",
    "SparseTokenBottleneck",
    "VariableSupportTokenizer",
)
