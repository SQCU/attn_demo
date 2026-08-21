"""Value types shared by continuous epsilon-ZTC field operations."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.causal_auxiliary_head import (
    CausalAuxiliaryHeadConfig,
    CausalSampleableCache,
)
from de_fault_transformer.factorized_projection import IndependentProjectionConfig

from .epsilon_ztc_rvq_rate import EpsilonZTCRVQRateConfig

class ContinuousEpsilonZTCField(NamedTuple):
    """Four monotone successor survival curves encoded by real parameters."""

    log_critical_epsilon: torch.Tensor
    precision: torch.Tensor

    def vectors(self) -> torch.Tensor:
        """Return the real field coordinates consumed by the RVQ codec."""

        return torch.cat(
            (self.log_critical_epsilon, self.precision.log()),
            dim=-1,
        )

    @classmethod
    def from_vectors(cls, values: torch.Tensor) -> "ContinuousEpsilonZTCField":
        components = values.shape[-1] // 2
        return cls(
            log_critical_epsilon=values[:, :components],
            precision=values[:, components:].clamp(-8.0, 8.0).exp(),
        )

    def decision_view(self, children: int = 4) -> "ContinuousEpsilonZTCField":
        """Per-child decision statistics from component-resolved curves.

        A child crosses at epsilon iff any of its component curves does,
        so the decision location is the component-max tau per child, with
        the matched precision gathered at the argmax.  The tree's arity is
        geometry; the reduction happens only at the decision boundary,
        never in the statistic.
        """

        rows = self.log_critical_epsilon.shape[0]
        components = self.log_critical_epsilon.shape[-1]
        if components == children:
            return self
        groups = components // children
        tau = self.log_critical_epsilon.reshape(rows, groups, children)
        best = tau.argmax(dim=1, keepdim=True)
        return ContinuousEpsilonZTCField(
            log_critical_epsilon=tau.gather(1, best).squeeze(1),
            precision=self.precision.reshape(rows, groups, children)
            .gather(1, best)
            .squeeze(1),
        )

    def logits(self, log_epsilon: torch.Tensor) -> torch.Tensor:
        """Evaluate all four edge fields at arbitrary epsilon coordinates."""

        coordinates = log_epsilon.to(
            device=self.log_critical_epsilon.device,
            dtype=self.log_critical_epsilon.dtype,
        )
        return (
            self.log_critical_epsilon[:, None, :]
            - coordinates.reshape(1, -1, 1)
        ) * self.precision[:, None, :]

    def index_select(self, indices: torch.Tensor) -> "ContinuousEpsilonZTCField":
        """Select visited rows without changing their packed order."""

        return ContinuousEpsilonZTCField(
            log_critical_epsilon=self.log_critical_epsilon.index_select(
                0, indices
            ),
            precision=self.precision.index_select(0, indices),
        )


class EpsilonZTCFieldRVQCode(NamedTuple):
    """A capacity-backed public field program with active prefix offsets."""

    token_ids: torch.Tensor
    token_document_offsets: torch.Tensor
    active_stage_counts: torch.Tensor


class EpsilonZTCFieldRVQEncoding(NamedTuple):
    """Document program carriers and their continuous field reconstruction."""

    token_ids: torch.Tensor
    token_document_offsets: torch.Tensor
    active_stage_counts: torch.Tensor
    field: ContinuousEpsilonZTCField
    fit_loss: torch.Tensor
    field_fit_loss: torch.Tensor
    latent_fit_loss: torch.Tensor
    entropy_bits_per_document: torch.Tensor

    @property
    def code(self) -> EpsilonZTCFieldRVQCode:
        return EpsilonZTCFieldRVQCode(
            token_ids=self.token_ids,
            token_document_offsets=self.token_document_offsets,
            active_stage_counts=self.active_stage_counts,
        )


class EpsilonZTCFieldEstimatorConfig(NamedTuple):
    """The sole architecture and transport authority for every ε-ZTC site."""

    contextualizer: CausalAuxiliaryHeadConfig
    minimum_precision: float
    rvq_stage_count: int
    rvq_codebook_size: int
    rvq_document_latent_dim: int
    rvq_index_bits: int
    quantizer: str
    rvq_rate_selector: EpsilonZTCRVQRateConfig | None


class PackedEpsilonZTCSequence(NamedTuple):
    """One O(K) topological Morton-prefix operand accepted at A and B.

    Offsets preserve independent documents and ``query_indices`` selects only
    visited rows from the already causal, header-first sequence.  No footer,
    inverse permutation, dense address field, or coefficient-capacity mask is
    part of this contract.
    """

    states: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    query_indices: torch.Tensor
    packed_logical_row_count: torch.Tensor
    field_document_offsets: torch.Tensor
    field_positions: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    field_logical_row_count: torch.Tensor
    contextualizer_block_mask: BlockMask


class EpsilonZTCFieldEstimate(NamedTuple):
    """A continuous field and its document-global RVQ prefix program."""

    field: ContinuousEpsilonZTCField
    program: EpsilonZTCFieldRVQEncoding
    contextual_states: torch.Tensor
    pre_rvq_context_finite_fraction: torch.Tensor
    pre_rvq_field_finite_fraction: torch.Tensor


class EpsilonZTCFieldSample(NamedTuple):
    """Direct continuous-field queries and their reusable causal state."""

    field: ContinuousEpsilonZTCField
    cache: CausalSampleableCache


class EpsilonZTCFieldHeadResult(NamedTuple):
    """Direct field plus the causal state from which it was projected."""

    field: ContinuousEpsilonZTCField
    contextual_states: torch.Tensor


class EpsilonZTCDocumentQuantization(NamedTuple):
    """Selected document-program IDs and their latent fit objective."""

    stage_ids: torch.Tensor
    active_stage_counts: torch.Tensor
    fit_loss: torch.Tensor



__all__ = [
    "ContinuousEpsilonZTCField",
    "EpsilonZTCDocumentQuantization",
    "EpsilonZTCFieldEstimate",
    "EpsilonZTCFieldEstimatorConfig",
    "EpsilonZTCFieldHeadResult",
    "EpsilonZTCFieldRVQCode",
    "EpsilonZTCFieldRVQEncoding",
    "EpsilonZTCFieldSample",
    "PackedEpsilonZTCSequence",
]
