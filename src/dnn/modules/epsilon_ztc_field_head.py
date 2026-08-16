"""Causal continuous epsilon-ZTC field prediction head."""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as functional
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.causal_auxiliary_head import (
    CausalSampleableCache,
    CausalSampleableHead,
)
from de_fault_transformer.human_sand_execution import HumanSandExecutionWorkspace
from de_fault_transformer.counted_terminal import counted_softplus

from .epsilon_ztc_field_types import (
    ContinuousEpsilonZTCField,
    EpsilonZTCFieldEstimatorConfig,
    EpsilonZTCFieldHeadResult,
    EpsilonZTCFieldSample,
)

class EpsilonZTCFieldHead(nn.Module):
    """Emit a complete continuous field without receiving epsilon as input."""

    def __init__(
        self,
        config: EpsilonZTCFieldEstimatorConfig,
        *,
        input_dim: int,
        human_sand_workspace: HumanSandExecutionWorkspace,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.contextualizer = CausalSampleableHead(
            replace(config.contextualizer, input_dim=input_dim),
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        nn.init.normal_(
            self.contextualizer.state_projection.weight,
            mean=0.0,
            std=0.01 * config.contextualizer.hidden_dim**-0.5,
        )
        nn.init.zeros_(self.contextualizer.state_projection.bias)
        self.minimum_precision = float(config.minimum_precision)
        self.context_length = int(config.contextualizer.context_length)

    def initialize_from_targets_(
        self,
        log_critical_epsilon: torch.Tensor,
        validity: torch.Tensor,
    ) -> None:
        """Center the field on observed thresholds without erasing features."""

        location = torch.stack(tuple(
            log_critical_epsilon[validity[:, child], child].median()
            for child in range(4)
        )).clamp(-12.0, 4.0)
        desired_precision = max(4.0 - self.minimum_precision, 1.0e-4)
        raw_precision = torch.log(torch.expm1(
            location.new_tensor(desired_precision)
        ))
        with torch.no_grad():
            bias = self.contextualizer.state_projection.bias
            bias[:4].copy_(location.to(bias))
            bias[4:8].copy_(
                raw_precision.to(bias).expand_as(bias[4:8])
            )
            bias[8:].zero_()

    def initialize_from_field_(self, field_vector: torch.Tensor) -> None:
        """Center the estimator on a corpus-supported continuous field."""

        desired_precision = (
            field_vector[4:].exp() - self.minimum_precision
        ).clamp_min(1.0e-4)
        raw_precision = torch.log(torch.expm1(desired_precision))
        with torch.no_grad():
            bias = self.contextualizer.state_projection.bias
            bias[:4].copy_(field_vector[:4].to(bias))
            bias[4:8].copy_(raw_precision.to(bias))
            bias[8:].zero_()

    def forward(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
        block_mask: BlockMask,
    ) -> EpsilonZTCFieldHeadResult:
        contextual = self.contextualizer.contextualize_masked(
            states,
            positions,
            query_indices,
            block_mask,
        )
        return EpsilonZTCFieldHeadResult(
            field=self._field_from_contextual(contextual),
            contextual_states=contextual,
        )

    def forward_counted(
        self,
        states: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
        block_mask: BlockMask,
        packed_logical_row_count: torch.Tensor,
        query_logical_row_count: torch.Tensor,
    ) -> EpsilonZTCFieldHeadResult:
        """Emit field rows without evaluating either packed-capacity tail."""

        contextual = self.contextualizer.contextualize_masked_counted(
            states,
            positions,
            query_indices,
            block_mask,
            packed_logical_row_count,
            query_logical_row_count,
        )
        parameters = self.contextualizer.project_state_counted(
            contextual,
            query_logical_row_count,
        )
        return EpsilonZTCFieldHeadResult(
            field=ContinuousEpsilonZTCField(
                log_critical_epsilon=parameters[:, :4],
                precision=counted_softplus(
                    parameters[:, 4:],
                    query_logical_row_count,
                    offset=self.minimum_precision,
                ),
            ),
            contextual_states=contextual,
        )

    def _field_from_contextual(
        self,
        contextual: torch.Tensor,
    ) -> ContinuousEpsilonZTCField:
        parameters = self.contextualizer.project_state(contextual).float()
        return ContinuousEpsilonZTCField(
            log_critical_epsilon=parameters[:, :4],
            precision=(
                functional.softplus(parameters[:, 4:])
                + self.minimum_precision
            ),
        )

    @torch.no_grad()
    def sample_prefill(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
        block_mask: BlockMask,
    ) -> EpsilonZTCFieldSample:
        sampled = self.contextualizer.sample_prefill(
            states,
            document_offsets,
            positions,
            query_indices,
            block_mask,
        )
        return EpsilonZTCFieldSample(
            field=self._field_from_contextual(sampled.contextual),
            cache=sampled.cache,
        )

    @torch.no_grad()
    def sample_append(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        cache: CausalSampleableCache,
    ) -> EpsilonZTCFieldSample:
        sampled = self.contextualizer.sample_append(
            states,
            document_offsets,
            positions,
            cache,
        )
        return EpsilonZTCFieldSample(
            field=self._field_from_contextual(sampled.contextual),
            cache=sampled.cache,
        )


__all__ = ["EpsilonZTCFieldHead"]
