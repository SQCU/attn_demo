"""Shared A/B continuous epsilon-ZTC estimator composition."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.causal_auxiliary_head import CausalSampleableCache
from de_fault_transformer.human_sand_execution import HumanSandExecutionWorkspace

from src.data.epsilon_ztc_field import EpsilonZTCFieldTargets
from .counted_epsilon_ztc_rvq_workspace import CountedEpsilonZTCFieldRVQWorkspace
from .epsilon_ztc_field_head import EpsilonZTCFieldHead
from .epsilon_ztc_field_rvq import EpsilonZTCFieldRVQ
from .epsilon_ztc_field_types import (
    ContinuousEpsilonZTCField,
    EpsilonZTCFieldEstimate,
    EpsilonZTCFieldEstimatorConfig,
    EpsilonZTCFieldSample,
    PackedEpsilonZTCSequence,
)
from .sparse_packed_attention import build_sparse_packed_local_causal_block_mask

class EpsilonZTCFieldEstimator(nn.Module):
    """Apply one literal continuous-field operation to any packed stream."""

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
        self.head = EpsilonZTCFieldHead(
            config,
            input_dim=input_dim,
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        self.rvq = EpsilonZTCFieldRVQ(
            config.rvq_stage_count,
            config.rvq_codebook_size,
            config.rvq_document_latent_dim,
            config.rvq_index_bits,
            config.quantizer,
            config.rvq_rate_selector,
            projection=config.contextualizer.projection,
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        self.context_length = config.contextualizer.context_length

    def initialize_from_targets_(
        self,
        targets: EpsilonZTCFieldTargets,
    ) -> None:
        self.head.initialize_from_targets_(
            targets.log_critical_epsilon,
            targets.validity,
        )
        self.rvq.initialize_from_targets_(
            targets.log_critical_epsilon,
            targets.validity,
        )

    def initialize_from_field_(self, field_vector: torch.Tensor) -> None:
        """Initialize both halves of the shared estimator from one field."""

        self.head.initialize_from_field_(field_vector)
        self.rvq.initialize_from_field_(field_vector)

    def initialize_from_mask_counts_(
        self,
        mask_counts: torch.Tensor,
        log_epsilon: torch.Tensor,
        *,
        pseudocount: float,
    ) -> None:
        """Lift one observed 16-mask law into four continuous edge fields."""

        probability = mask_counts.to(torch.float32) + float(pseudocount)
        probability = probability / probability.sum()
        mask_ids = torch.arange(16, device=probability.device)
        child_probability = torch.stack(tuple(
            probability[mask_ids.bitwise_and(1 << child).ne(0)].sum()
            for child in range(4)
        )).clamp(1.0e-4, 1.0 - 1.0e-4)
        precision = child_probability.new_full((4,), 4.0)
        critical = (
            log_epsilon.float().mean()
            + torch.logit(child_probability) / precision
        )
        field_vector = torch.cat((critical, precision.log()))
        self.head.initialize_from_field_(field_vector)
        self.rvq.initialize_from_field_(field_vector)

    def estimate_field(
        self,
        sequence: PackedEpsilonZTCSequence,
    ) -> ContinuousEpsilonZTCField:
        """Estimate the direct policy field without fitting its RVQ codec."""

        return self.head(
            sequence.states,
            sequence.document_offsets,
            sequence.positions,
            sequence.query_indices,
            sequence.contextualizer_block_mask,
        ).field

    def estimate_field_counted(
        self,
        sequence: PackedEpsilonZTCSequence,
    ) -> ContinuousEpsilonZTCField:
        """Estimate the direct field under packed and query terminals."""

        return self.head.forward_counted(
            sequence.states,
            sequence.positions,
            sequence.query_indices,
            sequence.contextualizer_block_mask,
            sequence.packed_logical_row_count,
            sequence.field_logical_row_count,
        ).field

    def forward(
        self,
        sequence: PackedEpsilonZTCSequence,
        rvq_rng_state: torch.Tensor,
    ) -> EpsilonZTCFieldEstimate:
        # This is the deliberately shallow common A/B operation.  Recomputing
        # it during backward doubled its attention and RVQ work while saving a
        # negligible fraction of the backbone activation footprint.
        head_result = self.head.forward_counted(
            sequence.states,
            sequence.positions,
            sequence.query_indices,
            sequence.contextualizer_block_mask,
            sequence.packed_logical_row_count,
            sequence.field_logical_row_count,
        )
        field = head_result.field
        pre_rvq_context_finite_fraction = torch.isfinite(
            head_result.contextual_states
        ).float().mean()
        pre_rvq_field_finite_fraction = torch.stack((
            torch.isfinite(field.log_critical_epsilon).float().mean(),
            torch.isfinite(field.precision).float().mean(),
        )).mean()
        program = self.rvq(
            field,
            sequence.field_document_offsets,
            sequence.field_positions,
            rvq_rng_state,
        )
        return EpsilonZTCFieldEstimate(
            field=field,
            program=program,
            contextual_states=head_result.contextual_states,
            pre_rvq_context_finite_fraction=(
                pre_rvq_context_finite_fraction
            ),
            pre_rvq_field_finite_fraction=pre_rvq_field_finite_fraction,
        )

    def forward_counted(
        self,
        sequence: PackedEpsilonZTCSequence,
        workspace: CountedEpsilonZTCFieldRVQWorkspace,
        *,
        rvq_sampling_temperatures: torch.Tensor | None = None,
        rvq_active_stage_counts: torch.Tensor | None = None,
        rvq_rng_state: torch.Tensor,
    ) -> EpsilonZTCFieldEstimate:
        """Apply the one shared A/B estimator and counted RVQ boundary."""

        head_result = self.head.forward_counted(
            sequence.states,
            sequence.positions,
            sequence.query_indices,
            sequence.contextualizer_block_mask,
            sequence.packed_logical_row_count,
            sequence.field_logical_row_count,
        )
        field = head_result.field
        pre_rvq_context_finite_fraction = torch.isfinite(
            head_result.contextual_states
        ).float().mean()
        pre_rvq_field_finite_fraction = torch.stack((
            torch.isfinite(field.log_critical_epsilon).float().mean(),
            torch.isfinite(field.precision).float().mean(),
        )).mean()
        program = self.rvq.forward_counted(
            field,
            sequence.field_document_offsets,
            sequence.field_positions,
            sequence.field_logical_row_count,
            workspace,
            rvq_rng_state,
            rvq_sampling_temperatures,
            rvq_active_stage_counts,
        )
        return EpsilonZTCFieldEstimate(
            field=field,
            program=program,
            contextual_states=head_result.contextual_states,
            pre_rvq_context_finite_fraction=(
                pre_rvq_context_finite_fraction
            ),
            pre_rvq_field_finite_fraction=pre_rvq_field_finite_fraction,
        )

    @torch.no_grad()
    def sample_prefill(
        self,
        sequence: PackedEpsilonZTCSequence,
    ) -> EpsilonZTCFieldSample:
        """Query direct field values without fitting a transport program."""

        return self.head.sample_prefill(
            sequence.states,
            sequence.document_offsets,
            sequence.positions,
            sequence.query_indices,
            sequence.contextualizer_block_mask,
        )

    @torch.no_grad()
    def sample_append(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        cache: CausalSampleableCache,
    ) -> EpsilonZTCFieldSample:
        """Append direct field queries through the shared cached head."""

        return self.head.sample_append(
            states,
            document_offsets,
            positions,
            cache,
        )

    def build_block_mask(
        self,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
    ) -> BlockMask:
        """Build linear-storage geometry for the common A/B field head.

        The generic auxiliary-head builder discovers a block-sparse mask from
        arbitrary tensor predicates.  That is useful as a reference path, but
        needlessly expensive here: epsilon/ZTC rows are already packed by
        document in causal order and use one fixed local window.  Construct
        that band directly so preparation is O(rows), not a block-grid search.
        """

        document_counts = document_offsets.diff().to(torch.int64)
        document_ids = torch.repeat_interleave(
            torch.arange(
                document_counts.shape[0],
                dtype=torch.int64,
                device=document_offsets.device,
            ),
            document_counts,
            output_size=positions.shape[0],
        )
        return build_sparse_packed_local_causal_block_mask(
            document_offsets=document_offsets,
            document_ids=document_ids,
            positions=positions,
            local_window=self.context_length,
        )



__all__ = ["EpsilonZTCFieldEstimator"]
