"""One rank-generic causal epsilon-ZTC estimator used at A and B.

The module receives a label-censored K/V stream and a pure-data ragged
candidate relation. Candidate identity is expressed only by its position in
the induced linear causal event order. That ordinal reaches RoPE and attention
mask geometry; it is never tokenized, embedded, decoded, or collapsed into a
Morton integer. Every query is capped at its accepted parent before attention.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

import torch.nn.functional as F
from de_fault_transformer.factorized_projection import (
    ConfiguredProjection,
    IndependentProjectionConfig,
)
from torch import nn
from torch.nn.attention.flex_attention import BlockMask

from src.data.header import (
    PackedEpsilonZTCCensoredSequenceLayout,
    PreparedEpsilonZTCRelation,
)

from .projected_attention_config import (
    ProjectedAttentionConfig,
    configured_projected_attention,
)


class EpsilonZTCEstimatorConfig(NamedTuple):
    """The single architecture configuration shared verbatim by A and B."""

    normalization_eps: float
    projection: IndependentProjectionConfig
    minimum_precision: float
    query_block_size: int
    key_block_size: int
    attention: ProjectedAttentionConfig


class ContinuousEpsilonZTCField(NamedTuple):
    """One monotone swept-rate survival curve per present candidate edge."""

    log_critical_epsilon: torch.Tensor
    positive_precision: torch.Tensor


class EpsilonZTCObjectiveRows(NamedTuple):
    """One candidate span's aligned field and swept-rate supervision."""

    log_critical_epsilon: torch.Tensor
    objective_denominators: torch.Tensor
    rate_positions: torch.Tensor
    sampled_log_epsilon: torch.Tensor
    realized_present: torch.Tensor


def _numerical_rms_normalize(
    values: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Condition forward magnitudes with an identity straight-through Jacobian."""

    with torch.no_grad():
        reciprocal = torch.rsqrt(
            values.to(torch.float32).square().mean(-1, keepdim=True) + epsilon
        )
        normalized = values * reciprocal.to(values.dtype)
    return normalized + (values - values.detach())


def build_epsilon_ztc_cross_attention_mask(
    sequence: PackedEpsilonZTCCensoredSequenceLayout,
    *,
    query_start: int,
    query_stop: int,
    context_length: int,
    query_block_size: int,
    key_block_size: int,
) -> BlockMask | None:
    """Lower one bounded candidate cover to its exact present block relation."""

    candidates = sequence.candidates
    parent_keys = candidates.parent_key_positions[query_start:query_stop]
    query_documents = candidates.document_ids[query_start:query_stop]
    query_count = parent_keys.shape[0]
    match query_count:
        case 0:
            return None
        case _:
            pass
    key_count = sequence.sequence_positions.shape[0]
    key_block_count = -(-key_count // key_block_size)
    document_starts = sequence.document_offsets.index_select(
        0,
        query_documents,
    )
    first_keys = torch.maximum(
        document_starts,
        parent_keys - context_length + 1,
    )
    key_blocks = torch.arange(
        key_block_count,
        dtype=torch.int64,
        device=parent_keys.device,
    )
    # Sorted parent keys and monotone interval starts define a conservative
    # contiguous block band. The element predicate retains exact document and
    # parent boundaries, including gaps between the queries' visible intervals.
    first_block = first_keys.amin() // key_block_size
    last_block = parent_keys.amax() // key_block_size
    kv_counts = (last_block - first_block + 1).reshape(1)
    kv_indices = torch.where(
        key_blocks < kv_counts[0], key_blocks + first_block, 0,
    )[None, :]
    live_key_blocks = (key_blocks >= first_block) & (key_blocks <= last_block)
    q_counts = live_key_blocks.to(torch.int64)
    q_indices = key_blocks.new_zeros((key_block_count, 1))
    parent_sequence_positions = sequence.sequence_positions.index_select(
        0,
        parent_keys,
    )

    def mask_mod(_batch, _head, query_index, key_index):
        query_live = query_index < query_count
        key_live = key_index < key_count
        safe_query = query_index.clamp_max(query_count - 1)
        safe_key = key_index.clamp_max(key_count - 1)
        same_document = (
            query_documents[safe_query]
            == sequence.document_ids[safe_key]
        )
        key_position = sequence.sequence_positions[safe_key]
        parent_position = parent_sequence_positions[safe_query]
        return (
            query_live
            & key_live
            & same_document
            & key_index.le(parent_keys[safe_query])
            & key_index.ge(first_keys[safe_query])
            & key_position.le(parent_position)
        )

    block_mask = BlockMask(
        seq_lengths=(query_count, key_count),
        kv_num_blocks=kv_counts.to(torch.int32).view(
            1,
            1,
            1,
        ),
        kv_indices=kv_indices.to(torch.int32).view(
            1,
            1,
            1,
            kv_indices.shape[1],
        ),
        full_kv_num_blocks=None,
        full_kv_indices=None,
        q_num_blocks=q_counts.to(torch.int32).view(
            1,
            1,
            key_block_count,
        ),
        q_indices=q_indices.to(torch.int32).view(
            1,
            1,
            key_block_count,
            q_indices.shape[1],
        ),
        full_q_num_blocks=None,
        full_q_indices=None,
        BLOCK_SIZE=(query_block_size, key_block_size),
        mask_mod=mask_mod,
    )
    return block_mask


class EpsilonZTCEstimator(nn.Module):
    """Normalize, causally attend, then project one field row per edge."""

    def __init__(
        self,
        config: EpsilonZTCEstimatorConfig,
        *,
        hidden_dim: int,
        seed_offset: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.qkv = ConfiguredProjection(
            hidden_dim,
            3 * hidden_dim,
            config.projection,
            seed_offset=seed_offset,
            device=device,
            dtype=dtype,
        )
        self.attention = configured_projected_attention(
            config.attention,
            hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.attention_output = ConfiguredProjection(
            hidden_dim,
            hidden_dim,
            config.projection,
            seed_offset=seed_offset + 1,
            device=device,
            dtype=dtype,
        )
        self.field_projection = ConfiguredProjection(
            hidden_dim,
            2,
            config.projection,
            seed_offset=seed_offset + 2,
            device=device,
            dtype=dtype,
        )
        self.config = config
        self.hidden_dim = hidden_dim

    def forward(
        self,
        states: torch.Tensor,
        sequence: PackedEpsilonZTCCensoredSequenceLayout,
    ) -> ContinuousEpsilonZTCField:
        """Estimate the continuous field without receiving either target."""

        states = states.detach()
        candidates = sequence.candidates
        match candidates.edge_positions.shape[0]:
            case 0:
                empty = states.new_empty((0,), dtype=torch.float32)
                return ContinuousEpsilonZTCField(empty, empty)
            case _:
                pass
        normalized = _numerical_rms_normalize(
            states,
            self.config.normalization_eps,
        )
        qkv = self.qkv(normalized).view(
            states.shape[0],
            3,
            self.config.attention.num_heads,
            self.hidden_dim // self.config.attention.num_heads,
        )
        query_rows, key_rows, value_rows = qkv.unbind(1)
        query = query_rows.index_select(
            0,
            candidates.parent_key_positions,
        ).permute(1, 0, 2)[None]
        key = key_rows.permute(1, 0, 2)[None]
        value = value_rows.permute(1, 0, 2)[None]
        attended_parts = []
        for begin in range(0, query.shape[2], self.config.query_block_size):
            limit = begin + self.config.query_block_size
            attended_parts.append(self.attention(
                q=query[:, :, begin:limit],
                k=key,
                v=value,
                block_mask=build_epsilon_ztc_cross_attention_mask(
                    sequence,
                    query_start=begin,
                    query_stop=limit,
                    context_length=self.config.attention.context_length,
                    query_block_size=self.config.query_block_size,
                    key_block_size=self.config.key_block_size,
                ),
                positions=[candidates.query_sequence_positions[begin:limit]],
                kv_positions=[sequence.sequence_positions],
                preprojected_output_layout="token_major",
            )[0])
        attended = torch.cat(attended_parts)
        parent_states = states.index_select(
            0,
            candidates.parent_key_positions,
        )
        contextual = _numerical_rms_normalize(
            parent_states + self.attention_output(attended),
            self.config.normalization_eps,
        )
        parameters = self.field_projection(contextual).to(torch.float32)
        return ContinuousEpsilonZTCField(
            log_critical_epsilon=parameters[:, 0],
            positive_precision=(
                F.softplus(parameters[:, 1])
                + self.config.minimum_precision
            ),
        )


def epsilon_ztc_field_logits(
    field: ContinuousEpsilonZTCField,
    sampled_log_epsilon: torch.Tensor,
) -> torch.Tensor:
    """Evaluate retained continuous fields at one randomly swept rate."""

    return field.positive_precision * (
        field.log_critical_epsilon
        - sampled_log_epsilon.to(field.log_critical_epsilon)
    )


def epsilon_ztc_objective_rows(
    relation: PreparedEpsilonZTCRelation,
    candidate_positions: torch.Tensor,
) -> EpsilonZTCObjectiveRows:
    """Project one candidate span from the once-prepared target relation."""

    targets = relation.targets
    rate = targets.rate
    rate_observed = rate.observed.index_select(
        0,
        candidate_positions,
    )
    rate_positions = torch.nonzero(rate_observed).flatten()
    return EpsilonZTCObjectiveRows(
        log_critical_epsilon=targets.log_critical_epsilon.index_select(
            0,
            candidate_positions,
        ),
        objective_denominators=targets.objective_denominators.index_select(
            0,
            candidate_positions,
        ),
        rate_positions=rate_positions,
        sampled_log_epsilon=rate.sampled_log_epsilon.index_select(
            0,
            candidate_positions,
        ).index_select(0, rate_positions),
        realized_present=rate.realized_present.index_select(
            0,
            candidate_positions,
        ).index_select(0, rate_positions),
    )


def epsilon_ztc_log_field_error(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Unit-Huber error on log support with a bounded field derivative.

    Exact zero support has the declared finite log-tiny coordinate. Its
    machine-dependent magnitude must not amplify the shared encoder gradient.
    Keep the exact target and the quadratic neighborhood, with unit slope
    outside that neighborhood, for both header reconstruction and estimation.
    """

    return F.smooth_l1_loss(prediction, target, reduction="none", beta=1.0)


def epsilon_ztc_shallow_span_objective(
    shallow: ContinuousEpsilonZTCField,
    deep: ContinuousEpsilonZTCField,
    targets: EpsilonZTCObjectiveRows,
) -> torch.Tensor:
    """Return the shallow objective for one disjoint candidate cover."""

    shallow_field_error = epsilon_ztc_log_field_error(
        shallow.log_critical_epsilon, targets.log_critical_epsilon,
    )
    shallow_deep_agreement = epsilon_ztc_log_field_error(
        shallow.log_critical_epsilon, deep.log_critical_epsilon.detach(),
    ) + epsilon_ztc_log_field_error(
        shallow.positive_precision.log(), deep.positive_precision.detach().log(),
    )
    return _normalized_estimator_objective(
        shallow_field_error + shallow_deep_agreement,
        targets.objective_denominators,
    )


def epsilon_ztc_deep_span_objective(
    deep: ContinuousEpsilonZTCField,
    targets: EpsilonZTCObjectiveRows,
) -> torch.Tensor:
    """Return the deep objective for one disjoint candidate cover."""

    deep_field_error = epsilon_ztc_log_field_error(
        deep.log_critical_epsilon, targets.log_critical_epsilon,
    )
    deep_rate_field = ContinuousEpsilonZTCField(
        *(
            value.index_select(0, targets.rate_positions)
            for value in deep
        )
    )
    deep_rate_logits = epsilon_ztc_field_logits(
        deep_rate_field,
        targets.sampled_log_epsilon,
    )
    deep_realized_bce = F.binary_cross_entropy_with_logits(
        deep_rate_logits,
        targets.realized_present.to(torch.float32),
        reduction="none",
    )
    candidate_error = deep_field_error.index_add(
        0, targets.rate_positions, deep_realized_bce,
    )
    return _normalized_estimator_objective(
        candidate_error, targets.objective_denominators,
    )


def _normalized_estimator_objective(
    candidate_error: torch.Tensor,
    objective_denominators: torch.Tensor,
) -> torch.Tensor:
    """Detached per-candidate magnitude scaling, independent of physical spans."""

    magnitude = candidate_error.detach().clamp_min(1.0)
    return (candidate_error / magnitude / objective_denominators).sum()




__all__ = [
    "epsilon_ztc_log_field_error",
    "ContinuousEpsilonZTCField",
    "EpsilonZTCObjectiveRows",
    "EpsilonZTCEstimator",
    "EpsilonZTCEstimatorConfig",
    "build_epsilon_ztc_cross_attention_mask",
    "epsilon_ztc_field_logits",
    "epsilon_ztc_objective_rows",
    "epsilon_ztc_deep_span_objective",
    "epsilon_ztc_shallow_span_objective",
]
