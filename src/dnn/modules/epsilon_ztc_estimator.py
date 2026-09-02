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
from dc_attention import lower_block_mask_to_csr
from de_fault_transformer.factorized_projection import (
    ConfiguredProjection,
    IndependentProjectionConfig,
)
from torch import nn
from torch.nn.attention.flex_attention import BlockMask

from src.data.header import (
    PackedEpsilonZTCCensoredSequenceLayout,
    PreparedEpsilonZTCRelation,
    exclusive_prefix_offsets,
    packed_owner_ids,
    packed_owner_local_positions,
)

from .packed_literal_prefix import packed_sorted_relation_intersection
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


def _numerical_rms_normalize(
    values: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Apply parameter-free RMS normalization as numerical conditioning."""

    reciprocal = torch.rsqrt(
        values.to(torch.float32).square().mean(-1, keepdim=True) + epsilon
    )
    return values * reciprocal.to(values.dtype)


def _pack_unique_block_rows(
    values: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack sorted unique block identifiers without a block-grid expansion."""

    sorted_values = torch.sort(
        torch.where(valid, values, torch.full_like(values, values.max() + 1)),
        dim=1,
        stable=True,
    ).values
    sorted_valid = sorted_values <= values.max()
    changed = sorted_valid & torch.cat(
        (
            torch.ones_like(sorted_valid[:, :1]),
            sorted_values[:, 1:].ne(sorted_values[:, :-1]),
        ),
        dim=1,
    )
    counts = changed.sum(1)
    local_positions = changed.to(torch.int64).cumsum(1) - 1
    rows = torch.arange(
        values.shape[0],
        dtype=torch.int64,
        device=values.device,
    )[:, None].expand_as(values)
    selected = torch.nonzero(changed.flatten()).flatten()
    output = values.new_zeros(values.shape)
    destinations = (
        rows.flatten().index_select(0, selected) * values.shape[1]
        + local_positions.flatten().index_select(0, selected)
    )
    output.flatten().index_copy_(
        0,
        destinations,
        sorted_values.flatten().index_select(0, selected),
    )
    return counts, output


def _transpose_packed_block_relation(
    counts: torch.Tensor,
    indices: torch.Tensor,
    key_block_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transpose an observed block relation without a Q-by-K block grid."""

    query_blocks = torch.arange(
        counts.shape[0],
        dtype=torch.int64,
        device=counts.device,
    )
    pair_offsets = exclusive_prefix_offsets(counts)
    pair_queries = packed_owner_ids(pair_offsets)
    pair_ordinals = packed_owner_local_positions(
        pair_offsets,
        pair_queries,
    )
    pair_keys = indices[pair_queries, pair_ordinals]
    order = torch.argsort(pair_keys, stable=True)
    ordered_keys = pair_keys.index_select(0, order)
    ordered_queries = pair_queries.index_select(0, order)
    key_counts = torch.bincount(ordered_keys, minlength=key_block_count)
    key_offsets = exclusive_prefix_offsets(key_counts)
    pair_key_rows = packed_owner_ids(key_offsets)
    local_positions = (
        torch.arange(ordered_queries.shape[0], device=counts.device)
        - key_offsets.index_select(0, pair_key_rows)
    )
    maximum_count = int(
        torch.cat((key_counts, key_counts.new_zeros(1))).max().to("cpu")
    )
    packed = ordered_queries.new_zeros((key_block_count, maximum_count))
    packed[
        pair_key_rows,
        local_positions,
    ] = ordered_queries
    return key_counts, packed


def build_epsilon_ztc_cross_attention_mask(
    sequence: PackedEpsilonZTCCensoredSequenceLayout,
    *,
    context_length: int,
    query_block_size: int,
    key_block_size: int,
) -> BlockMask | None:
    """Lower O(K+E) ragged parent-bounded geometry to a rectangular mask.

    For fixed configured context, block candidates scale linearly with the
    candidate-edge relation. No edge-by-sequence Boolean materialization and
    no parent-by-maximum-arity tensor is constructed.
    """

    candidates = sequence.candidates
    query_count = candidates.edge_positions.shape[0]
    match query_count:
        case 0:
            return None
        case _:
            pass
    key_count = sequence.sequence_positions.shape[0]
    key_block_count = -(-key_count // key_block_size)
    query_block_count = -(-query_count // query_block_size)
    maximum_key_blocks_per_query = -(
        -(context_length + key_block_size - 1) // key_block_size
    )
    parent_keys = candidates.parent_key_positions
    document_starts = sequence.document_offsets.index_select(
        0,
        candidates.document_ids,
    )
    first_keys = torch.maximum(
        document_starts,
        parent_keys - context_length + 1,
    )
    first_blocks = torch.div(
        first_keys,
        key_block_size,
        rounding_mode="floor",
    )
    last_blocks = torch.div(
        parent_keys,
        key_block_size,
        rounding_mode="floor",
    )
    slots = torch.arange(
        maximum_key_blocks_per_query,
        dtype=torch.int64,
        device=parent_keys.device,
    )
    query_key_blocks = first_blocks[:, None] + slots[None, :]
    query_key_valid = query_key_blocks <= last_blocks[:, None]
    padded_query_count = query_block_count * query_block_size
    padding = padded_query_count - query_count
    block_rows = F.pad(
        query_key_blocks,
        (0, 0, 0, padding),
        value=key_block_count,
    ).reshape(query_block_count, -1)
    block_valid = F.pad(
        query_key_valid,
        (0, 0, 0, padding),
        value=False,
    ).reshape(query_block_count, -1)
    kv_counts, kv_indices = _pack_unique_block_rows(
        block_rows,
        block_valid,
    )
    q_counts, q_indices = _transpose_packed_block_relation(
        kv_counts,
        kv_indices,
        key_block_count,
    )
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
            candidates.document_ids[safe_query]
            == sequence.document_ids[safe_key]
        )
        key_position = sequence.sequence_positions[safe_key]
        parent_position = parent_sequence_positions[safe_query]
        return (
            query_live
            & key_live
            & same_document
            & key_index.le(candidates.parent_key_positions[safe_query])
            & key_index.ge(first_keys[safe_query])
            & key_position.le(parent_position)
        )

    block_mask = BlockMask(
        seq_lengths=(query_count, key_count),
        kv_num_blocks=kv_counts.to(torch.int32).view(
            1,
            1,
            query_block_count,
        ),
        kv_indices=kv_indices.to(torch.int32).view(
            1,
            1,
            query_block_count,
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
    lower_block_mask_to_csr(
        block_mask,
        block_m=query_block_size,
        block_n=key_block_size,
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
        block_mask: BlockMask | None,
    ) -> ContinuousEpsilonZTCField:
        """Estimate the continuous field without receiving either target."""

        candidates = sequence.candidates
        match candidates.edge_positions.shape[0]:
            case 0:
                empty = states.new_empty((0,), dtype=torch.float32)
                return ContinuousEpsilonZTCField(empty, empty)
            case _:
                pass
        causal_mask = block_mask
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
        attended = self.attention(
            q=query,
            k=key,
            v=value,
            block_mask=causal_mask,
            positions=[candidates.query_sequence_positions],
            kv_positions=[sequence.sequence_positions],
            preprojected_output_layout="token_major",
        )[0]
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


def _epsilon_ztc_candidate_denominators(
    relation: PreparedEpsilonZTCRelation,
    candidate_positions: torch.Tensor,
) -> torch.Tensor:
    candidates = relation.sequence.candidates
    candidate_documents = candidates.document_ids.index_select(
        0,
        candidate_positions,
    )
    candidate_counts = candidates.document_offsets.diff()
    return candidate_counts.index_select(
        0,
        candidate_documents,
    ).clamp_min(1).to(torch.float32)


def epsilon_ztc_shallow_span_objective(
    shallow: ContinuousEpsilonZTCField,
    deep: ContinuousEpsilonZTCField,
    relation: PreparedEpsilonZTCRelation,
    candidate_positions: torch.Tensor,
) -> torch.Tensor:
    """Return one additive shallow field span under document denominators."""

    targets = relation.targets
    candidate_denominators = _epsilon_ztc_candidate_denominators(
        relation,
        candidate_positions,
    )
    target_field = targets.log_critical_epsilon.index_select(
        0,
        candidate_positions,
    )
    shallow_field_error = (
        shallow.log_critical_epsilon - target_field
    ).square()
    shallow_deep_agreement = (
        shallow.log_critical_epsilon
        - deep.log_critical_epsilon.detach()
    ).square() + (
        shallow.positive_precision.log()
        - deep.positive_precision.detach().log()
    ).square()
    return (
        (shallow_field_error + shallow_deep_agreement)
        / candidate_denominators
    ).sum()


def epsilon_ztc_deep_span_objective(
    deep: ContinuousEpsilonZTCField,
    relation: PreparedEpsilonZTCRelation,
    candidate_positions: torch.Tensor,
) -> torch.Tensor:
    """Return one additive deep field/rate span under document denominators."""

    candidates = relation.sequence.candidates
    targets = relation.targets
    candidate_denominators = _epsilon_ztc_candidate_denominators(
        relation,
        candidate_positions,
    )
    target_field = targets.log_critical_epsilon.index_select(
        0,
        candidate_positions,
    )
    deep_field_error = (deep.log_critical_epsilon - target_field).square()

    rate = targets.rate
    observed = packed_sorted_relation_intersection(
        candidate_positions,
        rate.candidate_positions,
    )
    observed_candidate_positions = rate.candidate_positions.index_select(
        0,
        observed.query_positions,
    )
    rate_documents = candidates.document_ids.index_select(
        0,
        observed_candidate_positions,
    )
    full_rate_documents = candidates.document_ids.index_select(
        0,
        rate.candidate_positions,
    )
    candidate_counts = candidates.document_offsets.diff()
    rate_counts = torch.bincount(
        full_rate_documents,
        minlength=candidate_counts.shape[0],
    )
    rate_denominators = rate_counts.index_select(
        0,
        rate_documents,
    ).clamp_min(1).to(torch.float32)
    deep_rate_field = ContinuousEpsilonZTCField(
        *(
            value.index_select(0, observed.source_positions)
            for value in deep
        )
    )
    deep_rate_logits = epsilon_ztc_field_logits(
        deep_rate_field,
        rate.sampled_log_epsilon.index_select(0, observed.query_positions),
    )
    deep_realized_bce = F.binary_cross_entropy_with_logits(
        deep_rate_logits,
        rate.realized_present.index_select(
            0,
            observed.query_positions,
        ).to(torch.float32),
        reduction="none",
    )
    return (deep_field_error / candidate_denominators).sum() + (
        deep_realized_bce / rate_denominators
    ).sum()




__all__ = [
    "ContinuousEpsilonZTCField",
    "EpsilonZTCEstimator",
    "EpsilonZTCEstimatorConfig",
    "build_epsilon_ztc_cross_attention_mask",
    "epsilon_ztc_field_logits",
    "epsilon_ztc_deep_span_objective",
    "epsilon_ztc_shallow_span_objective",
]
