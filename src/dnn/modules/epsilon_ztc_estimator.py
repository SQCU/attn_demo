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
    PreparedEpsilonZTCRelation,
)

from .projected_attention_config import (
    ProjectedAttentionConfig,
    configured_projected_attention,
)
from .sparse_packed_attention import partition_sparse_attention_neighbors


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


class EpsilonZTCAttentionContext(NamedTuple):
    """Only the positional operands consumed by the two field heads."""

    document_ids: torch.Tensor
    sequence_positions: torch.Tensor
    parent_key_positions: torch.Tensor
    query_sequence_positions: torch.Tensor
    query_document_ids: torch.Tensor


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


@torch.compile(fullgraph=True, dynamic=True)
def _epsilon_ztc_attention_intervals(
    parent_keys: torch.Tensor,
    first_keys: torch.Tensor,
    key_count: int,
    query_block_size: int,
    key_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lower ordered parent intervals and their transpose without incidence tables."""

    query_count = parent_keys.shape[0]
    query_starts = torch.arange(
        0, query_count, query_block_size, device=parent_keys.device,
    )
    query_ends = (query_starts + query_block_size - 1).clamp_max(query_count - 1)
    first_blocks = first_keys[query_starts] // key_block_size
    last_blocks = parent_keys[query_ends] // key_block_size
    key_blocks = torch.arange(
        -(-key_count // key_block_size), device=parent_keys.device,
    )
    # Both endpoints are monotone in the source's present CSR edge order.
    # Inverting their intervals with two searches gives the exact transpose
    # of the conservative block band, including blocks with no incident query.
    first_queries = torch.searchsorted(last_blocks, key_blocks)
    query_limits = torch.searchsorted(first_blocks, key_blocks, right=True)
    kv_counts = last_blocks - first_blocks + 1
    q_counts = query_limits - first_queries
    widths = torch.stack((kv_counts.amax(), q_counts.amax()))
    return first_blocks, kv_counts, first_queries, q_counts, widths


@torch.compile(fullgraph=True, dynamic=True)
def _epsilon_ztc_attention_indices(
    first_blocks: torch.Tensor,
    counts: torch.Tensor,
    width: int,
) -> torch.Tensor:
    slots = torch.arange(width, device=first_blocks.device)
    return torch.where(
        slots[None, :] < counts[:, None],
        first_blocks[:, None] + slots[None, :],
        0,
    ).to(torch.int32)


@torch.compile(fullgraph=True, dynamic=True)
def _partition_epsilon_ztc_attention_tiles(
    counts: torch.Tensor,
    indices: torch.Tensor,
    first_keys: torch.Tensor,
    parent_keys: torch.Tensor,
    key_count: int,
    query_block_size: int,
    key_block_size: int,
    *,
    transpose: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prove complete tile visibility from monotone candidate intervals."""

    owners = torch.arange(counts.shape[0], device=indices.device)[:, None]
    query_blocks, key_blocks = (indices, owners) if transpose else (owners, indices)
    query_start = query_blocks.to(torch.int64) * query_block_size
    query_end = query_start + query_block_size - 1
    key_start = key_blocks.to(torch.int64) * key_block_size
    key_end = key_start + key_block_size - 1
    query_count = parent_keys.shape[0]
    q0 = query_start.clamp_max(query_count - 1)
    q1 = query_end.clamp_max(query_count - 1)
    # first_keys already includes the source-document boundary. If a query
    # tile straddles documents, its latest first key exceeds its earliest
    # parent and the common visible interval is empty.
    full = (
        (query_end < query_count)
        & (key_end < key_count)
        & (key_start >= first_keys[q1])
        & (key_end <= parent_keys[q0])
    )
    neighbor_count = (-(-query_count // query_block_size) if transpose
                      else -(-key_count // key_block_size))
    return partition_sparse_attention_neighbors(counts, indices, full, neighbor_count)


def build_epsilon_ztc_cross_attention_mask(
    sequence: EpsilonZTCAttentionContext,
    *,
    first_key_positions: torch.Tensor,
    query_block_size: int,
    key_block_size: int,
) -> BlockMask:
    """Lower the complete candidate cover to a sparse forward/backward band."""

    parent_keys = sequence.parent_key_positions
    query_documents = sequence.query_document_ids
    query_count = parent_keys.shape[0]
    key_count = sequence.sequence_positions.shape[0]
    key_block_count = -(-key_count // key_block_size)
    query_block_count = -(-query_count // query_block_size)
    first_keys = first_key_positions
    first_blocks, kv_counts, first_queries, q_counts, widths = (
        _epsilon_ztc_attention_intervals(
            parent_keys, first_keys, key_count, query_block_size, key_block_size,
        )
    )
    # BlockMask stores rectangular lists of sparse neighbours. Transfer only
    # their two maximum degrees once per cover to allocate those lists; never
    # construct a query-by-key incidence table (even at block resolution).
    kv_width, q_width = widths.tolist()
    kv_indices = _epsilon_ztc_attention_indices(first_blocks, kv_counts, kv_width)
    q_indices = _epsilon_ztc_attention_indices(first_queries, q_counts, q_width)
    kv_counts, kv_indices, full_kv_counts, full_kv_indices = _partition_epsilon_ztc_attention_tiles(
        kv_counts, kv_indices, first_keys, parent_keys, key_count,
        query_block_size, key_block_size, transpose=False,
    )
    q_counts, q_indices, full_q_counts, full_q_indices = _partition_epsilon_ztc_attention_tiles(
        q_counts, q_indices, first_keys, parent_keys, key_count,
        query_block_size, key_block_size, transpose=True,
    )
    parent_sequence_positions = sequence.sequence_positions.index_select(
        0,
        parent_keys,
    )

    query_terminal, key_terminal = parent_keys.new_tensor((query_count, key_count)).unbind()
    last_query = query_terminal - 1
    last_key = key_terminal - 1

    def mask_mod(_batch, _head, query_index, key_index):
        query_live = query_index < query_terminal
        key_live = key_index < key_terminal
        safe_query = query_index.clamp_max(last_query)
        safe_key = key_index.clamp_max(last_key)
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
        kv_num_blocks=kv_counts.to(torch.int32).view(1, 1, query_block_count),
        kv_indices=kv_indices.view(1, 1, query_block_count, kv_width),
        full_kv_num_blocks=full_kv_counts.view(1, 1, query_block_count),
        full_kv_indices=full_kv_indices.view(1, 1, query_block_count, kv_width),
        q_num_blocks=q_counts.to(torch.int32).view(
            1,
            1,
            key_block_count,
        ),
        q_indices=q_indices.view(1, 1, key_block_count, q_width),
        full_q_num_blocks=full_q_counts.view(1, 1, key_block_count),
        full_q_indices=full_q_indices.view(1, 1, key_block_count, q_width),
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
        sequence: EpsilonZTCAttentionContext,
        block_mask: BlockMask,
    ) -> ContinuousEpsilonZTCField:
        """Estimate the continuous field without receiving either target."""

        states = states.detach()
        match sequence.parent_key_positions.shape[0]:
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
            sequence.parent_key_positions,
        ).permute(1, 0, 2)[None]
        key = key_rows.permute(1, 0, 2)[None]
        value = value_rows.permute(1, 0, 2)[None]
        attended = self.attention(
            q=query,
            k=key,
            v=value,
            block_mask=block_mask,
            positions=[sequence.query_sequence_positions],
            kv_positions=[sequence.sequence_positions],
            preprojected_output_layout="token_major",
        )[0]
        parent_states = states.index_select(
            0,
            sequence.parent_key_positions,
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
    "EpsilonZTCAttentionContext",
    "EpsilonZTCObjectiveRows",
    "EpsilonZTCEstimator",
    "EpsilonZTCEstimatorConfig",
    "build_epsilon_ztc_cross_attention_mask",
    "epsilon_ztc_field_logits",
    "epsilon_ztc_objective_rows",
    "epsilon_ztc_deep_span_objective",
    "epsilon_ztc_shallow_span_objective",
]
