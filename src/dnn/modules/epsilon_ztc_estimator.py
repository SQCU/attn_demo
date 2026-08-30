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

from .counted_document_ids import document_mean
import torch.nn.functional as F
from dc_attention import ProjectedAttention, lower_block_mask_to_csr
from de_fault_transformer.factorized_projection import (
    ConfiguredProjection,
    IndependentProjectionConfig,
)
from torch import nn
from torch.nn.attention.flex_attention import BlockMask

from src.data.epsilon_ztc_estimator_relation import (
    PackedEpsilonZTCCensoredSequenceLayout,
    PreparedEpsilonZTCRelation,
)
from src.data.source_sampling import exclusive_prefix_offsets


class EpsilonZTCEstimatorConfig(NamedTuple):
    """The single architecture configuration shared verbatim by A and B."""

    num_heads: int
    normalization_eps: float
    context_length: int
    attention_backend: str
    attention_native_kernel_target: str | None
    rope_native_kernel_target: str | None
    rope_dims: tuple[int, ...]
    rope_kind: str
    rope_theta: float
    rotary_dims: int
    projection: IndependentProjectionConfig
    minimum_precision: float
    query_block_size: int
    key_block_size: int


class ContinuousEpsilonZTCField(NamedTuple):
    """One monotone swept-rate survival curve per present candidate edge."""

    log_critical_epsilon: torch.Tensor
    positive_precision: torch.Tensor


class EpsilonZTCTrainingRelation(NamedTuple):
    """Per-document estimator columns and their one shared scalar objective."""

    metric_names: tuple[str, ...]
    metric_columns: torch.Tensor
    objective: torch.Tensor


class EpsilonZTCSpanObjectives(NamedTuple):
    """Additive shallow/deep objectives under full-document denominators."""

    shallow: torch.Tensor
    deep: torch.Tensor


class EpsilonZTCEstimatorPair(NamedTuple):
    """The identical shallow/deep operation and its shared training relation."""

    shallow: ContinuousEpsilonZTCField
    deep: ContinuousEpsilonZTCField
    training: EpsilonZTCTrainingRelation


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
    pair_queries = torch.repeat_interleave(query_blocks, counts)
    pair_offsets = exclusive_prefix_offsets(counts)
    pair_ordinals = (
        torch.arange(pair_queries.shape[0], device=counts.device)
        - pair_offsets.index_select(0, pair_queries)
    )
    pair_keys = indices[pair_queries, pair_ordinals]
    order = torch.argsort(pair_keys, stable=True)
    ordered_keys = pair_keys.index_select(0, order)
    ordered_queries = pair_queries.index_select(0, order)
    key_counts = torch.bincount(ordered_keys, minlength=key_block_count)
    key_offsets = exclusive_prefix_offsets(key_counts)
    pair_key_rows = torch.repeat_interleave(
        torch.arange(
            key_block_count,
            dtype=torch.int64,
            device=counts.device,
        ),
        key_counts,
    )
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
        self.attention = ProjectedAttention(
            head_dim=hidden_dim // config.num_heads,
            num_heads=config.num_heads,
            rope_dims=config.rope_dims,
            context_length=config.context_length,
            attention_backend=config.attention_backend,
            native_kernel_target=config.attention_native_kernel_target,
            rope_native_kernel_target=config.rope_native_kernel_target,
            rope_kind=config.rope_kind,
            rope_theta=config.rope_theta,
            rotary_dims=config.rotary_dims,
        ).to(device=device, dtype=dtype)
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
            self.config.num_heads,
            self.hidden_dim // self.config.num_heads,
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
    insertion = torch.searchsorted(
        candidate_positions,
        rate.candidate_positions,
    )
    searchable = torch.cat(
        (candidate_positions, candidate_positions.new_full((1,), -1))
    )
    rate_present = searchable.index_select(
        0,
        insertion.clamp_max(candidate_positions.shape[0]),
    ).eq(rate.candidate_positions)
    rate_positions = torch.nonzero(rate_present).flatten()
    local_rate_positions = insertion.index_select(0, rate_positions)
    observed_candidate_positions = rate.candidate_positions.index_select(
        0,
        rate_positions,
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
        deep.log_critical_epsilon.index_select(0, local_rate_positions),
        deep.positive_precision.index_select(0, local_rate_positions),
    )
    deep_rate_logits = epsilon_ztc_field_logits(
        deep_rate_field,
        rate.sampled_log_epsilon.index_select(0, rate_positions),
    )
    deep_realized_bce = F.binary_cross_entropy_with_logits(
        deep_rate_logits,
        rate.realized_present.index_select(0, rate_positions).to(torch.float32),
        reduction="none",
    )
    return (deep_field_error / candidate_denominators).sum() + (
        deep_realized_bce / rate_denominators
    ).sum()


def epsilon_ztc_span_objectives(
    shallow: ContinuousEpsilonZTCField,
    deep: ContinuousEpsilonZTCField,
    relation: PreparedEpsilonZTCRelation,
    candidate_positions: torch.Tensor,
) -> EpsilonZTCSpanObjectives:
    """Partition the unchanged document objective over candidate spans."""

    return EpsilonZTCSpanObjectives(
        shallow=epsilon_ztc_shallow_span_objective(
            shallow,
            deep,
            relation,
            candidate_positions,
        ),
        deep=epsilon_ztc_deep_span_objective(
            deep,
            relation,
            candidate_positions,
        ),
    )


def _causal_attention_pair_counts(
    sequence: PackedEpsilonZTCCensoredSequenceLayout,
    *,
    encoder_context_length: int,
    estimator_context_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count exact self- and parent-bounded cross-attention pairs by document."""

    candidates = sequence.candidates
    document_count = sequence.document_offsets.shape[0] - 1
    sequence_maxima = sequence.sequence_positions.new_zeros(document_count)
    sequence_maxima.scatter_reduce_(
        0,
        sequence.document_ids,
        sequence.sequence_positions,
        reduce="amax",
        include_self=True,
    )
    query_maxima = sequence.sequence_positions.new_zeros(document_count)
    query_maxima.scatter_reduce_(
        0,
        candidates.document_ids,
        candidates.query_sequence_positions,
        reduce="amax",
        include_self=True,
    )
    event_offsets = exclusive_prefix_offsets(
        torch.maximum(sequence_maxima, query_maxima) + 1
    )
    global_sequence_positions = (
        sequence.sequence_positions
        + event_offsets.index_select(0, sequence.document_ids)
    )
    physical_positions = torch.arange(
        global_sequence_positions.shape[0],
        dtype=torch.int64,
        device=global_sequence_positions.device,
    )
    encoder_first_positions = torch.maximum(
        torch.searchsorted(
            global_sequence_positions,
            global_sequence_positions - encoder_context_length + 1,
        ),
        sequence.document_offsets.index_select(0, sequence.document_ids),
    )
    encoder_pairs = physical_positions - encoder_first_positions + 1
    encoder_pairs_by_document = encoder_pairs.new_zeros(
        document_count
    ).index_add(0, sequence.document_ids, encoder_pairs)

    estimator_first_positions = torch.maximum(
        candidates.parent_key_positions - estimator_context_length + 1,
        sequence.document_offsets.index_select(0, candidates.document_ids),
    )
    estimator_pairs = (
        candidates.parent_key_positions - estimator_first_positions + 1
    )
    estimator_pairs_by_document = estimator_pairs.new_zeros(
        document_count
    ).index_add(0, candidates.document_ids, estimator_pairs)
    return encoder_pairs_by_document, estimator_pairs_by_document


def epsilon_ztc_training_relation(
    shallow: ContinuousEpsilonZTCField,
    deep: ContinuousEpsilonZTCField,
    relation: PreparedEpsilonZTCRelation,
    *,
    hidden_dim: int,
    encoder_layer_count: int,
    encoder_context_length: int,
    encoder_ffn_projection_flops_per_row: int,
    estimator_context_length: int,
) -> EpsilonZTCTrainingRelation:
    """Fit B to source observations and A to source plus detached B agreement."""

    candidates = relation.sequence.candidates
    targets = relation.targets
    rate = targets.rate
    target_present = rate.realized_present.to(torch.float32)
    shallow_rate_field = ContinuousEpsilonZTCField(
        shallow.log_critical_epsilon.index_select(
            0,
            rate.candidate_positions,
        ),
        shallow.positive_precision.index_select(
            0,
            rate.candidate_positions,
        ),
    )
    deep_rate_field = ContinuousEpsilonZTCField(
        deep.log_critical_epsilon.index_select(
            0,
            rate.candidate_positions,
        ),
        deep.positive_precision.index_select(
            0,
            rate.candidate_positions,
        ),
    )
    shallow_logits = epsilon_ztc_field_logits(
        shallow_rate_field,
        rate.sampled_log_epsilon,
    )
    deep_logits = epsilon_ztc_field_logits(
        deep_rate_field,
        rate.sampled_log_epsilon,
    )
    shallow_field_error = (
        shallow.log_critical_epsilon - targets.log_critical_epsilon
    ).square()
    deep_field_error = (
        deep.log_critical_epsilon - targets.log_critical_epsilon
    ).square()
    shallow_realized_bce = F.binary_cross_entropy_with_logits(
        shallow_logits,
        target_present,
        reduction="none",
    )
    deep_realized_bce = F.binary_cross_entropy_with_logits(
        deep_logits,
        target_present,
        reduction="none",
    )
    shallow_deep_agreement = (
        shallow.log_critical_epsilon
        - deep.log_critical_epsilon.detach()
    ).square() + (
        shallow.positive_precision.log()
        - deep.positive_precision.detach().log()
    ).square()
    shallow_accuracy = shallow_logits.ge(0).eq(rate.realized_present)
    deep_accuracy = deep_logits.ge(0).eq(rate.realized_present)
    document_count = candidates.document_offsets.shape[0] - 1
    rate_documents = candidates.document_ids.index_select(
        0,
        rate.candidate_positions,
    )
    rate_offsets = exclusive_prefix_offsets(
        torch.bincount(rate_documents, minlength=document_count)
    )
    shallow_field_document = document_mean(
        shallow_field_error,
        candidates.document_ids,
        candidates.document_offsets,
    )
    shallow_realized_document = document_mean(
        shallow_realized_bce,
        rate_documents,
        rate_offsets,
    )
    shallow_deep_document = document_mean(
        shallow_deep_agreement,
        candidates.document_ids,
        candidates.document_offsets,
    )
    deep_field_document = document_mean(
        deep_field_error,
        candidates.document_ids,
        candidates.document_offsets,
    )
    deep_realized_document = document_mean(
        deep_realized_bce,
        rate_documents,
        rate_offsets,
    )
    shallow_accuracy_document = document_mean(
        shallow_accuracy.to(torch.float32),
        rate_documents,
        rate_offsets,
    )
    deep_accuracy_document = document_mean(
        deep_accuracy.to(torch.float32),
        rate_documents,
        rate_offsets,
    )
    shallow_precision_document = document_mean(
        shallow.positive_precision,
        candidates.document_ids,
        candidates.document_offsets,
    )
    deep_precision_document = document_mean(
        deep.positive_precision,
        candidates.document_ids,
        candidates.document_offsets,
    )
    candidate_counts = candidates.document_offsets.diff().to(torch.float32)
    rate_observation_counts = rate_offsets.diff().to(torch.float32)
    censored_sequence_rows = (
        relation.sequence.document_offsets.diff().to(torch.float32)
    )
    encoder_pairs, estimator_pairs = _causal_attention_pair_counts(
        relation.sequence,
        encoder_context_length=encoder_context_length,
        estimator_context_length=estimator_context_length,
    )
    encoder_pairs = encoder_pairs.to(torch.float32)
    estimator_pairs = estimator_pairs.to(torch.float32)
    hidden = float(hidden_dim)
    encoder_dense_flops = float(encoder_layer_count) * (
        censored_sequence_rows
        * (
            8.0 * hidden * hidden
            + float(encoder_ffn_projection_flops_per_row)
        )
        + 4.0 * hidden * encoder_pairs
    )
    estimator_dense_flops = (
        12.0 * censored_sequence_rows * hidden * hidden
        + 4.0 * candidate_counts * hidden * hidden
        + 8.0 * candidate_counts * hidden
        + 8.0 * estimator_pairs * hidden
    )
    added_matmul_flops = encoder_dense_flops + estimator_dense_flops
    conditioning_omissions = relation.conditioning_omissions
    metric_columns = torch.stack(
        (
            shallow_field_document,
            shallow_realized_document,
            shallow_deep_document,
            deep_field_document,
            deep_realized_document,
            shallow_accuracy_document,
            deep_accuracy_document,
            shallow_precision_document,
            deep_precision_document,
            candidate_counts,
            rate_observation_counts,
            censored_sequence_rows,
            encoder_pairs,
            estimator_pairs,
            added_matmul_flops,
            conditioning_omissions.rejected_refinement_node_counts.to(
                torch.float64
            ),
            conditioning_omissions.omitted_coefficient_row_counts.to(
                torch.float64
            ),
            conditioning_omissions.omitted_coefficient_scalar_counts.to(
                torch.float64
            ),
            conditioning_omissions.omitted_coefficient_input_bytes.to(
                torch.float64
            ),
        ),
        dim=1,
    )
    active_documents = candidate_counts > 0
    field_objective = (
        (
            shallow_field_document
            + shallow_deep_document
            + deep_field_document
        )[active_documents].sum()
        / active_documents.sum().clamp_min(1).to(
            shallow_field_document.dtype
        )
    )
    rate_documents_present = rate_observation_counts > 0
    rate_objective = (
        deep_realized_document[rate_documents_present].sum()
        / rate_documents_present.sum().clamp_min(1).to(
            shallow_field_document.dtype
        )
    )
    objective = field_objective + rate_objective
    return EpsilonZTCTrainingRelation(
        metric_names=(
            "epsilon_ztc_shallow_log_critical_epsilon_mse",
            "epsilon_ztc_shallow_realized_edge_bce",
            "epsilon_ztc_shallow_detached_deep_field_mse",
            "epsilon_ztc_deep_log_critical_epsilon_mse",
            "epsilon_ztc_deep_realized_edge_bce",
            "epsilon_ztc_shallow_realized_edge_accuracy",
            "epsilon_ztc_deep_realized_edge_accuracy",
            "epsilon_ztc_shallow_positive_precision_mean",
            "epsilon_ztc_deep_positive_precision_mean",
            "epsilon_ztc_candidate_edge_count",
            "epsilon_ztc_rate_observation_count",
            "epsilon_ztc_censored_sequence_row_count",
            "epsilon_ztc_censored_encoder_attention_pair_count",
            "epsilon_ztc_estimator_attention_pair_count",
            "epsilon_ztc_added_matmul_flops",
            "rejected_refinement_node_count",
            "encoder_conditioning_omitted_coefficient_row_count",
            "encoder_conditioning_omitted_coefficient_scalar_count",
            "encoder_conditioning_omitted_input_byte_count",
        ),
        metric_columns=metric_columns,
        objective=objective,
    )


__all__ = [
    "ContinuousEpsilonZTCField",
    "EpsilonZTCEstimator",
    "EpsilonZTCEstimatorConfig",
    "EpsilonZTCEstimatorPair",
    "EpsilonZTCSpanObjectives",
    "EpsilonZTCTrainingRelation",
    "build_epsilon_ztc_cross_attention_mask",
    "epsilon_ztc_field_logits",
    "epsilon_ztc_deep_span_objective",
    "epsilon_ztc_shallow_span_objective",
    "epsilon_ztc_span_objectives",
    "epsilon_ztc_training_relation",
]
