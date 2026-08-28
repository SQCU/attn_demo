"""Named tensor transformations for the literal task-basis autoencoder."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows
from torch.nn.attention.flex_attention import BlockMask

from src.data import basis_geometry as basis_geometry_schema
from src.data.basis_rows import (
    COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
    PackedBasisLayout,
    PackedBasisRows,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
    align_basis_rows,
    basis_graph_field_document_relation,
    join_basis_layout_values,
)
from src.data.coefficient_population_preconditioning import (
    coefficient_population_sigmas,
    precondition_coefficient_values,
    restore_coefficient_values,
)
from src.data.model_tensor_packets import (
    BasisEncoderTensorPacket,
)
from src.data.production_autoembedding_relation import (
    ProductionAutoembeddingEvidence,
    aligned_coefficient_autoembedding_evidence,
)
from src.data.epsilon_ztc_estimator_relation import (
    prepare_epsilon_ztc_relation,
)

from .counted_document_ids import counted_document_ids
from .packed_causal_transformer import PackedCausalTransformerWorkspace
from .packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingResult,
    PackedLiteralPrefixLayout,
    prepare_packed_literal_prefix_layout,
)
from .epsilon_ztc_estimator import (
    EpsilonZTCEstimatorPair,
    build_epsilon_ztc_cross_attention_mask,
    epsilon_ztc_training_relation,
)
from .sparse_packed_attention import build_sparse_packed_local_causal_block_mask
from .task_basis_decoder import PreparedTaskBasisDecoding, TaskBasisDecoding
from .task_basis_encoder import (
    PreparedEpsilonZTCEncoding,
    PreparedTaskBasisEncoding,
    TaskBasisEncoderOutput,
    TaskBasisEncoding,
)
from .task_basis_graph_field_rvq import GraphFieldRVQCode
from .task_basis_metadata_types import (
    DecodedTaskBasisMetadata,
    PackedTaskBasisMetadataTokens,
)

match TYPE_CHECKING:
    case True:
        from de_fault_transformer.factorized_projection import ConfiguredProjection

        from .task_basis_encoder import TaskBasisEncoder
        from .task_basis_tokenizer import TaskBasisSpectralTokenizer
    case False:
        pass


class PackedTokenDocuments(NamedTuple):
    token_ids: torch.Tensor
    document_offsets: torch.Tensor


class PreparedLiteralSequence(NamedTuple):
    packed: PackedLiteralPrefixEmbeddingResult
    block_mask: BlockMask


class TaskBasisExecutionWorkspace(NamedTuple):
    encoder: PackedCausalTransformerWorkspace
    epsilon_ztc_encoder: PackedCausalTransformerWorkspace
    decoder: PackedCausalTransformerWorkspace


class TaskBasisAutoencoding(NamedTuple):
    encoder: TaskBasisEncoderOutput
    decoder: TaskBasisDecoding


def _document_sum(
    values: torch.Tensor,
    document_ids: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    return values.new_zeros((document_count,) + values.shape[1:]).index_add(
        0,
        document_ids,
        values,
    )


def _document_mean(
    values: torch.Tensor,
    document_ids: torch.Tensor,
    document_offsets: torch.Tensor,
) -> torch.Tensor:
    counts = document_offsets.diff()
    sums = _document_sum(values, document_ids, counts.shape[0])
    denominator = counts.clamp_min(1).to(values.dtype)
    return sums / denominator.reshape((-1,) + (1,) * (values.ndim - 1))


def _activation_projection_flop_factor(activation: str) -> int:
    """Return multiply-add FLOPs per H-by-intermediate projection pair."""

    match activation:
        case "gelu":
            return 4
        case "swiglu" | "gelu_mul" | "gelu_pytorch_tanh":
            return 6
        case unsupported:
            raise KeyError(f"unsupported FFN activation {unsupported!r}")


def _ffn_projection_flops_per_row(encoder: "TaskBasisEncoder") -> int:
    """Count configured FFN/router matrix multiplies for one trunk row."""

    ffn = encoder.config.encoder_backbone.ffn
    hidden = int(ffn.hidden_dim)
    dense = (
        _activation_projection_flop_factor(ffn.activation)
        * hidden
        * int(ffn.ffn_dim)
    )
    match int(ffn.num_experts):
        case 1:
            return dense
        case expert_count:
            expert = (
                _activation_projection_flop_factor(ffn.moe_activation)
                * hidden
                * int(ffn.moe_intermediate_size)
            )
            router = 2 * hidden * expert_count
            routed = expert * int(ffn.top_k)
            shared = expert * int(ffn.num_shared_experts)
            parallel_dense = dense * int(bool(ffn.parallel_dense_moe))
            residual_dense = (
                4
                * hidden
                * int(ffn.ffn_dim)
                * int(bool(ffn.residual_dense_gelu))
            )
            return (
                router
                + routed
                + shared
                + parallel_dense
                + residual_dense
            )


def _geometry_integer_metric_columns(
    target: PackedIntegerDescriptorRows,
    recovered: PackedIntegerDescriptorRows,
) -> torch.Tensor:
    """Measure the decoded header in its declared integer representation."""

    document_count = target.document_row_offsets.shape[0] - 1
    target_counts = target.document_row_offsets.diff()
    recovered_counts = recovered.document_row_offsets.diff()
    target_document_ids = counted_document_ids(
        target.document_row_offsets,
        target.values.shape[0],
    )
    recovered_document_ids = counted_document_ids(
        recovered.document_row_offsets,
        recovered.values.shape[0],
    )
    recovered_local_rows = (
        torch.arange(recovered.values.shape[0], device=recovered.values.device)
        - recovered.document_row_offsets.index_select(0, recovered_document_ids)
    )
    recovered_in_target = recovered_local_rows < target_counts.index_select(
        0,
        recovered_document_ids,
    )
    recovered_positions = torch.nonzero(recovered_in_target).flatten()
    recovered_destinations = (
        target.document_row_offsets.index_select(
            0,
            recovered_document_ids.index_select(0, recovered_positions),
        )
        + recovered_local_rows.index_select(0, recovered_positions)
    )
    recovered_values = torch.zeros(
        target.values.shape,
        dtype=torch.int64,
        device=target.values.device,
    )
    recovered_values.index_copy_(
        0,
        recovered_destinations,
        torch.round(
            recovered.values.index_select(0, recovered_positions)
        ).to(torch.int64),
    )
    recovered_present = torch.zeros(
        target.values.shape[0],
        dtype=torch.bool,
        device=target.values.device,
    )
    recovered_present.index_fill_(0, recovered_destinations, True)
    integer_error = torch.where(
        recovered_present[:, None],
        target.values.to(torch.int64) - recovered_values,
        torch.ones_like(recovered_values),
    )
    aligned_mismatch_counts = _document_sum(
        (
            target.values.to(torch.int64).ne(recovered_values)
            | ~recovered_present[:, None]
        ).to(torch.float32).sum(1),
        target_document_ids,
        document_count,
    )
    aligned_squared_error = _document_sum(
        integer_error.to(torch.float64).square().sum(1),
        target_document_ids,
        document_count,
    )
    extra_scalar_counts = (
        recovered_counts - target_counts
    ).clamp_min(0) * target.values.shape[1]
    mismatch_counts = aligned_mismatch_counts + extra_scalar_counts
    squared_error = aligned_squared_error + extra_scalar_counts
    scalar_counts = (
        torch.maximum(target_counts, recovered_counts) * target.values.shape[1]
    ).clamp_min(1).to(torch.float64)
    return torch.stack(
        (
            mismatch_counts.to(torch.float64) / scalar_counts,
            squared_error / scalar_counts,
        ),
        dim=1,
    ).to(torch.float32)


def _task_basis_geometry_target(
    packet: BasisEncoderTensorPacket,
    sparsity_token_counts: torch.Tensor,
) -> PackedIntegerDescriptorRows:
    """Form the exact integer header transmitted by this packet."""

    geometry_values = packet.metadata_img_values.clone()
    summary_positions = packet.metadata_img_document_row_offsets[:-1]
    geometry_values[
        summary_positions,
        basis_geometry_schema.SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN,
    ] = sparsity_token_counts[:, 0]
    geometry_values[
        summary_positions,
        basis_geometry_schema.SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN,
    ] = sparsity_token_counts[:, 1]
    return PackedIntegerDescriptorRows(
        values=geometry_values,
        document_row_offsets=packet.metadata_img_document_row_offsets,
    )


def task_basis_decoded_geometry_metric_columns(
    packet: BasisEncoderTensorPacket,
    metadata: PackedTaskBasisMetadataTokens,
    decoded_geometry: PackedIntegerDescriptorRows,
) -> torch.Tensor:
    """Measure the final framed-and-decoded metadata relation per document."""

    return _geometry_integer_metric_columns(
        _task_basis_geometry_target(packet, metadata.sparsity_token_counts),
        decoded_geometry,
    )


def _project_basis_rows(
    values: torch.Tensor,
    projection_family_ids: torch.Tensor,
    coarsest_projection: "ConfiguredProjection",
    refined_projection: "ConfiguredProjection",
) -> torch.Tensor:
    row_positions = torch.arange(
        values.shape[0],
        dtype=torch.int64,
        device=values.device,
    )
    coarsest_positions = row_positions[
        projection_family_ids == COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID
    ]
    refined_positions = row_positions[
        projection_family_ids == REFINED_BASIS_ROW_PROJECTION_FAMILY_ID
    ]
    projected = torch.empty_like(values)
    projected.index_copy_(
        0,
        coarsest_positions,
        coarsest_projection(values.index_select(0, coarsest_positions)),
    )
    projected.index_copy_(
        0,
        refined_positions,
        refined_projection(values.index_select(0, refined_positions)),
    )
    return projected


def embed_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    values: torch.Tensor,
    layout: PackedBasisLayout,
) -> torch.Tensor:
    """Apply explicit row ``c_in`` and the source-declared projection family."""

    coarsest_projection = model.encoder.coarsest_basis_row_embedding
    lane_positions = torch.arange(values.shape[1], device=values.device)
    live = lane_positions[None, :] < layout.valid_counts[:, None]
    population_sigmas = coefficient_population_sigmas(
        layout.population_sigma,
        layout.population_sigma_positions,
        values,
    )
    normalized_values = precondition_coefficient_values(
        values,
        population_sigmas,
    )
    padded = F.pad(
        torch.where(
            live,
            normalized_values,
            torch.zeros_like(normalized_values),
        ).to(
            dtype=coarsest_projection.weight.dtype
        ),
        (0, model.config.hidden_dim - values.shape[1]),
    )
    return _project_basis_rows(
        padded,
        layout.projection_family_ids,
        coarsest_projection,
        model.encoder.refined_basis_row_embedding,
    )


def _unembed_normalized_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    hidden: torch.Tensor,
    layout: PackedBasisLayout,
) -> torch.Tensor:
    """Emit normalized coefficient rows before the literal ``c_out``."""

    coarsest_projection = model.decoder.coarsest_basis_row_unembedding
    return _project_basis_rows(
        hidden.to(dtype=coarsest_projection.weight.dtype),
        layout.projection_family_ids,
        coarsest_projection,
        model.decoder.refined_basis_row_unembedding,
    )


def _select_task_basis_scalar_lanes(
    normalized: torch.Tensor,
    valid_counts: torch.Tensor,
    lane_positions: torch.Tensor,
) -> torch.Tensor:
    selected = normalized.index_select(1, lane_positions).to(torch.float32)
    live = lane_positions[None, :] < valid_counts[:, None]
    return torch.where(live, selected, torch.zeros_like(selected))


def _task_basis_rows_with_values(
    layout: PackedBasisLayout,
    values: torch.Tensor,
) -> PackedBasisRows:
    """Pair values with the exact source-authored decoder row relation."""

    return PackedBasisRows(
        values=values,
        addresses=layout.addresses,
        root_span_positions=layout.root_span_positions,
        refinement_stages=layout.refinement_stages,
        refinement_node_positions=layout.refinement_node_positions,
        complete_row_positions=layout.complete_row_positions,
        valid_counts=layout.valid_counts,
        document_ids=layout.document_ids,
        document_offsets=layout.document_offsets,
    )


def autoembed_normalized_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> PackedBasisRows:
    """Apply production ingress/egress and retain output before ``c_out``."""

    layout = packet.content_layout
    normalized = _unembed_normalized_task_basis_rows(
        model,
        embed_task_basis_rows(model, packet.rows.values, layout),
        layout,
    )
    return _task_basis_rows_with_values(
        layout,
        _select_task_basis_scalar_lanes(
            normalized,
            layout.valid_counts,
            torch.arange(packet.rows.values.shape[1], device=normalized.device),
        ),
    )


def autoembed_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> PackedBasisRows:
    """Apply the production affine pair without either transformer trunk."""

    normalized = autoembed_normalized_task_basis_rows(model, packet)
    layout = packet.content_layout
    population_sigmas = coefficient_population_sigmas(
        layout.population_sigma,
        layout.population_sigma_positions,
        normalized.values,
    )
    return normalized._replace(
        values=restore_coefficient_values(
            normalized.values,
            population_sigmas,
        )
    )


def production_autoembedding_evidence(
    model: "TaskBasisSpectralTokenizer",
    source_identities: torch.Tensor,
    packet: BasisEncoderTensorPacket,
) -> ProductionAutoembeddingEvidence:
    """Measure the production affine pair over one ragged source document."""

    normalized = autoembed_normalized_task_basis_rows(model, packet)
    return aligned_coefficient_autoembedding_evidence(
        source_identities,
        packet.rows,
        packet.content_layout,
        normalized.values,
    )


def _concatenate_document_token_sequences(
    sequences: tuple[PackedTokenDocuments, ...],
    namespaces: tuple[int, ...],
) -> PackedTokenDocuments:
    """Concatenate the declared token spans in literal sequence order."""

    document_count = sequences[0].document_offsets.shape[0] - 1
    lengths = torch.stack(
        tuple(sequence.document_offsets.diff() for sequence in sequences)
    )
    total_lengths = lengths.sum(0)
    document_offsets = torch.cat(
        (
            total_lengths.new_zeros(1),
            total_lengths.cumsum(0),
        )
    )
    token_ids = sequences[0].token_ids.new_empty(document_offsets[-1])
    documents = torch.arange(
        document_count,
        dtype=torch.int64,
        device=token_ids.device,
    )
    preceding = torch.zeros_like(total_lengths)
    for sequence, namespace, sequence_lengths in zip(
        sequences,
        namespaces,
        lengths,
        strict=True,
    ):
        source_documents = torch.repeat_interleave(documents, sequence_lengths)
        source_positions = torch.arange(
            source_documents.shape[0],
            device=token_ids.device,
        )
        local_ordinals = (
            source_positions
            - sequence.document_offsets.index_select(0, source_documents)
        )
        destinations = (
            document_offsets.index_select(0, source_documents)
            + preceding.index_select(0, source_documents)
            + local_ordinals
        )
        token_ids.index_copy_(
            0,
            destinations,
            sequence.token_ids.index_select(0, source_positions) + namespace,
        )
        preceding = preceding + sequence_lengths
    return PackedTokenDocuments(token_ids, document_offsets)


def _geometry_token_documents(
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    *,
    document_end_token: int,
) -> PackedTokenDocuments:
    """Recover the exact first prefix from its fixed RVQ framing token."""

    documents = counted_document_ids(document_offsets, token_ids.shape[0])
    local_ordinals = (
        torch.arange(token_ids.shape[0], device=token_ids.device)
        - document_offsets.index_select(0, documents)
    )
    document_count = document_offsets.shape[0] - 1
    terminal_candidates = torch.where(
        token_ids.eq(document_end_token),
        local_ordinals,
        torch.full_like(local_ordinals, token_ids.shape[0]),
    )
    terminals = torch.full(
        (document_count,),
        token_ids.shape[0],
        dtype=torch.int64,
        device=token_ids.device,
    ).scatter_reduce(
        0,
        documents,
        terminal_candidates,
        reduce="amin",
        include_self=True,
    )
    active = local_ordinals <= terminals.index_select(0, documents)
    lengths = torch.bincount(documents[active], minlength=document_count)
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    return PackedTokenDocuments(token_ids[active], offsets)


def _metadata_field_token_documents(
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    geometry_lengths: torch.Tensor,
    preceding_counts: torch.Tensor,
    counts: torch.Tensor,
    namespace: int,
) -> PackedTokenDocuments:
    documents = counted_document_ids(document_offsets, token_ids.shape[0])
    local_ordinals = (
        torch.arange(token_ids.shape[0], device=token_ids.device)
        - document_offsets.index_select(0, documents)
    )
    begins = geometry_lengths + preceding_counts
    relative = local_ordinals - begins.index_select(0, documents)
    active = (relative >= 0) & (relative < counts.index_select(0, documents))
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return PackedTokenDocuments(token_ids[active] - namespace, offsets)


def _owned_graph_field_rvq_fit_contribution(
    row_fit_numerators: torch.Tensor,
    owned_positions: torch.Tensor,
    owned_documents: torch.Tensor,
    document_count: int,
    full_document_denominators: torch.Tensor,
) -> torch.Tensor:
    """Sum disjoint row numerators over fixed full-document denominators."""

    numerators = _document_sum(
        row_fit_numerators.index_select(0, owned_positions),
        owned_documents,
        document_count,
    )
    return (numerators / full_document_denominators).sum()


def decode_task_basis_metadata(
    model: "TaskBasisSpectralTokenizer",
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    layout: PackedBasisLayout,
    complete_layout: PackedBasisLayout,
) -> DecodedTaskBasisMetadata:
    geometry_rvq = model.encoder.metadata_rvq
    intrinsic_namespace = geometry_rvq.token_layout.vocabulary_limit
    realized_namespace = (
        intrinsic_namespace + model.encoder.intrinsic_sparsity_rvq.vocabulary_size
    )
    geometry_tokens = _geometry_token_documents(
        token_ids,
        document_offsets,
        document_end_token=geometry_rvq.token_layout.document_end,
    )
    decoded_geometry = geometry_rvq.decode(
        geometry_tokens.token_ids,
        geometry_tokens.document_offsets,
    )
    geometry = PackedIntegerDescriptorRows(
        values=torch.round(decoded_geometry.values).to(torch.int64),
        document_row_offsets=decoded_geometry.document_row_offsets,
    )
    geometry_lengths = geometry_tokens.document_offsets.diff()
    summary_positions = geometry.document_row_offsets[:-1]
    intrinsic_counts = geometry.values[
        summary_positions,
        basis_geometry_schema.SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN,
    ]
    realized_counts = geometry.values[
        summary_positions,
        basis_geometry_schema.SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN,
    ]
    intrinsic_tokens = _metadata_field_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        torch.zeros_like(intrinsic_counts),
        intrinsic_counts,
        intrinsic_namespace,
    )
    realized_tokens = _metadata_field_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        intrinsic_counts,
        realized_counts,
        realized_namespace,
    )
    intrinsic_code = GraphFieldRVQCode(
        intrinsic_tokens.token_ids,
        intrinsic_tokens.document_offsets,
    )
    realized_code = GraphFieldRVQCode(
        realized_tokens.token_ids,
        realized_tokens.document_offsets,
    )
    return DecodedTaskBasisMetadata(
        geometry=geometry,
        intrinsic_code=intrinsic_code,
        realized_code=realized_code,
        complete_layout=complete_layout,
        layout=layout,
    )


def encode_task_basis_metadata(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> PackedTaskBasisMetadataTokens:
    geometry_rvq = model.encoder.metadata_rvq
    intrinsic_rvq = model.encoder.intrinsic_sparsity_rvq
    realized_rvq = model.encoder.realized_sparsity_rvq
    intrinsic_namespace = geometry_rvq.token_layout.vocabulary_limit
    realized_namespace = intrinsic_namespace + intrinsic_rvq.vocabulary_size
    intrinsic = intrinsic_rvq(packet.intrinsic_sparsity)
    realized = realized_rvq(packet.realized_sparsity)
    sparsity_token_counts = torch.stack(
        (
            intrinsic.code.document_token_offsets.diff(),
            realized.code.document_token_offsets.diff(),
        ),
        dim=1,
    )
    rows = _task_basis_geometry_target(
        packet,
        sparsity_token_counts,
    )
    row_count = rows.values.shape[0]
    geometry = geometry_rvq(
        rows,
        torch.full(
            (row_count,),
            model.config.metadata_rvq_stage_count,
            dtype=torch.int64,
            device=rows.values.device,
        ),
        torch.ones(
            (row_count,),
            dtype=torch.bool,
            device=rows.values.device,
        ),
    )
    literal = _concatenate_document_token_sequences(
        (
            PackedTokenDocuments(
                geometry.token_ids,
                geometry.document_token_offsets,
            ),
            PackedTokenDocuments(
                intrinsic.code.token_ids,
                intrinsic.code.document_token_offsets,
            ),
            PackedTokenDocuments(
                realized.code.token_ids,
                realized.code.document_token_offsets,
            ),
        ),
        (0, intrinsic_namespace, realized_namespace),
    )
    intrinsic_residual = (
        intrinsic.reconstructed_values - packet.intrinsic_sparsity.values.detach()
    )
    ownership = packet.cover_ownership
    owned_positions = ownership.edge_owned_field_positions
    document_count = ownership.cover_counts.shape[0]
    owned_documents = torch.repeat_interleave(
        torch.arange(
            document_count,
            dtype=torch.int64,
            device=owned_positions.device,
        ),
        ownership.edge_owned_document_offsets.diff(),
    )
    owned_edge_counts = ownership.edge_owned_document_offsets.diff()
    graph_field_rvq_owned_fit_contribution = (
        _owned_graph_field_rvq_fit_contribution(
            intrinsic.row_fit_numerators,
            owned_positions,
            owned_documents,
            document_count,
            ownership.original_complete_intrinsic_field_fit_denominators,
        )
        + _owned_graph_field_rvq_fit_contribution(
            realized.row_fit_numerators,
            owned_positions,
            owned_documents,
            document_count,
            ownership.original_complete_realized_field_fit_denominators,
        )
    )
    edge_normalization = (
        ownership.cover_counts.to(torch.float32)
        / ownership.original_complete_edge_counts.clamp_min(1).to(
            torch.float32
        )
    )
    intrinsic_loss = _document_sum(
        intrinsic_residual.square().mean(1).index_select(0, owned_positions),
        owned_documents,
        document_count,
    ) * edge_normalization
    realized_targets = (packet.realized_sparsity.values + 1.0) * 0.5
    realized_row_loss = F.binary_cross_entropy_with_logits(
        realized.reconstructed_values,
        realized_targets,
        reduction="none",
    ).mean(1)
    target_present = realized_targets.index_select(0, owned_positions)[:, 0] > 0.5
    decoded_present = realized.reconstructed_values.index_select(
        0,
        owned_positions,
    )[:, 0] > 0
    target_count = _document_sum(
        target_present.to(torch.float32),
        owned_documents,
        document_count,
    )
    decoded_count = _document_sum(
        decoded_present.to(torch.float32),
        owned_documents,
        document_count,
    )
    matched_count = _document_sum(
        (target_present & decoded_present).to(torch.float32),
        owned_documents,
        document_count,
    )
    edge_count = owned_edge_counts.to(torch.float32)
    correct_count = _document_sum(
        target_present.eq(decoded_present).to(torch.float32),
        owned_documents,
        document_count,
    )
    realized_loss = _document_sum(
        realized_row_loss.index_select(0, owned_positions),
        owned_documents,
        document_count,
    ) * edge_normalization
    geometry_weight = (
        ownership.cover_counts.to(torch.float32)
        * ownership.metadata_owned_document_offsets.diff().to(torch.float32)
        / ownership.original_complete_metadata_counts.clamp_min(1).to(
            torch.float32
        )
    ).mean()
    sparsity_metrics = torch.stack(
        (
            intrinsic_loss,
            realized_loss,
            torch.where(
                edge_count > 0,
                correct_count / edge_count.clamp_min(1),
                torch.ones_like(edge_count),
            ),
            torch.where(
                target_count > 0,
                matched_count / target_count.clamp_min(1),
                decoded_count.eq(0).to(torch.float32),
            ),
            torch.where(
                decoded_count > 0,
                matched_count / decoded_count.clamp_min(1),
                target_count.eq(0).to(torch.float32),
            ),
            torch.where(
                edge_count > 0,
                target_count / edge_count.clamp_min(1),
                torch.zeros_like(edge_count),
            ),
            torch.where(
                edge_count > 0,
                decoded_count / edge_count.clamp_min(1),
                torch.zeros_like(edge_count),
            ),
        ),
        dim=1,
    )
    return PackedTaskBasisMetadataTokens(
        token_ids=literal.token_ids,
        document_token_offsets=literal.document_offsets,
        geometry_token_counts=geometry.document_token_offsets.diff(),
        geometry_rvq_fit_contribution=(
            geometry.codebook_fit_loss * geometry_weight
        ),
        graph_field_rvq_owned_fit_contribution=(
            graph_field_rvq_owned_fit_contribution
        ),
        sparsity_metric_columns=sparsity_metrics,
        sparsity_token_counts=sparsity_token_counts,
    )


def prepare_literal_sequence(
    embedding: PackedLiteralPrefixEmbedding,
    literal_token_ids: torch.Tensor,
    literal_document_offsets: torch.Tensor,
    continuous_rows: torch.Tensor,
    continuous_document_offsets: torch.Tensor,
    local_window: int,
) -> PreparedLiteralSequence:
    packed_layout = prepare_packed_literal_prefix_layout(
        literal_document_offsets,
        continuous_document_offsets,
    )
    packed = embedding.forward_prepared(
        literal_token_ids,
        continuous_rows,
        packed_layout,
    )
    document_ids = counted_document_ids(
        packed.document_offsets,
        packed.values.shape[0],
    )
    return PreparedLiteralSequence(
        packed=packed,
        block_mask=build_sparse_packed_local_causal_block_mask(
            document_offsets=packed.document_offsets,
            document_ids=document_ids,
            positions=packed.local_ordinals,
            local_window=local_window,
        ),
    )


def _literal_token_document_prefix(
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    prefix_counts: torch.Tensor,
) -> PackedTokenDocuments:
    documents = counted_document_ids(document_offsets, token_ids.shape[0])
    local_ordinals = (
        torch.arange(token_ids.shape[0], device=token_ids.device)
        - document_offsets.index_select(0, documents)
    )
    retained = local_ordinals < prefix_counts.index_select(0, documents)
    return PackedTokenDocuments(
        token_ids=token_ids[retained],
        document_offsets=torch.cat(
            (prefix_counts.new_zeros(1), prefix_counts.cumsum(0))
        ),
    )


def _prepare_epsilon_ztc_encoding(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
    metadata: PackedTaskBasisMetadataTokens,
    coefficient_embeddings: torch.Tensor,
) -> PreparedEpsilonZTCEncoding:
    """Build the geometry/body-only view shared by shallow A and deep B."""

    rate = packet.rate_observations
    relation = prepare_epsilon_ztc_relation(
        packet,
        metadata.geometry_token_counts,
        rate.observed,
        rate.sampled_log_epsilon,
    )
    sequence = relation.sequence
    geometry_tokens = _literal_token_document_prefix(
        metadata.token_ids,
        metadata.document_token_offsets,
        metadata.geometry_token_counts,
    )
    packed = model.encoder.metadata_embedding.forward_prepared(
        geometry_tokens.token_ids,
        coefficient_embeddings,
        PackedLiteralPrefixLayout(
            document_offsets=sequence.document_offsets,
            local_ordinals=sequence.sequence_positions,
            literal_positions=sequence.geometry_key_positions,
            continuous_positions=sequence.coefficient_key_positions,
        ),
    )
    return PreparedEpsilonZTCEncoding(
        relation=relation,
        packed=packed,
        encoder_block_mask=build_sparse_packed_local_causal_block_mask(
            document_offsets=sequence.document_offsets,
            document_ids=sequence.document_ids,
            positions=sequence.sequence_positions,
            local_window=model.encoder.backbone.config.context_length,
        ),
        estimator_block_mask=build_epsilon_ztc_cross_attention_mask(
            sequence,
            context_length=(
                model.config.epsilon_ztc_estimator.context_length
            ),
            query_block_size=(
                model.config.epsilon_ztc_estimator.query_block_size
            ),
            key_block_size=(
                model.config.epsilon_ztc_estimator.key_block_size
            ),
        ),
    )


def prepare_task_basis_encoding(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> PreparedTaskBasisEncoding:
    metadata = encode_task_basis_metadata(model, packet)
    decoded = decode_task_basis_metadata(
        model,
        metadata.token_ids,
        metadata.document_token_offsets,
        packet.content_layout,
        packet.complete_layout,
    )
    aligned = align_basis_rows(packet.rows, decoded.layout)
    coefficient_embeddings = embed_task_basis_rows(
        model,
        aligned.values,
        decoded.layout,
    )
    literal = prepare_literal_sequence(
        model.encoder.metadata_embedding,
        metadata.token_ids,
        metadata.document_token_offsets,
        coefficient_embeddings,
        aligned.document_offsets,
        model.encoder.backbone.config.context_length,
    )
    return PreparedTaskBasisEncoding(
        metadata_tokens=metadata,
        packed=literal.packed,
        content_document_offsets=aligned.document_offsets,
        content_layout=decoded.layout,
        complete_layout=packet.complete_layout,
        block_mask=literal.block_mask,
        epsilon_ztc=_prepare_epsilon_ztc_encoding(
            model,
            packet,
            metadata,
            coefficient_embeddings,
        ),
    )


def encode_task_basis_prepared(
    encoder: TaskBasisEncoder,
    prepared: PreparedTaskBasisEncoding,
    workspace: PackedCausalTransformerWorkspace,
    epsilon_ztc_workspace: PackedCausalTransformerWorkspace,
) -> TaskBasisEncoderOutput:
    estimator = prepared.epsilon_ztc
    shallow = encoder.epsilon_ztc_shallow(
        estimator.packed.values,
        estimator.relation.sequence,
        estimator.estimator_block_mask,
    )
    hidden = encoder.backbone(
        prepared.packed.values,
        prepared.packed.local_ordinals,
        prepared.block_mask,
        prepared.packed.document_offsets[-1].to(torch.int32),
        workspace,
    )
    censored_hidden = encoder.backbone(
        estimator.packed.values,
        estimator.packed.local_ordinals,
        estimator.encoder_block_mask,
        estimator.packed.document_offsets[-1].to(torch.int32),
        epsilon_ztc_workspace,
    )
    deep = encoder.epsilon_ztc_deep(
        censored_hidden,
        estimator.relation.sequence,
        estimator.estimator_block_mask,
    )
    content_states = hidden.index_select(0, prepared.packed.continuous_positions)
    return TaskBasisEncoderOutput(
        encoding=TaskBasisEncoding(
            metadata_token_ids=prepared.metadata_tokens.token_ids,
            metadata_document_offsets=(
                prepared.metadata_tokens.document_token_offsets
            ),
            content_latents=encoder.latent_projection(content_states),
            content_layout=prepared.content_layout,
            complete_layout=prepared.complete_layout,
        ),
        metadata_tokens=prepared.metadata_tokens,
        states=hidden,
        block_mask=prepared.block_mask,
        epsilon_ztc=EpsilonZTCEstimatorPair(
            shallow=shallow,
            deep=deep,
            training=epsilon_ztc_training_relation(
                shallow,
                deep,
                estimator.relation,
                hidden_dim=encoder.config.hidden_dim,
                encoder_layer_count=(
                    encoder.config.encoder_backbone.num_layers
                ),
                encoder_context_length=(
                    encoder.config.encoder_backbone.context_length
                ),
                encoder_ffn_projection_flops_per_row=(
                    _ffn_projection_flops_per_row(encoder)
                ),
                estimator_context_length=(
                    encoder.config.epsilon_ztc_estimator.context_length
                ),
            ),
        ),
    )


def prepare_task_basis_decoding(
    model: "TaskBasisSpectralTokenizer",
    encoding: TaskBasisEncoding,
) -> PreparedTaskBasisDecoding:
    decoder = model.decoder
    decoded = decode_task_basis_metadata(
        model,
        encoding.metadata_token_ids,
        encoding.metadata_document_offsets,
        encoding.content_layout,
        encoding.complete_layout,
    )
    joined = join_basis_layout_values(
        encoding.content_latents,
        encoding.content_layout,
        decoded.complete_layout,
    )
    context_positions = joined.unmatched_source_positions
    context_latents = encoding.content_latents.index_select(
        0,
        context_positions,
    )
    context_documents = encoding.content_layout.document_ids.index_select(
        0,
        context_positions,
    )
    document_count = decoded.complete_layout.document_offsets.shape[0] - 1
    context_counts = torch.bincount(
        context_documents,
        minlength=document_count,
    )
    target_counts = decoded.complete_layout.document_offsets.diff()
    continuous_counts = context_counts + target_counts
    continuous_offsets = torch.cat(
        (continuous_counts.new_zeros(1), continuous_counts.cumsum(0))
    )
    continuous_latents = encoding.content_latents.new_empty(
        continuous_offsets[-1],
        encoding.content_latents.shape[1],
    )
    context_local_ordinals = (
        torch.arange(
            context_positions.shape[0],
            dtype=torch.int64,
            device=context_positions.device,
        )
        - torch.cat(
            (context_counts.new_zeros(1), context_counts.cumsum(0))
        ).index_select(0, context_documents)
    )
    context_destinations = (
        continuous_offsets.index_select(0, context_documents)
        + context_local_ordinals
    )
    continuous_latents.index_copy_(
        0,
        context_destinations,
        context_latents,
    )
    target_documents = decoded.complete_layout.document_ids
    target_local_ordinals = (
        torch.arange(
            joined.target_values.shape[0],
            dtype=torch.int64,
            device=joined.target_values.device,
        )
        - decoded.complete_layout.document_offsets.index_select(
            0,
            target_documents,
        )
    )
    target_continuous_positions = (
        continuous_offsets.index_select(0, target_documents)
        + context_counts.index_select(0, target_documents)
        + target_local_ordinals
    )
    continuous_latents.index_copy_(
        0,
        target_continuous_positions,
        joined.target_values,
    )
    literal = prepare_literal_sequence(
        decoder.metadata_embedding,
        encoding.metadata_token_ids,
        encoding.metadata_document_offsets,
        decoder.latent_embedding(continuous_latents),
        continuous_offsets,
        decoder.backbone.config.context_length,
    )
    return PreparedTaskBasisDecoding(
        metadata=decoded,
        layout=decoded.complete_layout,
        packed=literal.packed,
        target_continuous_positions=target_continuous_positions,
        block_mask=literal.block_mask,
    )


def decode_task_basis_prepared(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisDecoding,
    workspace: PackedCausalTransformerWorkspace,
) -> TaskBasisDecoding:
    decoder = model.decoder
    hidden = decoder.backbone(
        prepared.packed.values,
        prepared.packed.local_ordinals,
        prepared.block_mask,
        prepared.packed.document_offsets[-1].to(torch.int32),
        workspace,
    )
    layout = prepared.layout
    normalized = _unembed_normalized_task_basis_rows(
        model,
        hidden.index_select(
            0,
            prepared.packed.continuous_positions.index_select(
                0,
                prepared.target_continuous_positions,
            ),
        ),
        layout,
    )
    all_lane_positions = torch.arange(
        normalized.shape[1],
        device=normalized.device,
    )
    source_lane_positions = all_lane_positions[
        all_lane_positions
        < torch.cat(
            (layout.valid_counts, layout.valid_counts.new_zeros(1))
        ).max()
    ]
    normalized_values = _select_task_basis_scalar_lanes(
        normalized,
        layout.valid_counts,
        source_lane_positions,
    )
    population_sigmas = coefficient_population_sigmas(
        layout.population_sigma,
        layout.population_sigma_positions,
        normalized_values,
    )
    normalized_rows = _task_basis_rows_with_values(layout, normalized_values)
    return TaskBasisDecoding(
        normalized_rows=normalized_rows,
        rows=normalized_rows._replace(
            values=restore_coefficient_values(
                normalized_values,
                population_sigmas,
            )
        ),
        metadata=prepared.metadata,
        states=hidden,
        block_mask=prepared.block_mask,
    )


def allocate_task_basis_workspace(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    device: torch.device | str,
) -> TaskBasisExecutionWorkspace:
    encoder_row_capacity = prepared.packed.values.shape[0]
    epsilon_ztc_encoder_row_capacity = (
        prepared.epsilon_ztc.packed.values.shape[0]
    )
    decoder_row_capacity = (
        prepared.metadata_tokens.token_ids.shape[0]
        + prepared.content_layout.addresses.shape[0]
        + prepared.complete_layout.addresses.shape[0]
    )
    return TaskBasisExecutionWorkspace(
        encoder=model.encoder.backbone.allocate_execution_workspace(
            row_capacity=encoder_row_capacity,
            device=device,
        ),
        epsilon_ztc_encoder=(
            model.encoder.backbone.allocate_execution_workspace(
                row_capacity=epsilon_ztc_encoder_row_capacity,
                device=device,
            )
        ),
        decoder=model.decoder.backbone.allocate_execution_workspace(
            row_capacity=decoder_row_capacity,
            device=device,
        ),
    )


def execute_task_basis_autoencoding(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    workspace: TaskBasisExecutionWorkspace,
) -> TaskBasisAutoencoding:
    encoded = encode_task_basis_prepared(
        model.encoder,
        prepared,
        workspace.encoder,
        workspace.epsilon_ztc_encoder,
    )
    decoding = prepare_task_basis_decoding(model, encoded.encoding)
    return TaskBasisAutoencoding(
        encoder=encoded,
        decoder=decode_task_basis_prepared(
            model,
            decoding,
            workspace.decoder,
        ),
    )


def autoencode_task_basis(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> TaskBasisAutoencoding:
    prepared = prepare_task_basis_encoding(model, packet)
    device = packet.rows.values.device
    required_encoder_capacity = prepared.packed.values.shape[0]
    required_epsilon_ztc_encoder_capacity = (
        prepared.epsilon_ztc.packed.values.shape[0]
    )
    required_decoder_capacity = (
        prepared.metadata_tokens.token_ids.shape[0]
        + prepared.content_layout.addresses.shape[0]
        + prepared.complete_layout.addresses.shape[0]
    )
    cached = model._workspace_by_device.get(device)
    match cached:
        case None:
            workspace = allocate_task_basis_workspace(model, prepared, device)
            model._workspace_by_device[device] = (
                required_encoder_capacity,
                required_epsilon_ztc_encoder_capacity,
                required_decoder_capacity,
                workspace,
            )
        case (
            cached_encoder_capacity,
            cached_epsilon_ztc_encoder_capacity,
            cached_decoder_capacity,
            cached_workspace,
        ):
            match (
                required_encoder_capacity > cached_encoder_capacity,
                required_epsilon_ztc_encoder_capacity
                > cached_epsilon_ztc_encoder_capacity,
                required_decoder_capacity > cached_decoder_capacity,
            ):
                case (False, False, False):
                    workspace = cached_workspace
                case _:
                    workspace = allocate_task_basis_workspace(
                        model,
                        prepared,
                        device,
                    )
                    model._workspace_by_device[device] = (
                        required_encoder_capacity,
                        required_epsilon_ztc_encoder_capacity,
                        required_decoder_capacity,
                        workspace,
                    )
    return execute_task_basis_autoencoding(model, prepared, workspace)


__all__ = [
    "PackedTokenDocuments",
    "PreparedLiteralSequence",
    "TaskBasisAutoencoding",
    "TaskBasisExecutionWorkspace",
    "allocate_task_basis_workspace",
    "autoencode_task_basis",
    "autoembed_normalized_task_basis_rows",
    "autoembed_task_basis_rows",
    "decode_task_basis_metadata",
    "decode_task_basis_prepared",
    "embed_task_basis_rows",
    "encode_task_basis_metadata",
    "encode_task_basis_prepared",
    "execute_task_basis_autoencoding",
    "prepare_literal_sequence",
    "prepare_task_basis_decoding",
    "prepare_task_basis_encoding",
    "production_autoembedding_evidence",
    "task_basis_decoded_geometry_metric_columns",
]
