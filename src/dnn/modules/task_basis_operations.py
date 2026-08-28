"""Named tensor transformations for the literal task-basis autoencoder."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from src.data import basis_geometry as basis_geometry_schema
from src.data.basis_rows import (
    COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
    PackedBasisLayout,
    PackedBasisRows,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
    align_basis_rows,
    basis_graph_field_document_relation,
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
from src.data.task_basis_document_execution import (
    task_basis_document_continuation_schedule,
    task_basis_document_continuation_span,
)

from .counted_document_ids import counted_document_ids
from .packed_causal_transformer import (
    PackedCausalRecomputeSpan,
    PackedCausalTransformerWorkspace,
    accumulate_packed_causal_transformer_expert_load_counts_,
    continue_packed_causal_transformer,
    packed_causal_recompute_span,
    reset_packed_causal_transformer_expert_load_counts_,
    update_packed_causal_transformer_router_bias_,
)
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
from .task_basis_decoder import (
    TaskBasisDecoderSpanOutput,
    TaskBasisDocumentDecoding,
)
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

        from .packed_causal_transformer import PackedCausalTransformer
        from .task_basis_encoder import TaskBasisEncoder
        from .task_basis_tokenizer import TaskBasisSpectralTokenizer
    case False:
        pass


class PackedTokenDocuments(NamedTuple):
    token_ids: torch.Tensor
    document_offsets: torch.Tensor


class TaskBasisExecutionWorkspace(NamedTuple):
    encoder: PackedCausalTransformerWorkspace
    epsilon_ztc_encoder: PackedCausalTransformerWorkspace
    decoder: PackedCausalTransformerWorkspace


class TaskBasisOptimizerRouterLoadCounts(NamedTuple):
    """Per-layer routed loads owned by one optimizer update."""

    encoder: tuple[torch.Tensor, ...]
    decoder: tuple[torch.Tensor, ...]


class TaskBasisDocumentEncodingOutput(NamedTuple):
    """One encoded document and exact physical backbone receipts."""

    encoder: TaskBasisEncoderOutput
    encoder_physical_row_counts: tuple[int, ...]
    epsilon_ztc_encoder_physical_row_counts: tuple[int, ...]


class _CapacityOwnedTransformerWorkspace(NamedTuple):
    row_capacity: int
    workspace: PackedCausalTransformerWorkspace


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
    """Apply explicit row ``c_in`` and shared graph-stage projection scatter."""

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


def _graph_field_rvq_fit_contribution(
    row_fit_numerators: torch.Tensor,
    field,
) -> torch.Tensor:
    """Reduce one complete graph-field RVQ objective by document."""

    documents, offsets = basis_graph_field_document_relation(field)
    document_count = offsets.shape[0] - 1
    source = field.values.detach().to(torch.float32)
    numerators = _document_sum(
        row_fit_numerators,
        documents,
        document_count,
    )
    square_sums = _document_sum(
        source.square().sum(1),
        documents,
        document_count,
    )
    scalar_counts = offsets.diff().to(torch.float32) * source.shape[1]
    denominators = torch.maximum(square_sums, scalar_counts).clamp_min(1.0)
    return (numerators / denominators).sum()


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
    edge_documents, edge_document_offsets = basis_graph_field_document_relation(
        packet.intrinsic_sparsity
    )
    document_count = edge_document_offsets.shape[0] - 1
    edge_counts = edge_document_offsets.diff()
    graph_field_rvq_fit_contribution = (
        _graph_field_rvq_fit_contribution(
            intrinsic.row_fit_numerators,
            packet.intrinsic_sparsity,
        )
        + _graph_field_rvq_fit_contribution(
            realized.row_fit_numerators,
            packet.realized_sparsity,
        )
    )
    edge_normalization = (
        edge_counts.clamp_min(1).to(torch.float32).reciprocal()
    )
    intrinsic_loss = _document_sum(
        intrinsic_residual.square().mean(1),
        edge_documents,
        document_count,
    ) * edge_normalization
    realized_targets = (packet.realized_sparsity.values + 1.0) * 0.5
    realized_row_loss = F.binary_cross_entropy_with_logits(
        realized.reconstructed_values,
        realized_targets,
        reduction="none",
    ).mean(1)
    target_present = realized_targets[:, 0] > 0.5
    decoded_present = realized.reconstructed_values[:, 0] > 0
    target_count = _document_sum(
        target_present.to(torch.float32),
        edge_documents,
        document_count,
    )
    decoded_count = _document_sum(
        decoded_present.to(torch.float32),
        edge_documents,
        document_count,
    )
    matched_count = _document_sum(
        (target_present & decoded_present).to(torch.float32),
        edge_documents,
        document_count,
    )
    edge_count = edge_counts.to(torch.float32)
    correct_count = _document_sum(
        target_present.eq(decoded_present).to(torch.float32),
        edge_documents,
        document_count,
    )
    realized_loss = _document_sum(
        realized_row_loss,
        edge_documents,
        document_count,
    ) * edge_normalization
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
        geometry_rvq_fit_contribution=geometry.codebook_fit_loss,
        graph_field_rvq_fit_contribution=(
            graph_field_rvq_fit_contribution
        ),
        sparsity_metric_columns=sparsity_metrics,
        sparsity_token_counts=sparsity_token_counts,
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


def prepare_task_basis_document_encoding(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> PreparedTaskBasisEncoding:
    """Prepare one selected document and its literal header exactly once."""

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
    literal_layout = prepare_packed_literal_prefix_layout(
        metadata.document_token_offsets,
        aligned.document_offsets,
    )
    packed = model.encoder.metadata_embedding.forward_prepared(
        metadata.token_ids,
        coefficient_embeddings,
        literal_layout,
    )
    return PreparedTaskBasisEncoding(
        metadata_tokens=metadata,
        decoded_metadata=decoded,
        packed=packed,
        content_document_offsets=aligned.document_offsets,
        content_layout=decoded.layout,
        complete_layout=packet.complete_layout,
        epsilon_ztc=_prepare_epsilon_ztc_encoding(
            model,
            packet,
            metadata,
            coefficient_embeddings,
        ),
    )


class _ExactCausalDocumentStream(NamedTuple):
    owned_hidden_rows: torch.Tensor
    physical_row_counts: tuple[int, ...]


def _execute_exact_causal_document_stream(
    backbone: "PackedCausalTransformer",
    raw_rows: torch.Tensor,
    logical_positions: torch.Tensor,
    *,
    header_row_count: int,
    body_row_count: int,
    physical_row_capacity: int,
    workspace: PackedCausalTransformerWorkspace,
) -> _ExactCausalDocumentStream:
    """Execute disjoint outputs of one absolute logical sequence exactly."""

    schedule = task_basis_document_continuation_schedule(
        logical_positions,
        header_token_count=header_row_count,
        body_row_count=body_row_count,
        physical_row_capacity=physical_row_capacity,
        layer_count=backbone.config.num_layers,
        local_window=backbone.config.context_length,
    )
    owned_outputs = []
    physical_row_counts = []
    span_count = schedule.owned_body_starts.shape[0]
    for span_ordinal in range(span_count):
        document_span = task_basis_document_continuation_span(
            logical_positions,
            schedule,
            span_ordinal,
        )
        recompute_span = packed_causal_recompute_span(
            document_span.available_logical_positions,
            document_span.owned_logical_positions,
            layer_count=backbone.config.num_layers,
            local_window=backbone.config.context_length,
        )
        owned_outputs.append(
            continue_packed_causal_transformer(
                backbone,
                raw_rows.index_select(
                    0,
                    torch.searchsorted(
                        logical_positions,
                        recompute_span.input_logical_positions,
                    ),
                ),
                recompute_span,
                workspace,
            )
        )
        physical_row_counts.append(
            recompute_span.input_logical_positions.shape[0]
        )
    match tuple(owned_outputs):
        case ():
            hidden = raw_rows.new_empty((0, raw_rows.shape[1]))
        case outputs:
            hidden = torch.cat(outputs)
    return _ExactCausalDocumentStream(
        owned_hidden_rows=hidden,
        physical_row_counts=tuple(physical_row_counts),
    )


def execute_task_basis_document_encoding(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    workspace: PackedCausalTransformerWorkspace,
    epsilon_ztc_workspace: PackedCausalTransformerWorkspace,
    *,
    physical_row_capacity: int,
) -> TaskBasisDocumentEncodingOutput:
    """Run both selected streams as exact bounded causal continuations."""

    encoder = model.encoder
    estimator = prepared.epsilon_ztc
    shallow = encoder.epsilon_ztc_shallow(
        estimator.packed.values,
        estimator.relation.sequence,
        estimator.estimator_block_mask,
    )
    encoder_stream = _execute_exact_causal_document_stream(
        encoder.backbone,
        prepared.packed.values,
        prepared.packed.local_ordinals,
        header_row_count=int(
            prepared.metadata_tokens.document_token_offsets.diff()[0]
            .detach()
            .to("cpu")
        ),
        body_row_count=prepared.content_layout.addresses.shape[0],
        physical_row_capacity=physical_row_capacity,
        workspace=workspace,
    )
    epsilon_ztc_stream = _execute_exact_causal_document_stream(
        encoder.backbone,
        estimator.packed.values,
        estimator.packed.local_ordinals,
        header_row_count=0,
        body_row_count=estimator.packed.values.shape[0],
        physical_row_capacity=physical_row_capacity,
        workspace=epsilon_ztc_workspace,
    )
    censored_hidden = epsilon_ztc_stream.owned_hidden_rows
    deep = encoder.epsilon_ztc_deep(
        censored_hidden,
        estimator.relation.sequence,
        estimator.estimator_block_mask,
    )
    encoder_output = TaskBasisEncoderOutput(
        encoding=TaskBasisEncoding(
            metadata_token_ids=prepared.metadata_tokens.token_ids,
            metadata_document_offsets=(
                prepared.metadata_tokens.document_token_offsets
            ),
            content_latents=encoder.latent_projection(
                encoder_stream.owned_hidden_rows
            ),
            content_layout=prepared.content_layout,
            complete_layout=prepared.complete_layout,
        ),
        metadata_tokens=prepared.metadata_tokens,
        decoded_metadata=prepared.decoded_metadata,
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
    return TaskBasisDocumentEncodingOutput(
        encoder=encoder_output,
        encoder_physical_row_counts=(
            encoder_stream.physical_row_counts
        ),
        epsilon_ztc_encoder_physical_row_counts=(
            epsilon_ztc_stream.physical_row_counts
        ),
    )


def prepare_task_basis_document_decoding(
    encoder_output: TaskBasisEncoderOutput,
) -> TaskBasisDocumentDecoding:
    """Reuse the once-decoded header and retain a bounded decoder relation."""

    encoding = encoder_output.encoding
    decoded = encoder_output.decoded_metadata
    selected_order = torch.argsort(
        encoding.content_layout.complete_row_positions
    )
    return TaskBasisDocumentDecoding(
        metadata=decoded,
        complete_layout=decoded.complete_layout,
        header_token_ids=encoding.metadata_token_ids,
        header_document_offsets=encoding.metadata_document_offsets,
        selected_content_latents=encoding.content_latents.index_select(
            0,
            selected_order,
        ),
        selected_content_layout=_select_task_basis_layout_positions(
            encoding.content_layout,
            selected_order,
        ),
    )


def _selected_latents_for_decoder_body_rows(
    selected_latents: torch.Tensor,
    selected_layout: PackedBasisLayout,
    complete_layout: PackedBasisLayout,
    body_ordinals: torch.Tensor,
) -> torch.Tensor:
    """Scatter selected latents into one bounded complete-body relation."""

    target_identities = complete_layout.complete_row_positions.index_select(
        0,
        body_ordinals,
    )
    selected_identities = selected_layout.complete_row_positions
    insertion = torch.searchsorted(selected_identities, target_identities)
    searchable = torch.cat(
        (
            selected_identities,
            selected_identities.new_full((1,), -1),
        )
    )
    matched = searchable.index_select(
        0,
        insertion.clamp_max(selected_identities.shape[0]),
    ).eq(target_identities)
    matched_body_positions = torch.nonzero(matched).flatten()
    selected_positions = insertion.index_select(0, matched_body_positions)
    body_latents = selected_latents.new_zeros(
        body_ordinals.shape[0],
        selected_latents.shape[1],
    )
    body_latents.index_copy_(
        0,
        matched_body_positions,
        selected_latents.index_select(0, selected_positions),
    )
    return body_latents


def materialize_task_basis_decoder_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: TaskBasisDocumentDecoding,
    span: PackedCausalRecomputeSpan,
) -> torch.Tensor:
    """Materialize bounded raw H rows in one absolute decoder position space."""

    match prepared, span:
        case (
            TaskBasisDocumentDecoding(
                metadata=_,
                complete_layout=complete_layout,
                header_token_ids=header_token_ids,
                header_document_offsets=header_document_offsets,
                selected_content_latents=selected_content_latents,
                selected_content_layout=selected_content_layout,
            ),
            PackedCausalRecomputeSpan(
                input_logical_positions=input_logical_positions,
                owned_physical_positions=_,
            ),
        ):
            decoder = model.decoder
            header_first = header_document_offsets[0]
            header_count = header_document_offsets.diff()[0]
            header_physical_positions = torch.nonzero(
                input_logical_positions < header_count
            ).flatten()
            body_physical_positions = torch.nonzero(
                input_logical_positions >= header_count
            ).flatten()
            header_positions = input_logical_positions.index_select(
                0,
                header_physical_positions,
            )
            body_ordinals = (
                input_logical_positions.index_select(
                    0,
                    body_physical_positions,
                )
                - header_count
            )
            header_rows = decoder.metadata_embedding.embedding(
                header_token_ids.index_select(
                    0,
                    header_first + header_positions,
                )
            )
            body_latents = _selected_latents_for_decoder_body_rows(
                selected_content_latents,
                selected_content_layout,
                complete_layout,
                body_ordinals,
            )
            body_rows = decoder.latent_embedding(body_latents)
            raw_rows = decoder.metadata_embedding.embedding.weight.new_empty(
                input_logical_positions.shape[0],
                decoder.backbone.config.hidden_dim,
            )
            raw_rows.index_copy_(
                0,
                header_physical_positions,
                header_rows.to(raw_rows.dtype),
            )
            raw_rows.index_copy_(
                0,
                body_physical_positions,
                body_rows.to(raw_rows.dtype),
            )
            return raw_rows


def _select_task_basis_layout_positions(
    layout: PackedBasisLayout,
    row_positions: torch.Tensor,
) -> PackedBasisLayout:
    """Select newly owned rows without changing complete-row identity."""

    document_ids = layout.document_ids.index_select(0, row_positions)
    document_counts = torch.bincount(
        document_ids,
        minlength=layout.document_offsets.shape[0] - 1,
    )
    document_offsets = torch.cat(
        (document_counts.new_zeros(1), document_counts.cumsum(0))
    )
    return PackedBasisLayout(
        addresses=layout.addresses.index_select(0, row_positions),
        root_span_positions=layout.root_span_positions.index_select(
            0,
            row_positions,
        ),
        refinement_stages=layout.refinement_stages.index_select(
            0,
            row_positions,
        ),
        refinement_node_positions=(
            layout.refinement_node_positions.index_select(0, row_positions)
        ),
        complete_row_positions=layout.complete_row_positions.index_select(
            0,
            row_positions,
        ),
        valid_counts=layout.valid_counts.index_select(0, row_positions),
        document_ids=document_ids,
        document_offsets=document_offsets,
        projection_family_ids=layout.projection_family_ids.index_select(
            0,
            row_positions,
        ),
        population_sigma_positions=(
            layout.population_sigma_positions.index_select(0, row_positions)
        ),
        population_sigma=layout.population_sigma,
    )


def decode_task_basis_document_span(
    model: "TaskBasisSpectralTokenizer",
    prepared: TaskBasisDocumentDecoding,
    span: PackedCausalRecomputeSpan,
    workspace: PackedCausalTransformerWorkspace,
) -> TaskBasisDecoderSpanOutput:
    """Continue one decoder stream and restore only newly owned body rows."""

    match prepared, span:
        case (
            TaskBasisDocumentDecoding(
                metadata=_,
                complete_layout=complete_layout,
                header_token_ids=_,
                header_document_offsets=header_document_offsets,
                selected_content_latents=_,
                selected_content_layout=_,
            ),
            PackedCausalRecomputeSpan(
                input_logical_positions=input_logical_positions,
                owned_physical_positions=owned_physical_positions,
            ),
        ):
            raw_rows = materialize_task_basis_decoder_span(
                model,
                prepared,
                span,
            )
            owned_hidden = continue_packed_causal_transformer(
                model.decoder.backbone,
                raw_rows,
                span,
                workspace,
            )
            header_count = header_document_offsets.diff()[0]
            owned_logical_positions = input_logical_positions.index_select(
                0,
                owned_physical_positions,
            )
            owned_body_positions = torch.nonzero(
                owned_logical_positions >= header_count
            ).flatten()
            owned_body_ordinals = (
                owned_logical_positions.index_select(
                    0,
                    owned_body_positions,
                )
                - header_count
            )
            owned_hidden_rows = owned_hidden.index_select(
                0,
                owned_body_positions,
            )
            owned_layout = _select_task_basis_layout_positions(
                complete_layout,
                owned_body_ordinals,
            )
            normalized = _unembed_normalized_task_basis_rows(
                model,
                owned_hidden_rows,
                owned_layout,
            )
            lane_positions = torch.arange(
                normalized.shape[1],
                device=normalized.device,
            )
            source_lane_positions = lane_positions[
                lane_positions
                < complete_layout.valid_counts.max()
            ]
            normalized_values = _select_task_basis_scalar_lanes(
                normalized,
                owned_layout.valid_counts,
                source_lane_positions,
            )
            population_sigmas = coefficient_population_sigmas(
                owned_layout.population_sigma,
                owned_layout.population_sigma_positions,
                normalized_values,
            )
            normalized_rows = _task_basis_rows_with_values(
                owned_layout,
                normalized_values,
            )
            return TaskBasisDecoderSpanOutput(
                normalized_rows=normalized_rows,
                rows=normalized_rows._replace(
                    values=restore_coefficient_values(
                        normalized_values,
                        population_sigmas,
                    )
                ),
                owned_hidden_rows=owned_hidden_rows,
            )


def _capacity_owned_transformer_workspace(
    cache_by_device: dict[
        torch.device | str,
        _CapacityOwnedTransformerWorkspace,
    ],
    backbone: "PackedCausalTransformer",
    device: torch.device | str,
    required_row_capacity: int,
) -> PackedCausalTransformerWorkspace:
    """Replace only one exhausted route-storage product before reallocating."""

    cached = cache_by_device.pop(device, None)
    match cached:
        case None:
            pass
        case _CapacityOwnedTransformerWorkspace(
            row_capacity=cached_row_capacity,
            workspace=cached_workspace,
        ):
            match required_row_capacity <= cached_row_capacity:
                case True:
                    cache_by_device[device] = cached
                    return cached_workspace
                case False:
                    del cached_workspace
                    del cached
    workspace = backbone.allocate_execution_workspace(
        row_capacity=required_row_capacity,
        device=device,
    )
    cache_by_device[device] = _CapacityOwnedTransformerWorkspace(
        row_capacity=required_row_capacity,
        workspace=workspace,
    )
    return workspace


def task_basis_document_execution_workspace(
    model: "TaskBasisSpectralTokenizer",
    prepared: PreparedTaskBasisEncoding,
    *,
    physical_row_capacity: int,
) -> TaskBasisExecutionWorkspace:
    """Own independent carriers for one header-once document execution."""

    device = prepared.packed.values.device
    return TaskBasisExecutionWorkspace(
        encoder=_capacity_owned_transformer_workspace(
            model._encoder_workspace_by_device,
            model.encoder.backbone,
            device,
            physical_row_capacity,
        ),
        epsilon_ztc_encoder=_capacity_owned_transformer_workspace(
            model._epsilon_ztc_encoder_workspace_by_device,
            model.encoder.backbone,
            device,
            physical_row_capacity,
        ),
        decoder=_capacity_owned_transformer_workspace(
            model._decoder_workspace_by_device,
            model.decoder.backbone,
            device,
            physical_row_capacity,
        ),
    )


def allocate_task_basis_optimizer_router_load_counts(
    model: "TaskBasisSpectralTokenizer",
    device: torch.device | str,
) -> TaskBasisOptimizerRouterLoadCounts:
    """Allocate one exact load-count population for an optimizer update."""

    return TaskBasisOptimizerRouterLoadCounts(
        encoder=model.encoder.backbone.allocate_expert_load_counts(
            device=device,
        ),
        decoder=model.decoder.backbone.allocate_expert_load_counts(
            device=device,
        ),
    )


def reset_task_basis_execution_router_load_counts_(
    workspace: TaskBasisExecutionWorkspace,
) -> None:
    """Clear reused physical carriers before one ragged document."""

    reset_packed_causal_transformer_expert_load_counts_(workspace.encoder)
    reset_packed_causal_transformer_expert_load_counts_(
        workspace.epsilon_ztc_encoder
    )
    reset_packed_causal_transformer_expert_load_counts_(workspace.decoder)


def accumulate_task_basis_optimizer_router_load_counts_(
    optimizer_load_counts: TaskBasisOptimizerRouterLoadCounts,
    workspace: TaskBasisExecutionWorkspace,
) -> None:
    """Fold every physical stream call from one document into its update."""

    accumulate_packed_causal_transformer_expert_load_counts_(
        optimizer_load_counts.encoder,
        workspace.encoder,
    )
    accumulate_packed_causal_transformer_expert_load_counts_(
        optimizer_load_counts.encoder,
        workspace.epsilon_ztc_encoder,
    )
    accumulate_packed_causal_transformer_expert_load_counts_(
        optimizer_load_counts.decoder,
        workspace.decoder,
    )


def update_task_basis_router_bias_(
    model: "TaskBasisSpectralTokenizer",
    optimizer_load_counts: TaskBasisOptimizerRouterLoadCounts,
) -> None:
    """Nudge every router once from its complete optimizer-step population."""

    update_packed_causal_transformer_router_bias_(
        model.encoder.backbone,
        optimizer_load_counts.encoder,
    )
    update_packed_causal_transformer_router_bias_(
        model.decoder.backbone,
        optimizer_load_counts.decoder,
    )


__all__ = [
    "PackedTokenDocuments",
    "TaskBasisExecutionWorkspace",
    "TaskBasisDocumentEncodingOutput",
    "TaskBasisOptimizerRouterLoadCounts",
    "accumulate_task_basis_optimizer_router_load_counts_",
    "allocate_task_basis_optimizer_router_load_counts",
    "autoembed_normalized_task_basis_rows",
    "autoembed_task_basis_rows",
    "decode_task_basis_document_span",
    "decode_task_basis_metadata",
    "embed_task_basis_rows",
    "encode_task_basis_metadata",
    "execute_task_basis_document_encoding",
    "materialize_task_basis_decoder_span",
    "prepare_task_basis_document_decoding",
    "prepare_task_basis_document_encoding",
    "production_autoembedding_evidence",
    "reset_task_basis_execution_router_load_counts_",
    "task_basis_document_execution_workspace",
    "task_basis_decoded_geometry_metric_columns",
    "update_task_basis_router_bias_",
]
