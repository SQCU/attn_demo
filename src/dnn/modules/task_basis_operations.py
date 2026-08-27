"""Named tensor transformations for the literal task-basis autoencoder."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows
from torch.nn.attention.flex_attention import BlockMask

from src.data import basis_geometry as basis_geometry_schema
from src.data.basis_rows import (
    PackedBasisLayout,
    PackedBasisRows,
    align_basis_rows,
    basis_graph_field_document_relation,
)
from src.data.model_tensor_packets import (
    BasisEncoderTensorPacket,
    explicit_basis_layout,
)

from .counted_document_ids import counted_document_ids
from .packed_causal_transformer import PackedCausalTransformerWorkspace
from .packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingResult,
    prepare_packed_literal_prefix_layout,
)
from .sparse_packed_attention import build_sparse_packed_local_causal_block_mask
from .task_basis_decoder import PreparedTaskBasisDecoding, TaskBasisDecoding
from .task_basis_encoder import (
    PreparedTaskBasisEncoding,
    TaskBasisEncoderOutput,
    TaskBasisEncoding,
)
from .task_basis_graph_field_rvq import GraphFieldRVQCode
from .task_basis_metadata_types import (
    DecodedTaskBasisMetadata,
    PackedTaskBasisMetadataTokens,
)

if TYPE_CHECKING:
    from de_fault_transformer.factorized_projection import ConfiguredProjection

    from .task_basis_encoder import TaskBasisEncoder
    from .task_basis_tokenizer import TaskBasisSpectralTokenizer


class PackedTokenDocuments(NamedTuple):
    token_ids: torch.Tensor
    document_offsets: torch.Tensor


class PreparedLiteralSequence(NamedTuple):
    packed: PackedLiteralPrefixEmbeddingResult
    block_mask: BlockMask


class TaskBasisExecutionWorkspace(NamedTuple):
    encoder: PackedCausalTransformerWorkspace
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


def _project_refinement_rows(
    values: torch.Tensor,
    refinement_stages: torch.Tensor,
    coarsest_projection: "ConfiguredProjection",
    refined_projection: "ConfiguredProjection",
) -> torch.Tensor:
    row_positions = torch.arange(
        values.shape[0],
        dtype=torch.int64,
        device=values.device,
    )
    coarsest_positions = row_positions[refinement_stages == 0]
    refined_positions = row_positions[refinement_stages != 0]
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
    refinement_stages: torch.Tensor,
    valid_counts: torch.Tensor,
) -> torch.Tensor:
    coarsest_projection = model.encoder.coarsest_basis_row_embedding
    lane_positions = torch.arange(values.shape[1], device=values.device)
    live = lane_positions[None, :] < valid_counts[:, None]
    padded = F.pad(
        torch.where(live, values, torch.zeros_like(values)).to(
            dtype=coarsest_projection.weight.dtype
        ),
        (0, model.config.hidden_dim - values.shape[1]),
    )
    return _project_refinement_rows(
        padded,
        refinement_stages,
        coarsest_projection,
        model.encoder.refined_basis_row_embedding,
    )


def _unembed_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    hidden: torch.Tensor,
    refinement_stages: torch.Tensor,
) -> torch.Tensor:
    coarsest_projection = model.decoder.coarsest_basis_row_unembedding
    return _project_refinement_rows(
        hidden.to(dtype=coarsest_projection.weight.dtype),
        refinement_stages,
        coarsest_projection,
        model.decoder.refined_basis_row_unembedding,
    )


def _restore_task_basis_scalar_lanes(
    normalized: torch.Tensor,
    scales: torch.Tensor,
    valid_counts: torch.Tensor,
    lane_positions: torch.Tensor,
) -> torch.Tensor:
    selected = normalized.index_select(1, lane_positions).to(torch.float32)
    live = lane_positions[None, :] < valid_counts[:, None]
    scaled = selected * scales[:, None]
    return torch.where(live, scaled, torch.zeros_like(scaled))


def autoembed_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> PackedBasisRows:
    """Apply the production affine pair without either transformer trunk."""

    rows = packet.rows
    summary_positions = packet.metadata_img_document_row_offsets[:-1]
    document_scales = torch.exp2(
        packet.metadata_img_values[
            summary_positions,
            basis_geometry_schema.SUMMARY_NORMALIZATION_LOG2_Q16_COLUMN,
        ].to(torch.float32)
        / float(1 << 16)
    )
    scales = document_scales.index_select(0, rows.document_ids)
    normalized = _unembed_task_basis_rows(
        model,
        embed_task_basis_rows(
            model,
            rows.values / scales[:, None],
            rows.refinement_stages,
            rows.valid_counts,
        ),
        rows.refinement_stages,
    )
    return rows._replace(
        values=_restore_task_basis_scalar_lanes(
            normalized,
            scales,
            rows.valid_counts,
            torch.arange(rows.values.shape[1], device=normalized.device),
        )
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
    rows = PackedIntegerDescriptorRows(
        values=geometry_values,
        document_row_offsets=packet.metadata_img_document_row_offsets,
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
        torch.full(
            (row_count,),
            model.config.metadata_rvq_emit_exact_residual,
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
    intrinsic_documents, intrinsic_offsets = (
        basis_graph_field_document_relation(packet.intrinsic_sparsity)
    )
    intrinsic_residual = (
        intrinsic.reconstructed_values - packet.intrinsic_sparsity.values.detach()
    )
    intrinsic_loss = _document_mean(
        intrinsic_residual.square().mean(1),
        intrinsic_documents,
        intrinsic_offsets,
    )
    realized_targets = (packet.realized_sparsity.values + 1.0) * 0.5
    realized_row_loss = F.binary_cross_entropy_with_logits(
        realized.reconstructed_values,
        realized_targets,
        reduction="none",
    ).mean(1)
    realized_documents, realized_offsets = basis_graph_field_document_relation(
        packet.realized_sparsity
    )
    document_count = realized_offsets.shape[0] - 1
    target_present = realized_targets[:, 0] > 0.5
    decoded_present = realized.reconstructed_values[:, 0] > 0
    target_count = _document_sum(
        target_present.to(torch.float32),
        realized_documents,
        document_count,
    )
    decoded_count = _document_sum(
        decoded_present.to(torch.float32),
        realized_documents,
        document_count,
    )
    matched_count = _document_sum(
        (target_present & decoded_present).to(torch.float32),
        realized_documents,
        document_count,
    )
    edge_count = realized_offsets.diff().to(torch.float32)
    correct_count = _document_sum(
        target_present.eq(decoded_present).to(torch.float32),
        realized_documents,
        document_count,
    )
    realized_loss = _document_mean(
        realized_row_loss,
        realized_documents,
        realized_offsets,
    )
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
        geometry_rvq_fit_loss=geometry.codebook_fit_loss,
        sparsity_rvq_fit_loss=intrinsic.fit_loss + realized.fit_loss,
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


def prepare_task_basis_encoding(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> PreparedTaskBasisEncoding:
    metadata = encode_task_basis_metadata(model, packet)
    content_layout = explicit_basis_layout(
        packet.rows,
        packet.complete_layout.normalization_scales,
    )
    decoded = decode_task_basis_metadata(
        model,
        metadata.token_ids,
        metadata.document_token_offsets,
        content_layout,
        packet.complete_layout,
    )
    aligned = align_basis_rows(packet.rows, decoded.layout)
    scales = decoded.layout.normalization_scales.index_select(
        0,
        aligned.document_ids,
    )
    normalized = aligned.values / scales[:, None]
    literal = prepare_literal_sequence(
        model.encoder.metadata_embedding,
        metadata.token_ids,
        metadata.document_token_offsets,
        embed_task_basis_rows(
            model,
            normalized,
            aligned.refinement_stages,
            aligned.valid_counts,
        ),
        aligned.document_offsets,
        model.encoder.backbone.config.context_length,
    )
    return PreparedTaskBasisEncoding(
        metadata_tokens=metadata,
        packed=literal.packed,
        content_document_offsets=aligned.document_offsets,
        content_layout=content_layout,
        complete_layout=packet.complete_layout,
        block_mask=literal.block_mask,
    )


def encode_task_basis_prepared(
    encoder: TaskBasisEncoder,
    prepared: PreparedTaskBasisEncoding,
    workspace: PackedCausalTransformerWorkspace,
) -> TaskBasisEncoderOutput:
    hidden = encoder.backbone(
        prepared.packed.values,
        prepared.packed.local_ordinals,
        prepared.block_mask,
        prepared.packed.document_offsets[-1].to(torch.int32),
        workspace,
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
    literal = prepare_literal_sequence(
        decoder.metadata_embedding,
        encoding.metadata_token_ids,
        encoding.metadata_document_offsets,
        decoder.latent_embedding(encoding.content_latents),
        decoded.layout.document_offsets,
        decoder.backbone.config.context_length,
    )
    return PreparedTaskBasisDecoding(
        metadata=decoded,
        layout=decoded.layout,
        packed=literal.packed,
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
    normalized = _unembed_task_basis_rows(
        model,
        hidden.index_select(0, prepared.packed.continuous_positions),
        layout.refinement_stages,
    )
    scales = layout.normalization_scales.index_select(0, layout.document_ids)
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
    values = _restore_task_basis_scalar_lanes(
        normalized,
        scales,
        layout.valid_counts,
        source_lane_positions,
    )
    return TaskBasisDecoding(
        rows=PackedBasisRows(
            values=values,
            addresses=layout.addresses,
            root_span_positions=layout.root_span_positions,
            refinement_stages=layout.refinement_stages,
            refinement_node_positions=layout.refinement_node_positions,
            valid_counts=layout.valid_counts,
            document_ids=layout.document_ids,
            document_offsets=layout.document_offsets,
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
    row_capacity = prepared.packed.values.shape[0]
    return TaskBasisExecutionWorkspace(
        encoder=model.encoder.backbone.allocate_execution_workspace(
            row_capacity=row_capacity,
            device=device,
        ),
        decoder=model.decoder.backbone.allocate_execution_workspace(
            row_capacity=row_capacity,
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
    required_capacity = prepared.packed.values.shape[0]
    cached = model._workspace_by_device.get(device)
    match cached:
        case None:
            workspace = allocate_task_basis_workspace(model, prepared, device)
            model._workspace_by_device[device] = (required_capacity, workspace)
        case (cached_capacity, cached_workspace):
            match required_capacity > cached_capacity:
                case True:
                    workspace = allocate_task_basis_workspace(
                        model,
                        prepared,
                        device,
                    )
                    model._workspace_by_device[device] = (
                        required_capacity,
                        workspace,
                    )
                case False:
                    workspace = cached_workspace
    return execute_task_basis_autoencoding(model, prepared, workspace)


__all__ = [
    "PackedTokenDocuments",
    "PreparedLiteralSequence",
    "TaskBasisAutoencoding",
    "TaskBasisExecutionWorkspace",
    "allocate_task_basis_workspace",
    "autoencode_task_basis",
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
]
