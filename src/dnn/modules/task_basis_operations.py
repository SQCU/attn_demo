"""Named tensor transformations for the literal task-basis autoencoder."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows
from torch.nn.attention.flex_attention import BlockMask

from src.data.basis_rows import (
    PackedBasisRows,
    align_basis_rows,
)
from src.data.audio_chirplet_metadata import audio_chirplet_layout_from_codes
from src.data.audio_chirplet_types import AudioChirpletConfig
from src.data.haar_task_basis import HaarTaskBasisConfig, haar_layout_from_codes
from src.data.model_tensor_packets import BasisEncoderTensorPacket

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
from .task_basis_header_rvq import (
    HeaderRVQCode,
    decode_header_document,
)
from .task_basis_metadata_types import (
    DecodedTaskBasisMetadata,
    PackedTaskBasisMetadataTokens,
)

if TYPE_CHECKING:
    from .task_basis_encoder import TaskBasisEncoder
    from .task_basis_tokenizer import TaskBasisSpectralTokenizer


class PackedTokenDocuments(NamedTuple):
    token_ids: torch.Tensor
    document_offsets: torch.Tensor


class PackedHeaderRows(NamedTuple):
    rows: torch.Tensor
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


def embed_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    values: torch.Tensor,
) -> torch.Tensor:
    projection = model.encoder.basis_row_embedding
    return projection(
        F.pad(
            values.to(dtype=projection.weight.dtype),
            (0, model.config.hidden_dim - values.shape[1]),
        )
    )


def autoembed_task_basis_rows(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> PackedBasisRows:
    """Apply the production affine pair without either transformer trunk."""

    rows = packet.rows
    document_scales = torch.exp2(
        packet.metadata_img_values[:, 7].to(torch.float32) / float(1 << 16)
    )
    scales = document_scales.index_select(0, rows.document_ids)
    normalized = model.decoder.basis_row_unembedding(
        embed_task_basis_rows(model, rows.values / scales[:, None])
    )
    live = (
        torch.arange(normalized.shape[1], device=normalized.device)[None, :]
        < rows.valid_counts[:, None]
    )
    return rows._replace(
        values=torch.where(
            live,
            normalized.to(torch.float32) * scales[:, None],
            torch.zeros_like(normalized, dtype=torch.float32),
        )
    )


def _concatenate_document_token_sequences(
    sequences: tuple[PackedTokenDocuments, ...],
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
    for sequence, sequence_lengths in zip(
        sequences,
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
            sequence.token_ids.index_select(0, source_positions),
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


def _graph_token_documents(
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    geometry_lengths: torch.Tensor,
    first_counts: torch.Tensor,
    second_counts: torch.Tensor,
    second: bool,
) -> PackedTokenDocuments:
    documents = counted_document_ids(document_offsets, token_ids.shape[0])
    local_ordinals = (
        torch.arange(token_ids.shape[0], device=token_ids.device)
        - document_offsets.index_select(0, documents)
    )
    begins = geometry_lengths + (first_counts if second else 0)
    counts = second_counts if second else first_counts
    relative = local_ordinals - begins.index_select(0, documents)
    active = (relative >= 0) & (relative < counts.index_select(0, documents))
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return PackedTokenDocuments(token_ids[active], offsets)


def _recover_basis_leaf_codes(
    model: "TaskBasisSpectralTokenizer",
    geometry: PackedIntegerDescriptorRows,
    realized_code: HeaderRVQCode,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    values = geometry.values
    codes_by_document: list[torch.Tensor] = []
    for document in range(values.shape[0]):
        leaf_count = int(values[document, 4].to("cpu"))
        maximum_depth = int(values[document, 5].to("cpu"))
        frontier = torch.zeros(1, dtype=torch.int64, device=values.device)
        for depth in range(maximum_depth):
            candidates = (
                frontier[:, None] * 2
                + torch.arange(2, dtype=torch.int64, device=values.device)[
                    None, :
                    ]
                ).reshape(-1)
            scores = decode_header_document(
                model.encoder.realized_sparsity_rvq,
                realized_code,
                document,
                candidates,
                torch.full_like(candidates, depth + 1),
            )[:, 0]
            present = scores > 0
            present_candidates = candidates[present]
            present_scores = scores[present]
            retained_count = min(leaf_count, present_candidates.shape[0])
            match retained_count:
                case 0:
                    frontier = candidates.new_empty(0)
                    break
                case _:
                    frontier = torch.sort(
                        present_candidates.index_select(
                            0,
                            torch.topk(
                                present_scores,
                                retained_count,
                                sorted=False,
                            ).indices,
                        )
                    ).values
        codes_by_document.append(torch.sort(frontier).values)
    counts = torch.tensor(
        tuple(item.shape[0] for item in codes_by_document),
        dtype=torch.int64,
        device=values.device,
    )
    document_ids = torch.repeat_interleave(
        torch.arange(values.shape[0], dtype=torch.int64, device=values.device),
        counts,
    )
    codes = torch.cat(codes_by_document)
    return codes, values[:, 5].index_select(0, document_ids), document_ids


def decode_task_basis_metadata(
    model: "TaskBasisSpectralTokenizer",
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
) -> DecodedTaskBasisMetadata:
    geometry_rvq = model.encoder.metadata_rvq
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
    intrinsic_counts = geometry.values[:, 12]
    realized_counts = geometry.values[:, 13]
    intrinsic_tokens = _graph_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        intrinsic_counts,
        realized_counts,
        second=False,
    )
    realized_tokens = _graph_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        intrinsic_counts,
        realized_counts,
        second=True,
    )
    intrinsic_code = HeaderRVQCode(
        intrinsic_tokens.token_ids,
        intrinsic_tokens.document_offsets,
    )
    realized_code = HeaderRVQCode(
        realized_tokens.token_ids,
        realized_tokens.document_offsets,
    )
    codes, depths, document_ids = _recover_basis_leaf_codes(
        model,
        geometry,
        realized_code,
    )
    match model.basis:
        case AudioChirpletConfig():
            layout = audio_chirplet_layout_from_codes(
                model.basis,
                geometry,
                codes,
                depths,
                document_ids,
            )
        case HaarTaskBasisConfig():
            layout = haar_layout_from_codes(
                model.basis,
                geometry,
                codes,
                depths,
                document_ids,
            )
    return DecodedTaskBasisMetadata(
        geometry=geometry,
        intrinsic_code=intrinsic_code,
        realized_code=realized_code,
        layout=layout,
    )


def encode_task_basis_metadata(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
    intrinsic_active_stage_counts: torch.Tensor | None = None,
    realized_active_stage_counts: torch.Tensor | None = None,
) -> PackedTaskBasisMetadataTokens:
    geometry_rvq = model.encoder.metadata_rvq
    intrinsic_rvq = model.encoder.intrinsic_sparsity_rvq
    realized_rvq = model.encoder.realized_sparsity_rvq
    intrinsic = intrinsic_rvq(
        packet.intrinsic_sparsity,
        intrinsic_active_stage_counts,
    )
    realized = realized_rvq(
        packet.realized_sparsity,
        realized_active_stage_counts,
    )
    sparsity_token_counts = torch.stack(
        (
            intrinsic.code.document_token_offsets.diff(),
            realized.code.document_token_offsets.diff(),
        ),
        dim=1,
    )
    geometry_values = packet.metadata_img_values.clone()
    geometry_values[:, 12:14] = sparsity_token_counts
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
    )
    intrinsic_residual = (
        intrinsic.reconstructed_values - packet.intrinsic_sparsity.values.detach()
    )
    intrinsic_loss = _document_mean(
        intrinsic_residual.square().mean(1),
        packet.intrinsic_sparsity.node_document_ids,
        packet.intrinsic_sparsity.node_document_offsets,
    )
    realized_targets = (packet.realized_sparsity.values + 1.0) * 0.5
    realized_row_loss = F.binary_cross_entropy_with_logits(
        realized.reconstructed_values,
        realized_targets,
        reduction="none",
    ).mean(1)
    realized_documents = packet.realized_sparsity.node_document_ids
    realized_offsets = packet.realized_sparsity.node_document_offsets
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
        sparsity_rvq_metric_columns=torch.stack(
            (
                intrinsic.field_fit_loss,
                intrinsic.latent_fit_loss,
                intrinsic.entropy_bits_per_document,
                realized.field_fit_loss,
                realized.latent_fit_loss,
                realized.entropy_bits_per_document,
            )
        ),
        sparsity_token_counts=sparsity_token_counts,
    )


def initialize_task_basis_metadata_(
    model: "TaskBasisSpectralTokenizer",
    packet: BasisEncoderTensorPacket,
) -> None:
    """Calibrate both header RVQs from one source-selected field pack."""

    match model.encoder.intrinsic_sparsity_rvq.config.data_supported_initialization:
        case True:
            model.encoder.intrinsic_sparsity_rvq.initialize_from_field_(
                packet.intrinsic_sparsity
            )
        case False:
            pass
    match model.encoder.realized_sparsity_rvq.config.data_supported_initialization:
        case True:
            model.encoder.realized_sparsity_rvq.initialize_from_field_(
                packet.realized_sparsity
            )
        case False:
            pass


def _header_rvq_rows(
    model: "TaskBasisSpectralTokenizer",
    token_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    geometry_embedding: PackedLiteralPrefixEmbedding,
) -> PackedHeaderRows:
    geometry_rvq = model.encoder.metadata_rvq
    geometry_tokens = _geometry_token_documents(
        token_ids,
        document_offsets,
        document_end_token=geometry_rvq.token_layout.document_end,
    )
    geometry = geometry_rvq.decode(
        geometry_tokens.token_ids,
        geometry_tokens.document_offsets,
    )
    geometry_lengths = geometry_tokens.document_offsets.diff()
    graph_token_counts = torch.round(
        geometry.values[:, 12:14]
    ).to(torch.int64)
    intrinsic_tokens = _graph_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        graph_token_counts[:, 0],
        graph_token_counts[:, 1],
        second=False,
    )
    realized_tokens = _graph_token_documents(
        token_ids,
        document_offsets,
        geometry_lengths,
        graph_token_counts[:, 0],
        graph_token_counts[:, 1],
        second=True,
    )
    rows = (
        PackedHeaderRows(
            geometry_embedding.embedding(geometry_tokens.token_ids),
            geometry_tokens.document_offsets,
        ),
        PackedHeaderRows(
            model.encoder.intrinsic_sparsity_rvq.token_rows(
                HeaderRVQCode(
                    intrinsic_tokens.token_ids,
                    intrinsic_tokens.document_offsets,
                )
            ),
            intrinsic_tokens.document_offsets,
        ),
        PackedHeaderRows(
            model.encoder.realized_sparsity_rvq.token_rows(
                HeaderRVQCode(
                    realized_tokens.token_ids,
                    realized_tokens.document_offsets,
                )
            ),
            realized_tokens.document_offsets,
        ),
    )
    lengths = torch.stack(tuple(item.document_offsets.diff() for item in rows))
    total_lengths = lengths.sum(0)
    output_offsets = torch.cat(
        (total_lengths.new_zeros(1), total_lengths.cumsum(0))
    )
    output = rows[0].rows.new_empty(output_offsets[-1], rows[0].rows.shape[1])
    documents = torch.arange(
        total_lengths.shape[0],
        dtype=torch.int64,
        device=output.device,
    )
    preceding = torch.zeros_like(total_lengths)
    for item, item_lengths in zip(rows, lengths, strict=True):
        source_documents = torch.repeat_interleave(documents, item_lengths)
        source_positions = torch.arange(
            source_documents.shape[0],
            device=output.device,
        )
        local = source_positions - item.document_offsets.index_select(
            0,
            source_documents,
        )
        destinations = (
            output_offsets.index_select(0, source_documents)
            + preceding.index_select(0, source_documents)
            + local
        )
        output.index_copy_(0, destinations, item.rows)
        preceding = preceding + item_lengths
    return PackedHeaderRows(output, output_offsets)


def prepare_literal_sequence(
    header_rows: torch.Tensor,
    header_document_offsets: torch.Tensor,
    continuous_rows: torch.Tensor,
    continuous_document_offsets: torch.Tensor,
    local_window: int,
) -> PreparedLiteralSequence:
    packed_layout = prepare_packed_literal_prefix_layout(
        header_document_offsets,
        continuous_document_offsets,
    )
    values = continuous_rows.new_empty(
        header_rows.shape[0] + continuous_rows.shape[0],
        continuous_rows.shape[1],
    )
    values.index_copy_(
        0,
        packed_layout.literal_positions,
        header_rows.to(continuous_rows.dtype),
    )
    values.index_copy_(
        0,
        packed_layout.continuous_positions,
        continuous_rows,
    )
    packed = PackedLiteralPrefixEmbeddingResult(
        values=values,
        document_offsets=packed_layout.document_offsets,
        local_ordinals=packed_layout.local_ordinals,
        literal_positions=packed_layout.literal_positions,
        continuous_positions=packed_layout.continuous_positions,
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
    intrinsic_active_stage_counts: torch.Tensor | None = None,
    realized_active_stage_counts: torch.Tensor | None = None,
) -> PreparedTaskBasisEncoding:
    metadata = encode_task_basis_metadata(
        model,
        packet,
        intrinsic_active_stage_counts,
        realized_active_stage_counts,
    )
    decoded = decode_task_basis_metadata(
        model,
        metadata.token_ids,
        metadata.document_token_offsets,
    )
    aligned = align_basis_rows(packet.rows, decoded.layout)
    scales = decoded.layout.normalization_scales.index_select(
        0,
        aligned.document_ids,
    )
    normalized = aligned.values / scales[:, None]
    header = _header_rvq_rows(
        model,
        metadata.token_ids,
        metadata.document_token_offsets,
        model.encoder.metadata_embedding,
    )
    literal = prepare_literal_sequence(
        header.rows,
        header.document_offsets,
        embed_task_basis_rows(model, normalized),
        aligned.document_offsets,
        model.encoder.backbone.config.context_length,
    )
    return PreparedTaskBasisEncoding(
        metadata_tokens=metadata,
        packed=literal.packed,
        content_document_offsets=aligned.document_offsets,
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
    )
    header = _header_rvq_rows(
        model,
        encoding.metadata_token_ids,
        encoding.metadata_document_offsets,
        decoder.metadata_embedding,
    )
    literal = prepare_literal_sequence(
        header.rows,
        header.document_offsets,
        decoder.latent_embedding(encoding.content_latents),
        decoded.layout.document_offsets,
        decoder.backbone.config.context_length,
    )
    return PreparedTaskBasisDecoding(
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
    normalized = decoder.basis_row_unembedding(
        hidden.index_select(0, prepared.packed.continuous_positions)
    )
    layout = prepared.layout
    scales = layout.normalization_scales.index_select(0, layout.document_ids)
    live = (
        torch.arange(normalized.shape[1], device=normalized.device)[None, :]
        < layout.valid_counts[:, None]
    )
    values = torch.where(
        live,
        normalized.to(torch.float32) * scales[:, None],
        torch.zeros_like(normalized, dtype=torch.float32),
    )
    return TaskBasisDecoding(
        rows=PackedBasisRows(
            values=values,
            addresses=layout.addresses,
            morton_codes=layout.morton_codes,
            morton_depths=layout.morton_depths,
            valid_counts=layout.valid_counts,
            document_ids=layout.document_ids,
            document_offsets=layout.document_offsets,
        ),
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
    intrinsic_active_stage_counts: torch.Tensor | None = None,
    realized_active_stage_counts: torch.Tensor | None = None,
) -> TaskBasisAutoencoding:
    prepared = prepare_task_basis_encoding(
        model,
        packet,
        intrinsic_active_stage_counts,
        realized_active_stage_counts,
    )
    device = packet.rows.values.device
    required_capacity = prepared.packed.values.shape[0]
    cached = model._workspace_by_device.get(device)
    if cached is None or required_capacity > cached[0]:
        workspace = allocate_task_basis_workspace(model, prepared, device)
        model._workspace_by_device[device] = (required_capacity, workspace)
    else:
        workspace = cached[1]
    return execute_task_basis_autoencoding(model, prepared, workspace)


__all__ = [
    "PackedHeaderRows",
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
    "initialize_task_basis_metadata_",
    "encode_task_basis_prepared",
    "execute_task_basis_autoencoding",
    "prepare_literal_sequence",
    "prepare_task_basis_decoding",
    "prepare_task_basis_encoding",
]
