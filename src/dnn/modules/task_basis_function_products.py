"""Higher-order products for the literal task-basis autoencoder boundary."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQ,
    PackedIntegerDescriptorRows,
)
from torch.nn.attention.flex_attention import BlockMask

from src.data.basis_rows import (
    BasisLayoutFunctionProduct,
    PackedBasisRows,
    align_basis_rows,
)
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
from .task_basis_graph_field_rvq import (
    GraphFieldFunctionProduct,
    GraphFieldRVQCode,
    graph_field_function_product,
)
from .task_basis_metadata_types import (
    DecodedTaskBasisMetadata,
    PackedTaskBasisMetadataTokens,
)

if TYPE_CHECKING:
    from .task_basis_decoder import TaskBasisDecoder
    from .task_basis_encoder import TaskBasisEncoder


TensorFunction = Callable[[torch.Tensor], torch.Tensor]


class PackedTokenDocuments(NamedTuple):
    token_ids: torch.Tensor
    document_offsets: torch.Tensor


class CoefficientRowFunctionProduct(NamedTuple):
    embed: TensorFunction
    unembed: TensorFunction
    autoembed: TensorFunction


class MetadataFunctionProduct(NamedTuple):
    encode: Callable[[BasisEncoderTensorPacket], PackedTaskBasisMetadataTokens]
    decode: Callable[[torch.Tensor, torch.Tensor], DecodedTaskBasisMetadata]


class PreparedLiteralSequence(NamedTuple):
    packed: PackedLiteralPrefixEmbeddingResult
    block_mask: BlockMask


class LiteralSequenceFunctionProduct(NamedTuple):
    encode: Callable[
        [PackedTaskBasisMetadataTokens, torch.Tensor, torch.Tensor],
        PreparedLiteralSequence,
    ]
    decode: Callable[
        [TaskBasisEncoding, torch.Tensor, torch.Tensor],
        PreparedLiteralSequence,
    ]


class TaskBasisExecutionWorkspace(NamedTuple):
    encoder: PackedCausalTransformerWorkspace
    decoder: PackedCausalTransformerWorkspace


class TaskBasisAutoencoding(NamedTuple):
    encoder: TaskBasisEncoderOutput
    decoder: TaskBasisDecoding


class TaskBasisAutoencoderFunctionProduct(NamedTuple):
    prepare: Callable[[BasisEncoderTensorPacket], PreparedTaskBasisEncoding]
    allocate: Callable[
        [PreparedTaskBasisEncoding, torch.device | str],
        TaskBasisExecutionWorkspace,
    ]
    execute: Callable[
        [PreparedTaskBasisEncoding, TaskBasisExecutionWorkspace],
        TaskBasisAutoencoding,
    ]
    autoencode: Callable[[BasisEncoderTensorPacket], TaskBasisAutoencoding]


class TaskBasisFunctionProducts(NamedTuple):
    coefficients: CoefficientRowFunctionProduct
    metadata: MetadataFunctionProduct
    literal_sequences: LiteralSequenceFunctionProduct
    autoencoder: TaskBasisAutoencoderFunctionProduct


def coefficient_row_function_product(
    input_projection,
    output_projection,
    hidden_dim: int,
) -> CoefficientRowFunctionProduct:
    """Bind the ordinary H-rank coefficient projection pair once."""

    def embed(values: torch.Tensor) -> torch.Tensor:
        return input_projection(
            F.pad(
                values.to(dtype=input_projection.weight.dtype),
                (0, hidden_dim - values.shape[1]),
            )
        )

    def unembed(hidden: torch.Tensor) -> torch.Tensor:
        return output_projection(hidden)

    return CoefficientRowFunctionProduct(
        embed=embed,
        unembed=unembed,
        autoembed=lambda values: unembed(embed(values)),
    )


def autoembed_task_basis_rows(
    coefficients: CoefficientRowFunctionProduct,
    packet: BasisEncoderTensorPacket,
) -> PackedBasisRows:
    """Apply the production affine pair without either transformer trunk."""

    rows = packet.rows
    document_scales = torch.exp2(
        packet.metadata_img_values[:, 7].to(torch.float32) / float(1 << 16)
    )
    scales = document_scales.index_select(0, rows.document_ids)
    normalized = coefficients.autoembed(rows.values / scales[:, None])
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


def _concatenate_document_token_products(
    products: tuple[PackedTokenDocuments, ...],
    namespaces: tuple[int, ...],
) -> PackedTokenDocuments:
    """Concatenate token systems per document in literal product order."""

    document_count = products[0].document_offsets.shape[0] - 1
    lengths = torch.stack(
        tuple(product.document_offsets.diff() for product in products)
    )
    total_lengths = lengths.sum(0)
    document_offsets = torch.cat(
        (
            total_lengths.new_zeros(1),
            total_lengths.cumsum(0),
        )
    )
    token_ids = products[0].token_ids.new_empty(document_offsets[-1])
    documents = torch.arange(
        document_count,
        dtype=torch.int64,
        device=token_ids.device,
    )
    preceding = torch.zeros_like(total_lengths)
    for product, namespace, product_lengths in zip(
        products,
        namespaces,
        lengths,
    ):
        source_documents = torch.repeat_interleave(documents, product_lengths)
        local_ordinals = (
            torch.arange(product.token_ids.shape[0], device=token_ids.device)
            - product.document_offsets.index_select(0, source_documents)
        )
        destinations = (
            document_offsets.index_select(0, source_documents)
            + preceding.index_select(0, source_documents)
            + local_ordinals
        )
        token_ids.index_copy_(
            0,
            destinations,
            product.token_ids + namespace,
        )
        preceding = preceding + product_lengths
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
    *,
    namespace: int,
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
    return PackedTokenDocuments(token_ids[active] - namespace, offsets)


def metadata_function_product(
    geometry_rvq: IntegerMetadataRVQ,
    intrinsic_rvq: GraphFieldFunctionProduct,
    realized_rvq: GraphFieldFunctionProduct,
    layout: BasisLayoutFunctionProduct,
    *,
    geometry_stage_count: int,
    emit_exact_geometry_residual: bool,
    intrinsic_namespace: int,
    realized_namespace: int,
) -> MetadataFunctionProduct:
    """Compose geometry, intrinsic-field, and realized-graph codecs literally."""

    def decode(
        token_ids: torch.Tensor,
        document_offsets: torch.Tensor,
    ) -> DecodedTaskBasisMetadata:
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
        intrinsic_counts = geometry.values[:, 12]
        realized_counts = geometry.values[:, 13]
        intrinsic_tokens = _graph_token_documents(
            token_ids,
            document_offsets,
            geometry_lengths,
            intrinsic_counts,
            realized_counts,
            namespace=intrinsic_namespace,
            second=False,
        )
        realized_tokens = _graph_token_documents(
            token_ids,
            document_offsets,
            geometry_lengths,
            intrinsic_counts,
            realized_counts,
            namespace=realized_namespace,
            second=True,
        )
        intrinsic_code = GraphFieldRVQCode(
            intrinsic_tokens.token_ids,
            intrinsic_tokens.document_offsets,
        )
        realized_code = GraphFieldRVQCode(
            realized_tokens.token_ids,
            realized_tokens.document_offsets,
        )
        recovered_layout = layout.recover(
            geometry,
            lambda codes, depths, documents: realized_rvq.decode(
                realized_code,
                codes,
                depths,
                documents,
            ),
        )
        return DecodedTaskBasisMetadata(
            geometry=geometry,
            intrinsic_code=intrinsic_code,
            realized_code=realized_code,
            layout=recovered_layout,
        )

    def encode(
        packet: BasisEncoderTensorPacket,
    ) -> PackedTaskBasisMetadataTokens:
        rows = PackedIntegerDescriptorRows(
            values=packet.metadata_img_values,
            document_row_offsets=packet.metadata_img_document_row_offsets,
        )
        row_count = rows.values.shape[0]
        geometry = geometry_rvq(
            rows,
            torch.full(
                (row_count,),
                geometry_stage_count,
                dtype=torch.int64,
                device=rows.values.device,
            ),
            torch.full(
                (row_count,),
                emit_exact_geometry_residual,
                dtype=torch.bool,
                device=rows.values.device,
            ),
        )
        intrinsic = intrinsic_rvq.encode(packet.intrinsic_sparsity)
        realized = realized_rvq.encode(packet.realized_sparsity)
        literal = _concatenate_document_token_products(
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
            intrinsic.reconstructed_values
            - packet.intrinsic_sparsity.values.detach()
        )
        intrinsic_loss = intrinsic_residual.square().sum() / max(
            intrinsic_residual.numel(),
            1,
        )
        realized_targets = (packet.realized_sparsity.values + 1.0) * 0.5
        realized_loss = F.binary_cross_entropy_with_logits(
            realized.reconstructed_values,
            realized_targets,
            reduction="sum",
        ) / max(
            realized_targets.numel(),
            1,
        )
        return PackedTaskBasisMetadataTokens(
            token_ids=literal.token_ids,
            document_token_offsets=literal.document_offsets,
            geometry_rvq_fit_loss=geometry.codebook_fit_loss,
            sparsity_rvq_fit_loss=intrinsic.fit_loss + realized.fit_loss,
            intrinsic_sparsity_field_loss=intrinsic_loss,
            realized_support_loss=realized_loss,
        )

    return MetadataFunctionProduct(encode=encode, decode=decode)


def literal_sequence_function_product(
    encoder_embedding: PackedLiteralPrefixEmbedding,
    decoder_embedding: PackedLiteralPrefixEmbedding,
    *,
    encoder_local_window: int,
    decoder_local_window: int,
) -> LiteralSequenceFunctionProduct:
    """Bind both literal-prefix constructions to one shared preparation."""

    def prepare(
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

    return LiteralSequenceFunctionProduct(
        encode=lambda metadata, rows, offsets: prepare(
            encoder_embedding,
            metadata.token_ids,
            metadata.document_token_offsets,
            rows,
            offsets,
            encoder_local_window,
        ),
        decode=lambda encoding, rows, offsets: prepare(
            decoder_embedding,
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
            rows,
            offsets,
            decoder_local_window,
        ),
    )


def prepare_task_basis_encoding(
    coefficients: CoefficientRowFunctionProduct,
    metadata_function: MetadataFunctionProduct,
    literal_sequences: LiteralSequenceFunctionProduct,
    packet: BasisEncoderTensorPacket,
) -> PreparedTaskBasisEncoding:
    metadata = metadata_function.encode(packet)
    decoded = metadata_function.decode(
        metadata.token_ids,
        metadata.document_token_offsets,
    )
    aligned = align_basis_rows(packet.rows, decoded.layout)
    scales = decoded.layout.normalization_scales.index_select(
        0,
        aligned.document_ids,
    )
    normalized = aligned.values / scales[:, None]
    literal = literal_sequences.encode(
        metadata,
        coefficients.embed(normalized),
        aligned.document_offsets,
    )
    return PreparedTaskBasisEncoding(
        metadata_tokens=metadata,
        packed=literal.packed,
        content_document_offsets=aligned.document_offsets,
        geometry_rvq_fit_loss=metadata.geometry_rvq_fit_loss,
        sparsity_rvq_fit_loss=metadata.sparsity_rvq_fit_loss,
        intrinsic_sparsity_field_loss=metadata.intrinsic_sparsity_field_loss,
        realized_support_loss=metadata.realized_support_loss,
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
            geometry_rvq_fit_loss=prepared.geometry_rvq_fit_loss,
            sparsity_rvq_fit_loss=prepared.sparsity_rvq_fit_loss,
            intrinsic_sparsity_field_loss=prepared.intrinsic_sparsity_field_loss,
            realized_support_loss=prepared.realized_support_loss,
        ),
        states=hidden,
        block_mask=prepared.block_mask,
    )


def prepare_task_basis_decoding(
    decoder: TaskBasisDecoder,
    metadata: MetadataFunctionProduct,
    literal_sequences: LiteralSequenceFunctionProduct,
    encoding: TaskBasisEncoding,
) -> PreparedTaskBasisDecoding:
    decoded = metadata.decode(
        encoding.metadata_token_ids,
        encoding.metadata_document_offsets,
    )
    literal = literal_sequences.decode(
        encoding,
        decoder.latent_embedding(encoding.content_latents),
        decoded.layout.document_offsets,
    )
    return PreparedTaskBasisDecoding(
        layout=decoded.layout,
        packed=literal.packed,
        block_mask=literal.block_mask,
    )


def decode_task_basis_prepared(
    decoder: TaskBasisDecoder,
    coefficients: CoefficientRowFunctionProduct,
    prepared: PreparedTaskBasisDecoding,
    workspace: PackedCausalTransformerWorkspace,
) -> TaskBasisDecoding:
    hidden = decoder.backbone(
        prepared.packed.values,
        prepared.packed.local_ordinals,
        prepared.block_mask,
        prepared.packed.document_offsets[-1].to(torch.int32),
        workspace,
    )
    normalized = coefficients.unembed(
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


def task_basis_autoencoder_function_product(
    encoder: TaskBasisEncoder,
    decoder: TaskBasisDecoder,
    coefficients: CoefficientRowFunctionProduct,
    metadata: MetadataFunctionProduct,
    literal_sequences: LiteralSequenceFunctionProduct,
) -> TaskBasisAutoencoderFunctionProduct:
    """Compose metadata fields, SiT trunks, latent, and coefficient maps."""

    workspace_by_device: dict[
        torch.device,
        tuple[int, TaskBasisExecutionWorkspace],
    ] = {}

    def prepare(packet: BasisEncoderTensorPacket) -> PreparedTaskBasisEncoding:
        return prepare_task_basis_encoding(
            coefficients,
            metadata,
            literal_sequences,
            packet,
        )

    def allocate(
        prepared: PreparedTaskBasisEncoding,
        device: torch.device | str,
    ) -> TaskBasisExecutionWorkspace:
        row_capacity = prepared.packed.values.shape[0]
        return TaskBasisExecutionWorkspace(
            encoder=encoder.backbone.allocate_execution_workspace(
                row_capacity=row_capacity,
                device=device,
            ),
            decoder=decoder.backbone.allocate_execution_workspace(
                row_capacity=row_capacity,
                device=device,
            ),
        )

    def execute(
        prepared: PreparedTaskBasisEncoding,
        workspace: TaskBasisExecutionWorkspace,
    ) -> TaskBasisAutoencoding:
        encoded = encode_task_basis_prepared(encoder, prepared, workspace.encoder)
        decoding = prepare_task_basis_decoding(
            decoder,
            metadata,
            literal_sequences,
            encoded.encoding,
        )
        return TaskBasisAutoencoding(
            encoder=encoded,
            decoder=decode_task_basis_prepared(
                decoder,
                coefficients,
                decoding,
                workspace.decoder,
            ),
        )

    def autoencode(packet: BasisEncoderTensorPacket) -> TaskBasisAutoencoding:
        prepared = prepare(packet)
        device = packet.rows.values.device
        required_capacity = prepared.packed.values.shape[0]
        cached = workspace_by_device.get(device)
        if cached is None or required_capacity > cached[0]:
            workspace = allocate(prepared, device)
            workspace_by_device[device] = (required_capacity, workspace)
        else:
            workspace = cached[1]
        return execute(prepared, workspace)

    return TaskBasisAutoencoderFunctionProduct(
        prepare=prepare,
        allocate=allocate,
        execute=execute,
        autoencode=autoencode,
    )


__all__ = [
    "CoefficientRowFunctionProduct",
    "LiteralSequenceFunctionProduct",
    "MetadataFunctionProduct",
    "PackedTokenDocuments",
    "PreparedLiteralSequence",
    "TaskBasisAutoencoderFunctionProduct",
    "TaskBasisAutoencoding",
    "TaskBasisExecutionWorkspace",
    "TaskBasisFunctionProducts",
    "coefficient_row_function_product",
    "autoembed_task_basis_rows",
    "decode_task_basis_prepared",
    "encode_task_basis_prepared",
    "literal_sequence_function_product",
    "metadata_function_product",
    "prepare_task_basis_decoding",
    "prepare_task_basis_encoding",
    "task_basis_autoencoder_function_product",
]
