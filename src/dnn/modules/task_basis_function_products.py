"""Paired higher-order operations for the literal task-basis boundary."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQ,
    PackedIntegerDescriptorRows,
    PackedIntegerMetadataTokens,
)
from torch.nn.attention.flex_attention import BlockMask

from src.data.model_tensor_packets import BasisEncoderTensorPacket

from .counted_document_ids import counted_document_ids
from .packed_causal_transformer import PackedCausalTransformerWorkspace
from .packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingResult,
    prepare_packed_literal_prefix_layout,
)
from .sparse_packed_attention import build_sparse_packed_local_causal_block_mask
from .task_basis_decoder import (
    PreparedTaskBasisDecoding,
    TaskBasisDecoding,
)
from .task_basis_encoder import (
    PreparedTaskBasisEncoding,
    TaskBasisEncoderOutput,
    TaskBasisEncoding,
)

if TYPE_CHECKING:
    from .task_basis_decoder import TaskBasisDecoder
    from .task_basis_encoder import TaskBasisEncoder


TensorFunction = Callable[[torch.Tensor], torch.Tensor]


class CoefficientRowFunctionProduct(NamedTuple):
    embed: TensorFunction
    unembed: TensorFunction
    autoembed: TensorFunction


class MetadataFunctionProduct(NamedTuple):
    encode: Callable[[BasisEncoderTensorPacket], PackedIntegerMetadataTokens]
    decode: Callable[[TaskBasisEncoding], PackedIntegerDescriptorRows]


class PreparedLiteralSequence(NamedTuple):
    packed: PackedLiteralPrefixEmbeddingResult
    block_mask: BlockMask


class LiteralSequenceFunctionProduct(NamedTuple):
    encode: Callable[
        [PackedIntegerMetadataTokens, torch.Tensor, torch.Tensor],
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
            torch.nn.functional.pad(
                values.to(dtype=input_projection.weight.dtype),
                (0, hidden_dim - values.shape[1]),
            )
        )

    def unembed(hidden: torch.Tensor) -> torch.Tensor:
        return output_projection(hidden)

    def autoembed(values: torch.Tensor) -> torch.Tensor:
        return unembed(embed(values))

    return CoefficientRowFunctionProduct(embed, unembed, autoembed)


def metadata_function_product(
    rvq: IntegerMetadataRVQ,
    *,
    stage_count: int,
    emit_exact_residual: bool,
) -> MetadataFunctionProduct:
    """Bind metadata encoding and decoding as one complete function product."""

    def encode(
        packet: BasisEncoderTensorPacket,
    ) -> PackedIntegerMetadataTokens:
        rows = PackedIntegerDescriptorRows(
            values=packet.metadata_img_values,
            document_row_offsets=packet.metadata_img_document_row_offsets,
        )
        row_count = rows.values.shape[0]
        return rvq(
            rows,
            torch.full(
                (row_count,),
                stage_count,
                dtype=torch.int64,
                device=rows.values.device,
            ),
            torch.full(
                (row_count,),
                emit_exact_residual,
                dtype=torch.bool,
                device=rows.values.device,
            ),
        )

    def decode(encoding: TaskBasisEncoding) -> PackedIntegerDescriptorRows:
        return rvq.decode(
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
        )

    return MetadataFunctionProduct(encode, decode)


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
        layout = prepare_packed_literal_prefix_layout(
            literal_document_offsets,
            continuous_document_offsets,
        )
        packed = embedding.forward_prepared(
            literal_token_ids[: layout.literal_positions.shape[0]],
            continuous_rows,
            layout,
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

    def encode(
        metadata: PackedIntegerMetadataTokens,
        coefficient_rows: torch.Tensor,
        content_document_offsets: torch.Tensor,
    ) -> PreparedLiteralSequence:
        return prepare(
            encoder_embedding,
            metadata.token_ids,
            metadata.document_token_offsets,
            coefficient_rows,
            content_document_offsets,
            encoder_local_window,
        )

    def decode(
        encoding: TaskBasisEncoding,
        latent_rows: torch.Tensor,
        content_document_offsets: torch.Tensor,
    ) -> PreparedLiteralSequence:
        return prepare(
            decoder_embedding,
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
            latent_rows,
            content_document_offsets,
            decoder_local_window,
        )

    return LiteralSequenceFunctionProduct(encode, decode)


def prepare_task_basis_encoding(
    coefficients: CoefficientRowFunctionProduct,
    metadata_function: MetadataFunctionProduct,
    literal_sequences: LiteralSequenceFunctionProduct,
    packet: BasisEncoderTensorPacket,
) -> PreparedTaskBasisEncoding:
    metadata = metadata_function.encode(packet)
    literal = literal_sequences.encode(
        metadata,
        coefficients.embed(packet.values),
        packet.content_document_offsets,
    )
    return PreparedTaskBasisEncoding(
        metadata_tokens=metadata,
        packed=literal.packed,
        content_document_offsets=packet.content_document_offsets,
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
    content_states = hidden.index_select(
        0,
        prepared.packed.continuous_positions,
    )
    return TaskBasisEncoderOutput(
        encoding=TaskBasisEncoding(
            metadata_token_ids=prepared.metadata_tokens.token_ids[
                : prepared.packed.literal_positions.shape[0]
            ],
            metadata_document_offsets=(
                prepared.metadata_tokens.document_token_offsets
            ),
            content_latents=encoder.latent_projection(content_states),
            content_document_offsets=prepared.content_document_offsets,
            metadata_rvq_fit_loss=prepared.metadata_tokens.codebook_fit_loss,
        ),
        states=hidden,
        block_mask=prepared.block_mask,
    )


def prepare_task_basis_decoding(
    decoder: TaskBasisDecoder,
    literal_sequences: LiteralSequenceFunctionProduct,
    encoding: TaskBasisEncoding,
) -> PreparedTaskBasisDecoding:
    literal = literal_sequences.decode(
        encoding,
        decoder.latent_embedding(encoding.content_latents),
        encoding.content_document_offsets,
    )
    return PreparedTaskBasisDecoding(
        content_document_offsets=encoding.content_document_offsets,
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
    values = coefficients.unembed(
        hidden.index_select(0, prepared.packed.continuous_positions)
    )
    return TaskBasisDecoding(
        values=values,
        document_offsets=prepared.content_document_offsets,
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
    """Compose the literal metadata, SiT trunks, latent, and coefficient pair."""

    workspace_by_device: dict[
        torch.device,
        tuple[int, TaskBasisExecutionWorkspace],
    ] = {}

    def prepare(
        packet: BasisEncoderTensorPacket,
    ) -> PreparedTaskBasisEncoding:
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
        encoded = encode_task_basis_prepared(
            encoder,
            prepared,
            workspace.encoder,
        )
        decoding = prepare_task_basis_decoding(
            decoder,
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
        device = packet.values.device
        required_capacity = prepared.packed.values.shape[0]
        cached = workspace_by_device.get(device)
        if cached is None or required_capacity > cached[0]:
            workspace = allocate(prepared, device)
            workspace_by_device[device] = (required_capacity, workspace)
        else:
            workspace = cached[1]
        return execute(prepared, workspace)

    return TaskBasisAutoencoderFunctionProduct(
        prepare,
        allocate,
        execute,
        autoencode,
    )


__all__ = [
    "CoefficientRowFunctionProduct",
    "LiteralSequenceFunctionProduct",
    "MetadataFunctionProduct",
    "PreparedLiteralSequence",
    "TaskBasisAutoencoderFunctionProduct",
    "TaskBasisAutoencoding",
    "TaskBasisExecutionWorkspace",
    "TaskBasisFunctionProducts",
    "coefficient_row_function_product",
    "decode_task_basis_prepared",
    "encode_task_basis_prepared",
    "literal_sequence_function_product",
    "metadata_function_product",
    "prepare_task_basis_decoding",
    "prepare_task_basis_encoding",
    "task_basis_autoencoder_function_product",
]
