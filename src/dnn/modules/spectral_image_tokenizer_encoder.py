"""Continuous SIT encoder with scale-major, Morton-minor causality."""

from typing import NamedTuple

import torch

from src.dnn.modules.counted_document_ids import counted_document_ids
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.factorized_projection import (
    ConfiguredProjection,
    IndependentInputProjectionBank,
    SharedBasisInputProjectionBank,
    TiedInputProjectionBank,
)
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQ,
    PackedIntegerDescriptorRows,
    PackedIntegerMetadataTokens,
)
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingConfig,
    PackedLiteralPrefixEmbeddingResult,
    PackedLiteralPrefixLayout,
    prepare_packed_literal_prefix_layout,
)

from src.data.model_tensor_packets import EncoderTensorPacket

# Constant-length digit-literal header tokens (metadata_img delta 3):
# framed header rows (geometry/ordering-law, recipe operands, gauge
# pose) are emitted as fixed-digit base-256 literals in a reserved
# vocabulary region above the metadata-RVQ grammar.  Constant token
# count per row is a PREFIX-MACHINERY INVARIANT (arena capacity must
# equal actual emission); the RVQ exact-residual varint grammar is
# variable-length and therefore inadmissible here.
METADATA_HEADER_DIGIT_RADIX = 256
METADATA_HEADER_DIGITS_PER_FIELD = 8
METADATA_HEADER_FIELDS = 7
METADATA_HEADER_FIELD_BIAS = 1 << 62
METADATA_HEADER_DIGIT_VOCABULARY = METADATA_HEADER_DIGIT_RADIX + 2


def metadata_header_digit_tokens(
    rows: torch.Tensor,
    vocabulary_base: int,
) -> torch.Tensor:
    """Emit one framed header row as constant-length digit literals.

    Layout per row: BEGIN, then METADATA_HEADER_FIELDS fields (columns
    0..FIELDS-1 of the row, bias-shifted to non-negative) each as
    METADATA_HEADER_DIGITS_PER_FIELD base-256 digits most-significant
    first, then END.  Exactly invertible by radix arithmetic.
    """

    fields = rows[:, :METADATA_HEADER_FIELDS].to(torch.int64)
    shifted = fields + METADATA_HEADER_FIELD_BIAS
    shifts = torch.arange(
        METADATA_HEADER_DIGITS_PER_FIELD - 1,
        -1,
        -1,
        dtype=torch.int64,
        device=rows.device,
    ) * 8
    digits = (shifted[:, :, None] >> shifts[None, None, :]) & 0xFF
    digit_tokens = (
        vocabulary_base + 2 + digits
    ).reshape(rows.shape[0], -1)
    begin = torch.full(
        (rows.shape[0], 1),
        vocabulary_base,
        dtype=torch.int64,
        device=rows.device,
    )
    end = begin + 1
    return torch.cat((begin, digit_tokens, end), dim=1)


def metadata_header_digit_values(
    tokens: torch.Tensor,
    vocabulary_base: int,
) -> torch.Tensor:
    """Invert ``metadata_header_digit_tokens`` exactly."""

    digits = (
        tokens[:, 1:-1].to(torch.int64) - vocabulary_base - 2
    ).reshape(tokens.shape[0], METADATA_HEADER_FIELDS, -1)
    shifts = torch.arange(
        METADATA_HEADER_DIGITS_PER_FIELD - 1,
        -1,
        -1,
        dtype=torch.int64,
        device=tokens.device,
    ) * 8
    return (digits << shifts[None, None, :]).sum(
        dim=-1
    ) - METADATA_HEADER_FIELD_BIAS


METADATA_HEADER_ROW_TOKENS = (
    2 + METADATA_HEADER_FIELDS * METADATA_HEADER_DIGITS_PER_FIELD
)

from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_transformer import PackedCausalTransformer
from .counted_coefficient_operands_triton import (
    CountedCoefficientProjectionWorkspace,
    prepare_counted_coefficient_projection_operands,
    scatter_counted_projected_rows,
)
from .sparse_packed_attention import build_sparse_packed_local_causal_block_mask


class ContinuousSITEncoding(NamedTuple):
    """Literal metadata tokens followed by continuous content latents."""

    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    content_latents: torch.Tensor
    content_document_offsets: torch.Tensor
    metadata_rvq_fit_loss: torch.Tensor


class ContinuousSITEncoderAuxiliaryStates(NamedTuple):
    """Early and final packed states exposed to optional generic heads."""

    embedding_states: torch.Tensor
    final_states: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    content_indices: torch.Tensor
    block_mask: BlockMask


class ContinuousSITEncoderForward(NamedTuple):
    """Transport encoding plus non-transport states used during training."""

    encoding: ContinuousSITEncoding
    auxiliary_states: ContinuousSITEncoderAuxiliaryStates


class ContinuousSITEncoderExecutionLayout(NamedTuple):
    """Static packing and attention geometry for one ragged encoder packet."""

    metadata: PackedLiteralPrefixLayout
    projected_positions: torch.Tensor
    backbone: BlockMask


class ContinuousSITEncoder(nn.Module):
    """Encode spectral patches in scale-major, Morton-minor causal order."""

    def __init__(
        self,
        config: ContinuousSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.patch_embeddings = (
            nn.ModuleList(
                tuple(
                    nn.Linear(
                        patch_dimension,
                        config.hidden_dim,
                        bias=config.projection_bias,
                        **factory,
                    )
                    for patch_dimension in config.patch_dimensions
                )
            )
            if config.projection_factorization is None
            and config.independent_projection is None
            and config.tied_projection is None
            else None
        )
        self.metadata_rvq = IntegerMetadataRVQ(
            config.metadata_rvq,
            device=device,
            dtype=config.metadata_rvq_dtype,
        )
        self.metadata_embedding = PackedLiteralPrefixEmbedding(
            PackedLiteralPrefixEmbeddingConfig(
                vocabulary_size=(
                    self.metadata_rvq.token_layout.vocabulary_limit
                    + METADATA_HEADER_DIGIT_VOCABULARY
                ),
                hidden_dim=config.hidden_dim,
            ),
            device=device,
            dtype=dtype,
        )
        self.factorized_patch_embeddings = (
            None
            if config.projection_factorization is None
            else SharedBasisInputProjectionBank(
                config.patch_dimensions,
                config.hidden_dim,
                config.projection_factorization,
                device=device,
                dtype=dtype,
            )
        )
        self.independent_patch_embeddings = (
            None
            if config.independent_projection is None
            else IndependentInputProjectionBank(
                config.patch_dimensions,
                config.hidden_dim,
                config.independent_projection,
                device=device,
                dtype=dtype,
            )
        )
        self.tied_patch_embeddings = (
            None
            if config.tied_projection is None
            else TiedInputProjectionBank(
                config.patch_dimensions,
                config.hidden_dim,
                config.tied_projection,
                device=device,
                dtype=dtype,
            )
        )
        self.backbone = PackedCausalTransformer(
            config.encoder_backbone,
            device=device,
            dtype=dtype,
        )
        self.dense_backbone_workspace = None
        self.latent_projection = ConfiguredProjection(
            config.hidden_dim,
            config.latent_dim,
            config.encoder_backbone.projection,
            seed_offset=10000,
            device=device,
            dtype=dtype,
        )
        self.config = config

    def allocate_dense_execution_workspace_(
        self,
        row_capacity: int,
        device: torch.device | str,
    ) -> None:
        """Bind reference-only dense storage after complete model binding."""

        self.dense_backbone_workspace = self.backbone.allocate_execution_workspace(
            row_capacity=row_capacity,
            device=device,
        )

    def forward(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> ContinuousSITEncoding:
        return self.forward_with_auxiliary(encoder_tensors).encoding

    def forward_with_auxiliary(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> ContinuousSITEncoderForward:
        return self.forward_with_tokenized_metadata(
            encoder_tensors,
            self.tokenize_metadata(encoder_tensors),
        )

    def tokenize_metadata(
        self,
        encoder_tensors: EncoderTensorPacket,
    ) -> PackedIntegerMetadataTokens:
        """Encode the short literal frame outside repeated trunk execution."""

        (
            _scale_values,
            _content_document_offsets,
            _scale_sequence_indices,
            metadata_rvq_values,
            metadata_rvq_document_row_offsets,
        ) = encoder_tensors
        metadata_rows = PackedIntegerDescriptorRows(
            values=metadata_rvq_values,
            document_row_offsets=metadata_rvq_document_row_offsets,
        )
        return self.tokenize_metadata_rows(metadata_rows)

    def tokenize_metadata_rows(
        self,
        metadata_rows: PackedIntegerDescriptorRows,
        residual_emission: torch.Tensor | None = None,
    ) -> PackedIntegerMetadataTokens:
        """Encode an already packed descriptor with the configured rate law.

        With ``residual_emission`` given, flagged rows are framed header
        rows (geometry/ordering-law, recipe operands, gauge pose): they
        are emitted as CONSTANT-LENGTH base-256 digit literals in the
        reserved header vocabulary — exactly invertible, zero learned
        stages, constant token count per row (a prefix-machinery
        invariant) — while unflagged rows keep the learned RVQ grammar.
        Auxiliary packet fields (row starts/ends, stage indices) retain
        the RVQ part's tensors; nothing in the sparse path consumes
        them.
        """

        if residual_emission is None:
            metadata_stage_counts = (
                self._rate_adaptive_metadata_stage_counts(metadata_rows)
                if self.config.metadata_rvq_rate_adaptive_stages
                else torch.full(
                    (metadata_rows.values.shape[0],),
                    self.config.metadata_rvq_stage_count,
                    dtype=torch.int64,
                    device=metadata_rows.values.device,
                )
            )
            return self.metadata_rvq(
                metadata_rows,
                metadata_stage_counts,
                torch.full(
                    (metadata_rows.values.shape[0],),
                    self.config.metadata_rvq_emit_exact_residual,
                    dtype=torch.bool,
                    device=metadata_rows.values.device,
                ),
            )

        values = metadata_rows.values
        device = values.device
        flags = residual_emission.to(device=device, dtype=torch.bool)
        offsets = metadata_rows.document_row_offsets
        documents = offsets.shape[0] - 1
        total_rows = values.shape[0]
        rows_per_document = total_rows // max(documents, 1)
        flags_matrix = flags.reshape(documents, rows_per_document)
        # Constant per-document row plan is required (framing invariant).
        learned_per_document = int((~flags_matrix[0]).sum())
        header_per_document = rows_per_document - learned_per_document

        learned_rows = PackedIntegerDescriptorRows(
            values=values.reshape(documents, rows_per_document, -1)[
                :, :learned_per_document
            ].reshape(documents * learned_per_document, -1),
            document_row_offsets=torch.arange(
                documents + 1, dtype=torch.int64, device=device
            )
            * learned_per_document,
        )
        learned_stage_counts = torch.full(
            (learned_rows.values.shape[0],),
            self.config.metadata_rvq_stage_count,
            dtype=torch.int64,
            device=device,
        )
        rvq = self.metadata_rvq(
            learned_rows,
            learned_stage_counts,
            torch.full(
                (learned_rows.values.shape[0],),
                self.config.metadata_rvq_emit_exact_residual,
                dtype=torch.bool,
                device=device,
            ),
        )

        header_values = values.reshape(documents, rows_per_document, -1)[
            :, learned_per_document:
        ].reshape(documents * header_per_document, -1)
        header_tokens = metadata_header_digit_tokens(
            header_values,
            self.metadata_rvq.token_layout.vocabulary_limit,
        ).reshape(documents, -1)

        rvq_counts = rvq.document_token_offsets.diff()
        rvq_capacity = int(rvq.token_ids.shape[0] // max(documents, 1))
        rvq_tokens = rvq.token_ids.reshape(documents, rvq_capacity)
        merged = torch.cat((rvq_tokens, header_tokens), dim=1)
        merged_ids = merged.reshape(-1)
        per_document = merged.shape[1]
        merged_offsets = torch.arange(
            documents + 1, dtype=torch.int64, device=device
        ) * per_document

        decoded = values.to(rvq.decoded_values.dtype).clone()
        decoded.reshape(documents, rows_per_document, -1)[
            :, :learned_per_document
        ] = rvq.decoded_values.reshape(
            documents, learned_per_document, -1
        )
        return PackedIntegerMetadataTokens(
            token_ids=merged_ids,
            document_token_offsets=merged_offsets,
            row_token_starts=rvq.row_token_starts,
            row_token_ends=rvq.row_token_ends,
            stage_indices=rvq.stage_indices,
            stage_counts=rvq.stage_counts,
            codebook_fit_loss=rvq.codebook_fit_loss,
            decoded_values=decoded,
        )

    def _rate_adaptive_metadata_stage_counts(
        self,
        metadata_rows: PackedIntegerDescriptorRows,
    ) -> torch.Tensor:
        """Use a learned stage only when it shortens the exact row stream."""

        row_lengths = []
        with torch.no_grad():
            for stage_count in range(
                self.config.metadata_rvq_stage_count + 1
            ):
                candidate = self.metadata_rvq(
                    metadata_rows,
                    torch.full(
                        (metadata_rows.values.shape[0],),
                        stage_count,
                        dtype=torch.int64,
                        device=metadata_rows.values.device,
                    ),
                    torch.full(
                        (metadata_rows.values.shape[0],),
                        self.config.metadata_rvq_emit_exact_residual,
                        dtype=torch.bool,
                        device=metadata_rows.values.device,
                    ),
                )
                row_lengths.append(
                    candidate.row_token_ends
                    - candidate.row_token_starts
                )
        return torch.stack(tuple(row_lengths), dim=-1).argmin(dim=-1)

    def initialize_metadata_rvq_from_rows_(
        self,
        metadata_rvq_values: torch.Tensor,
    ) -> None:
        """Seed exact row atoms so random padding never becomes metadata."""

        if not self.config.metadata_rvq_data_supported_initialization:
            return
        codebooks = self.metadata_rvq.codebooks
        unique_rows = torch.unique(
            metadata_rvq_values,
            dim=0,
        ).to(
                device=codebooks[0].device,
                dtype=codebooks[0].dtype,
        )
        with torch.no_grad():
            for codebook in codebooks:
                codebook.zero_()
            copied = min(unique_rows.shape[0], codebooks[0].shape[0])
            codebooks[0][:copied].copy_(unique_rows[:copied])

    def forward_with_tokenized_metadata(
        self,
        encoder_tensors: EncoderTensorPacket,
        metadata_tokens: PackedIntegerMetadataTokens,
    ) -> ContinuousSITEncoderForward:
        """Run the coefficient encoder from an exact literal metadata frame."""

        return self.forward_with_prepared_metadata(
            encoder_tensors,
            metadata_tokens,
            self.prepare_tokenized_metadata_layout(
                encoder_tensors,
                metadata_tokens,
            ),
        )

    def prepare_tokenized_metadata_layout(
        self,
        encoder_tensors: EncoderTensorPacket,
        metadata_tokens: PackedIntegerMetadataTokens,
    ) -> PackedLiteralPrefixLayout:
        """Prepare dynamic literal/content interleave geometry once."""

        return prepare_packed_literal_prefix_layout(
            metadata_tokens.document_token_offsets,
            encoder_tensors[1],
        )

    def forward_with_prepared_metadata(
        self,
        encoder_tensors: EncoderTensorPacket,
        metadata_tokens: PackedIntegerMetadataTokens,
        metadata_layout: PackedLiteralPrefixLayout,
    ) -> ContinuousSITEncoderForward:
        """Run only learned coefficient operations on prepared packing."""

        return self.forward_with_prepared_execution(
            encoder_tensors,
            metadata_tokens,
            self.prepare_execution_layout(
                encoder_tensors,
                metadata_layout,
            ),
        )

    def prepare_execution_layout(
        self,
        encoder_tensors: EncoderTensorPacket,
        metadata_layout: PackedLiteralPrefixLayout,
    ) -> ContinuousSITEncoderExecutionLayout:
        """Prepare all packet-dependent packing and causal geometry once."""

        return self.prepare_content_execution_layout(
            encoder_tensors[2],
            metadata_layout,
        )

    def prepare_content_execution_layout(
        self,
        scale_sequence_indices: tuple[torch.Tensor, ...],
        metadata_layout: PackedLiteralPrefixLayout,
    ) -> ContinuousSITEncoderExecutionLayout:
        """Prepare causal geometry for an already selected content stream."""

        document_ids = counted_document_ids(
            metadata_layout.document_offsets,
            metadata_layout.local_ordinals.shape[0],
        )
        backbone = build_sparse_packed_local_causal_block_mask(
            document_offsets=metadata_layout.document_offsets,
            document_ids=document_ids,
            positions=metadata_layout.local_ordinals,
            local_window=self.backbone.config.context_length,
        )
        return ContinuousSITEncoderExecutionLayout(
            metadata=metadata_layout,
            projected_positions=torch.cat(scale_sequence_indices, dim=0),
            backbone=backbone,
        )

    def project_content_rows(
        self,
        scale_values: tuple[torch.Tensor, ...],
        scale_sequence_indices: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """Embed every authoritative coefficient row before optional routing."""

        projected = self.project_scale_values(scale_values)
        projected_rows = torch.cat(projected, dim=0)
        return projected_rows.new_empty(
            projected_rows.shape[0],
            self.config.hidden_dim,
        ).index_copy(
            0,
            torch.cat(scale_sequence_indices, dim=0),
            projected_rows,
        )

    def project_scale_values(
        self,
        scale_values: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        """Apply the configured coefficient embedding bank by semantic type.

        Sparse/open-depth callers use this boundary too.  They must not reach
        into one concrete bank representation: dense, factorized, independent
        2:4, and tied banks all implement the same coefficient-row operation.
        """

        if len(scale_values) != len(self.config.patch_dimensions):
            raise ValueError(
                "coefficient embedding received "
                f"{len(scale_values)} types for "
                f"{len(self.config.patch_dimensions)} configured projections"
            )
        return (
            tuple(
                projection(values)
                for projection, values in zip(
                    self.patch_embeddings,
                    scale_values,
                    strict=True,
                )
            )
            if self.factorized_patch_embeddings is None
            and self.independent_patch_embeddings is None
            and self.tied_patch_embeddings is None
            else (
                self.factorized_patch_embeddings(scale_values)
                if self.factorized_patch_embeddings is not None
                else (
                    self.independent_patch_embeddings(scale_values)
                    if self.independent_patch_embeddings is not None
                    else self.tied_patch_embeddings(scale_values)
                )
            )
        )

    @property
    def coefficient_projection_dtype(self) -> torch.dtype:
        """Public operand dtype of the configured coefficient embedding bank."""

        return self.metadata_embedding.embedding.weight.dtype

    @property
    def maximum_single_row_metadata_token_count(self) -> int:
        """Return the configured metadata carrier width for one document."""

        if self.config.metadata_rvq_emit_exact_residual:
            return self.metadata_rvq.maximum_single_row_document_token_count
        return 4 + self.config.metadata_rvq_stage_count

    # Framed header rows (geometry/recipe/gauge) carry at most this many
    # populated coordinates; capacity is their exact-literal worst case,
    # not the full descriptor-width grammar bound.
    METADATA_HEADER_ROW_PAYLOAD_COORDINATES = 8

    @property
    def metadata_exact_row_token_capacity(self) -> int:
        """Exact-literal capacity for one framed header row (0 stages)."""

        config = self.metadata_rvq.config
        payload = self.METADATA_HEADER_ROW_PAYLOAD_COORDINATES
        return (
            5
            + payload * config.exact_coordinate_max_digits
            + payload * config.exact_residual_max_digits
        )

    def project_counted_sparse_rows(
        self,
        workspace: CountedCoefficientProjectionWorkspace,
        *,
        values: torch.Tensor,
        value_source_positions: torch.Tensor | None = None,
        value_source_present: torch.Tensor | None = None,
        valid_counts: torch.Tensor,
        document_ids: torch.Tensor,
        scale_ids: torch.Tensor,
        document_scale_input_scales: torch.Tensor,
        source_to_sequence: torch.Tensor,
        scale_offsets: torch.Tensor,
        logical_row_count: torch.Tensor,
        source_index_base: int = 0,
    ) -> torch.Tensor:
        """Project the two contiguous scale classes under device terminals."""

        operands, terminals = prepare_counted_coefficient_projection_operands(
            workspace,
            values=values,
            value_source_positions=value_source_positions,
            value_source_present=value_source_present,
            valid_counts=valid_counts,
            document_ids=document_ids,
            scale_ids=scale_ids,
            document_scale_input_scales=document_scale_input_scales,
            scale_offsets=scale_offsets,
            logical_row_count=logical_row_count,
        )
        coarse, detail = (
            self.independent_patch_embeddings.forward_with_terminal_offsets(
                operands,
                terminals,
            )
        )
        return scatter_counted_projected_rows(
            workspace,
            coarse,
            detail,
            source_to_sequence=source_to_sequence,
            scale_offsets=scale_offsets,
            detail_count=workspace.detail_count,
            logical_row_count=logical_row_count,
            source_index_base=source_index_base,
        )

    def forward_projected_content(
        self,
        content_states: torch.Tensor,
        content_document_offsets: torch.Tensor,
        scale_sequence_indices: tuple[torch.Tensor, ...],
        metadata_tokens: PackedIntegerMetadataTokens,
    ) -> ContinuousSITEncoderForward:
        """Run the encoder trunk on a selected packed content subsequence."""

        metadata_layout = prepare_packed_literal_prefix_layout(
            metadata_tokens.document_token_offsets,
            content_document_offsets,
        )
        return self.forward_projected_content_prepared(
            content_states,
            content_document_offsets,
            metadata_tokens,
            self.prepare_content_execution_layout(
                scale_sequence_indices,
                metadata_layout,
            ),
        )

    def forward_projected_content_prepared(
        self,
        content_states: torch.Tensor,
        content_document_offsets: torch.Tensor,
        metadata_tokens: PackedIntegerMetadataTokens,
        execution_layout: ContinuousSITEncoderExecutionLayout,
    ) -> ContinuousSITEncoderForward:
        """Run learned trunk operations on already embedded content rows."""

        metadata_token_count = execution_layout.metadata.literal_positions.shape[0]
        packed = self.metadata_embedding.forward_prepared(
            metadata_tokens.token_ids[:metadata_token_count],
            content_states,
            execution_layout.metadata,
        )
        return self.forward_packed_content_prepared(
            packed,
            content_document_offsets,
            metadata_tokens,
            execution_layout,
        )

    def forward_packed_content_prepared(
        self,
        packed: PackedLiteralPrefixEmbeddingResult,
        content_document_offsets: torch.Tensor,
        metadata_tokens: PackedIntegerMetadataTokens,
        execution_layout: ContinuousSITEncoderExecutionLayout,
    ) -> ContinuousSITEncoderForward:
        """Run the accepted trunk on an explicitly in-channel prefix."""

        hidden = self.backbone(
            packed.values,
            packed.local_ordinals,
            execution_layout.backbone,
            packed.document_offsets[-1].to(torch.int32),
            self.dense_backbone_workspace,
        )
        encoding = ContinuousSITEncoding(
            metadata_token_ids=metadata_tokens.token_ids[
                : packed.literal_positions.shape[0]
            ],
            metadata_document_offsets=(
                metadata_tokens.document_token_offsets
            ),
            content_latents=self.latent_projection(
                hidden.index_select(0, packed.continuous_positions)
            ),
            content_document_offsets=content_document_offsets,
            metadata_rvq_fit_loss=metadata_tokens.codebook_fit_loss,
        )
        return ContinuousSITEncoderForward(
            encoding=encoding,
            auxiliary_states=ContinuousSITEncoderAuxiliaryStates(
                embedding_states=packed.values,
                final_states=hidden,
                document_offsets=packed.document_offsets,
                positions=packed.local_ordinals,
                content_indices=packed.continuous_positions,
                block_mask=execution_layout.backbone,
            ),
        )

    def forward_with_prepared_execution(
        self,
        encoder_tensors: EncoderTensorPacket,
        metadata_tokens: PackedIntegerMetadataTokens,
        execution_layout: ContinuousSITEncoderExecutionLayout,
    ) -> ContinuousSITEncoderForward:
        """Run learned coefficient operations against prepared packet geometry."""

        (
            scale_values,
            content_document_offsets,
            scale_sequence_indices,
            _metadata_rvq_values,
            _metadata_rvq_document_row_offsets,
        ) = encoder_tensors
        return self.forward_projected_content_prepared(
            self.project_content_rows(
                scale_values,
                scale_sequence_indices,
            ),
            content_document_offsets,
            metadata_tokens,
            execution_layout,
        )


__all__ = [
    "ContinuousSITEncoder",
    "ContinuousSITEncoderAuxiliaryStates",
    "ContinuousSITEncoderExecutionLayout",
    "ContinuousSITEncoderForward",
    "ContinuousSITEncoding",
]
