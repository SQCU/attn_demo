"""Continuous SIT decoder with scale-major, Morton-minor causality."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.factorized_projection import (
    ConfiguredLatentEmbedding,
    FactorizedProjectionRegularization,
    IndependentOutputProjectionBank,
    SharedBasisOutputProjectionBank,
    TiedOutputProjectionBank,
)
from de_fault_transformer.human_sand_execution import HumanSandExecutionWorkspace
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixEmbedding,
    PackedLiteralPrefixEmbeddingConfig,
    PackedLiteralPrefixEmbeddingResult,
    PackedLiteralPrefixInput,
)
from de_fault_transformer.integer_metadata_rvq import (
    IntegerMetadataRVQTokenLayout,
)

from src.data import DecoderExecutionTensorPacket

from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_encoder import ContinuousSITEncoding
from .spectral_image_tokenizer_transformer import (
    PackedCausalTransformer,
)
from .sparse_packed_attention import build_sparse_packed_local_causal_block_mask
from .counted_coefficient_outputs_triton import (
    CountedCoefficientOutputWorkspace,
    prepare_counted_decoder_hidden_operands,
    publish_counted_decoder_values,
)


class ContinuousSITDecoding(NamedTuple):
    """Scale-separated reconstructed coefficient patches."""

    scale_values: tuple[torch.Tensor, ...]
    states: torch.Tensor
    block_mask: BlockMask


class ContinuousSITDecoder(nn.Module):
    """Decode each continuous token to its corresponding spectral patch."""

    def __init__(
        self,
        config: ContinuousSITConfig,
        *,
        human_sand_workspace: HumanSandExecutionWorkspace,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.latent_embedding = ConfiguredLatentEmbedding(
            config.latent_dim,
            config.hidden_dim,
            config.decoder_backbone.projection,
            seed_offset=10000,
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        metadata_layout = IntegerMetadataRVQTokenLayout.from_config(
            config.metadata_rvq
        )
        self.metadata_embedding = PackedLiteralPrefixEmbedding(
            PackedLiteralPrefixEmbeddingConfig(
                vocabulary_size=metadata_layout.vocabulary_limit,
                hidden_dim=config.hidden_dim,
            ),
            device=device,
            dtype=dtype,
        )
        self.backbone = PackedCausalTransformer(
            config.decoder_backbone,
            human_sand_workspace=human_sand_workspace,
            device=device,
            dtype=dtype,
        )
        self.dense_backbone_workspace = (
            self.backbone.allocate_execution_workspace(
                row_capacity=config.decoder_backbone.context_length,
                device=device,
            )
        )
        self.patch_outputs = (
            nn.ModuleList(
                tuple(
                    nn.Linear(
                        config.hidden_dim,
                        patch_dimension,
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
        self.factorized_patch_outputs = (
            None
            if config.projection_factorization is None
            else SharedBasisOutputProjectionBank(
                config.hidden_dim,
                config.patch_dimensions,
                config.projection_factorization,
                device=device,
                dtype=dtype,
            )
        )
        self.independent_patch_outputs = (
            None
            if config.independent_projection is None
            else IndependentOutputProjectionBank(
                config.hidden_dim,
                config.patch_dimensions,
                config.independent_projection,
                device=device,
                dtype=dtype,
            )
        )
        self.tied_patch_outputs = (
            None
            if config.tied_projection is None
            else TiedOutputProjectionBank(
                config.hidden_dim,
                config.patch_dimensions,
                config.tied_projection,
                device=device,
                dtype=dtype,
            )
        )
        self.config = config

    def projection_regularization(
        self,
    ) -> FactorizedProjectionRegularization:
        if self.factorized_patch_outputs is not None:
            return self.factorized_patch_outputs.projection_regularization()
        if self.independent_patch_outputs is not None:
            return self.independent_patch_outputs.projection_regularization()
        if self.tied_patch_outputs is not None:
            return self.tied_patch_outputs.projection_regularization()
        zero = self.latent_embedding.weight.new_zeros(
            (),
            dtype=torch.float32,
        )
        return FactorizedProjectionRegularization(
            total=zero,
            strips=zero,
            bases=zero,
        )

    def forward(
        self,
        encoding: ContinuousSITEncoding,
        decoder_tensors: DecoderExecutionTensorPacket,
    ) -> ContinuousSITDecoding:
        (
            _document_offsets,
            _positions,
            _content_state_indices,
            scale_sequence_indices,
        ) = decoder_tensors
        content_states = self.latent_embedding(encoding.content_latents)
        packed = self.metadata_embedding(
            PackedLiteralPrefixInput(
                literal_token_ids=encoding.metadata_token_ids,
                literal_document_offsets=(
                    encoding.metadata_document_offsets
                ),
                continuous_rows=content_states,
                continuous_document_offsets=(
                    encoding.content_document_offsets
                ),
            )
        )
        return self.forward_packed_content(
            packed,
            scale_sequence_indices,
        )

    def forward_packed_content(
        self,
        packed: PackedLiteralPrefixEmbeddingResult,
        scale_sequence_indices: tuple[torch.Tensor, ...],
    ) -> ContinuousSITDecoding:
        """Run the accepted decoder from an explicit in-channel prefix."""

        content_state_indices = packed.continuous_positions
        document_counts = packed.document_offsets.diff().to(torch.int64)
        document_ids = torch.repeat_interleave(
            torch.arange(
                document_counts.shape[0],
                dtype=torch.int64,
                device=packed.values.device,
            ),
            document_counts,
            output_size=packed.values.shape[0],
        )
        block_mask = build_sparse_packed_local_causal_block_mask(
            document_offsets=packed.document_offsets,
            document_ids=document_ids,
            positions=packed.local_ordinals,
            local_window=self.backbone.config.context_length,
        )
        hidden = self.backbone(
            packed.values,
            packed.local_ordinals,
            block_mask,
            packed.document_offsets[-1],
            self.dense_backbone_workspace,
        )
        scale_values = self.project_content_rows(
            hidden.index_select(0, content_state_indices),
            scale_sequence_indices,
        )
        return ContinuousSITDecoding(
            scale_values=scale_values,
            states=hidden,
            block_mask=block_mask,
        )

    def project_content_rows(
        self,
        content_hidden: torch.Tensor,
        type_sequence_indices: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        """Apply the configured unembedding bank by coefficient type."""

        if len(type_sequence_indices) != len(self.config.patch_dimensions):
            raise ValueError(
                "coefficient unembedding received "
                f"{len(type_sequence_indices)} types for "
                f"{len(self.config.patch_dimensions)} configured projections"
            )
        return (
            tuple(
                output(content_hidden.index_select(0, indices))
                for output, indices in zip(
                    self.patch_outputs,
                    type_sequence_indices,
                    strict=True,
                )
            )
            if self.factorized_patch_outputs is None
            and self.independent_patch_outputs is None
            and self.tied_patch_outputs is None
            else (
                self.factorized_patch_outputs(
                    content_hidden,
                    type_sequence_indices,
                )
                if self.factorized_patch_outputs is not None
                else (
                    self.independent_patch_outputs(
                        content_hidden,
                        type_sequence_indices,
                    )
                    if self.independent_patch_outputs is not None
                    else self.tied_patch_outputs(
                        content_hidden,
                        type_sequence_indices,
                    )
                )
            )
        )

    def project_counted_sparse_rows(
        self,
        workspace: CountedCoefficientOutputWorkspace,
        hidden: torch.Tensor,
        *,
        source_to_sequence: torch.Tensor,
        document_ids: torch.Tensor,
        scale_ids: torch.Tensor,
        scale_offsets: torch.Tensor,
        logical_row_count: torch.Tensor,
        document_scale_input_scales: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project only live coarse/detail rows and retain route row order."""

        operands, terminals = prepare_counted_decoder_hidden_operands(
            workspace,
            hidden=hidden,
            source_to_sequence=source_to_sequence,
            scale_offsets=scale_offsets,
            logical_row_count=logical_row_count,
        )
        if self.independent_patch_outputs is None:
            raise RuntimeError(
                "counted sparse decoding requires the configured independent "
                "output projection bank"
            )
        coarse, detail = self.independent_patch_outputs.forward_with_terminal_offsets(
            operands,
            terminals,
        )
        return publish_counted_decoder_values(
            coarse,
            detail,
            document_ids=document_ids,
            scale_ids=scale_ids,
            scale_offsets=scale_offsets,
            logical_row_count=logical_row_count,
            document_scale_input_scales=document_scale_input_scales,
            workspace=workspace,
        )


__all__ = [
    "ContinuousSITDecoder",
    "ContinuousSITDecoding",
]
