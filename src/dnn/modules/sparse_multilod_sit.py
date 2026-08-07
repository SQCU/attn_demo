"""One-row/one-token SIT execution over sparse multi-LOD coefficient trees."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerMetadataTokens,
)
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixInput,
)

from src.data.sparse_multilod import (
    SparseCoefficientRows,
    SparseTreeRoute,
    SparseTreeExecution,
    prepare_sparse_tree_execution,
)
from src.data.sparse_multilod_autoencoding import PreparedSparseMultiLOD
from src.data.sparse_multilod_autoencoding import (
    sparse_scale_input_scales_from_metadata_rows,
)

from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_decoder import (
    ContinuousSITDecoder,
)
from .spectral_image_tokenizer_encoder import (
    ContinuousSITEncoder,
    ContinuousSITEncoderAuxiliaryStates,
    ContinuousSITEncoding,
)
from .sparse_tree_route_codec import (
    SPARSE_INTEGER_ADDRESS_BITS,
    SparseTreeRouteCode,
    SparseTreeRouteCodec,
    SparseTreeRouteCodecConfig,
    SparseTreeRouteDecodeState,
)


class SparseMultiLODEncoding(NamedTuple):
    """Public metadata, exact sparse route operands, and one latent per row."""

    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    content_latents: torch.Tensor
    content_document_offsets: torch.Tensor
    tree_route_code: SparseTreeRouteCode
    metadata_rvq_fit_loss: torch.Tensor
    route_fit_loss: torch.Tensor
    route_accuracy: torch.Tensor
    route_exception_count: torch.Tensor


class SparseMultiLODEncoderForward(NamedTuple):
    """Sparse encoding plus states and causal successor-mask predictions."""

    encoding: SparseMultiLODEncoding
    auxiliary_states: ContinuousSITEncoderAuxiliaryStates
    successor_logits: torch.Tensor
    successor_targets: torch.Tensor


class SparseMultiLODDecoding(NamedTuple):
    """Coefficient rows emitted at exact route-derived addresses."""

    scale_values: tuple[torch.Tensor, ...]
    scale_ordinals: tuple[torch.Tensor, ...]
    scale_document_offsets: tuple[torch.Tensor, ...]
    states: torch.Tensor


class SparseMultiLODOutput(NamedTuple):
    encoding: SparseMultiLODEncoding
    decoding: SparseMultiLODDecoding


class SparseMultiLODDecodeState(NamedTuple):
    """Public scale-stream continuation for one sparse image pack."""

    document_scale_input_scales: torch.Tensor
    route: SparseTreeRouteDecodeState
    scale_successor_masks: tuple[torch.Tensor, ...]
    scale_document_offsets: tuple[torch.Tensor, ...]


class SparseMultiLODDecodeExecutionShape(NamedTuple):
    """Teacher-known tensor extents, carrying no decoded semantic content."""

    scale_count: int
    root_row_count: int


@dataclass(frozen=True, slots=True)
class SparseMultiLODSITConfig:
    """Open-depth address and whole-document route-code dimensions."""

    frontier_hidden_dim: int
    frontier_prior_pseudocount: float
    route_codec: SparseTreeRouteCodecConfig


class SparseTreeAddressEmbedding(nn.Module):
    """Exact nonnegative int64 address features without a position table."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(
            2 * SPARSE_INTEGER_ADDRESS_BITS,
            hidden_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.register_buffer(
            "ordinal_shifts",
            torch.arange(
                SPARSE_INTEGER_ADDRESS_BITS,
                dtype=torch.int64,
                device=device,
            ),
        )
        self.register_buffer(
            "scale_shifts",
            torch.arange(
                SPARSE_INTEGER_ADDRESS_BITS,
                dtype=torch.int64,
                device=device,
            ),
        )

    def forward(
        self,
        scale_ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        ordinal_features = (
            ordinals[:, None]
            .bitwise_right_shift(self.ordinal_shifts[None, :])
            .bitwise_and(1)
        )
        scale_features = (
            scale_ids.to(torch.int64)[:, None]
            .bitwise_right_shift(self.scale_shifts[None, :])
            .bitwise_and(1)
        )
        features = torch.cat(
            (ordinal_features, scale_features),
            dim=-1,
        ).to(self.projection.weight.dtype)
        return self.projection(features.mul(2.0).sub(1.0))


class SparseFrontierEstimatorHead(nn.Module):
    """Shallow causal successor head over shared coefficient embeddings."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim, device=device, dtype=dtype),
            nn.Linear(input_dim, hidden_dim, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(hidden_dim, 16, device=device, dtype=dtype),
        )
        nn.init.normal_(
            self.network[-1].weight,
            mean=0.0,
            std=0.01 * hidden_dim**-0.5,
        )
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.network(states)

    def initialize_prior_(
        self,
        mask_counts: torch.Tensor,
        *,
        pseudocount: float,
    ) -> None:
        probabilities = (
            mask_counts.to(torch.float32) + float(pseudocount)
        )
        probabilities = probabilities / probabilities.sum()
        with torch.no_grad():
            self.network[-1].bias.copy_(
                probabilities.log().to(self.network[-1].bias)
            )


class SparseMultiLODContinuousSpectralImageTokenizer(nn.Module):
    """SIT whose learned tensor shapes depend on retained rows, never pixels."""

    def __init__(
        self,
        config: ContinuousSITConfig,
        sparse_config: SparseMultiLODSITConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = ContinuousSITEncoder(
            config,
            device=device,
            dtype=dtype,
        )
        self.decoder = ContinuousSITDecoder(
            config,
            device=device,
            dtype=dtype,
        )
        self.analysis_address_embedding = SparseTreeAddressEmbedding(
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.synthesis_address_embedding = SparseTreeAddressEmbedding(
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.route_codec = SparseTreeRouteCodec(
            sparse_config.route_codec,
            device=device,
            dtype=dtype,
        )
        self.analysis_route_projection = nn.Linear(
            sparse_config.route_codec.hidden_dim,
            config.hidden_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.synthesis_route_projection = nn.Linear(
            sparse_config.route_codec.hidden_dim,
            config.hidden_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.frontier_estimator = SparseFrontierEstimatorHead(
            config.hidden_dim,
            sparse_config.frontier_hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.config = config
        self.sparse_config = sparse_config

    def predict_frontier_successors(
        self,
        scale: int,
        rows: SparseCoefficientRows,
    ) -> torch.Tensor:
        """Predict only from currently visible sparse coefficient rows."""

        projections = self.encoder.patch_embeddings
        if projections is None:
            raise RuntimeError(
                "sparse frontier execution requires direct shared projections"
            )
        projection = projections[0 if scale == 0 else 1]
        values = rows.values.to(projection.weight.dtype)
        valid_scalars = rows.valid_counts.to(torch.float32).sum().clamp_min(1.0)
        scale_rms = values.float().square().sum().div(valid_scalars).sqrt()
        input_scale = scale_rms.clamp_min(
            torch.finfo(torch.float32).tiny
        ).reciprocal().to(values.dtype)
        scale_ids = torch.full(
            (rows.row_count,),
            scale,
            dtype=torch.int64,
            device=rows.ordinals.device,
        )
        states = projection(values * input_scale) + self.analysis_address_embedding(
            scale_ids,
            rows.ordinals,
        )
        return self.frontier_estimator(states)

    def initialize_frontier_estimator_from_mask_counts_(
        self,
        mask_counts: torch.Tensor,
    ) -> None:
        """Install the observed sparse-tree mask law before meta-sampling."""

        self.frontier_estimator.initialize_prior_(
            mask_counts,
            pseudocount=self.sparse_config.frontier_prior_pseudocount,
        )

    def initialize_route_codec_from_mask_counts_(
        self,
        mask_counts: torch.Tensor,
    ) -> None:
        """Install the observed sparse-tree law in the public route head."""

        self.route_codec.initialize_prior_(
            mask_counts,
            pseudocount=self.sparse_config.frontier_prior_pseudocount,
        )

    def prepare_compiled_execution_(
        self,
        *,
        maximum_documents: int | None = None,
    ) -> "SparseMultiLODContinuousSpectralImageTokenizer":
        self.encoder.prepare_compiled_execution_(
            maximum_documents=maximum_documents,
        )
        self.decoder.prepare_compiled_execution_(
            maximum_documents=maximum_documents,
        )
        return self

    def _tokenize_metadata(
        self,
        prepared: PreparedSparseMultiLOD,
    ) -> PackedIntegerMetadataTokens:
        """Emit a fixed learned RVQ prefix without coordinate residual tokens."""

        rows = prepared.metadata_rvq_rows
        stage_count = self.config.metadata_rvq_stage_count
        encoded = self.encoder.metadata_rvq(
            rows,
            torch.full(
                (rows.values.shape[0],),
                stage_count,
                dtype=torch.int64,
                device=rows.values.device,
            ),
        )
        layout = self.encoder.metadata_rvq.token_layout
        row_count = rows.values.shape[0]
        document_row_offsets = rows.document_row_offsets.to(torch.int64)
        document_count = document_row_offsets.shape[0] - 1
        rows_per_document = document_row_offsets.diff()
        row_document_ids = torch.repeat_interleave(
            torch.arange(
                document_count,
                dtype=torch.int64,
                device=rows.values.device,
            ),
            rows_per_document,
            output_size=row_count,
        )
        row_tokens = torch.cat(
            (
                torch.full(
                    (row_count, 1),
                    layout.row_begin,
                    dtype=torch.int64,
                    device=rows.values.device,
                ),
                encoded.stage_indices
                + self.encoder.metadata_rvq.stage_offsets[None, :],
                torch.full(
                    (row_count, 1),
                    layout.exact_begin,
                    dtype=torch.int64,
                    device=rows.values.device,
                ),
                torch.full(
                    (row_count, 1),
                    layout.row_end,
                    dtype=torch.int64,
                    device=rows.values.device,
                ),
            ),
            dim=1,
        )
        tokens_per_row = row_tokens.shape[1]
        flat_rows = row_tokens.reshape(-1)
        flat_document_ids = torch.repeat_interleave(
            row_document_ids,
            tokens_per_row,
            output_size=flat_rows.shape[0],
        )
        token_ids = torch.empty(
            flat_rows.shape[0] + 2 * document_count,
            dtype=torch.int64,
            device=rows.values.device,
        )
        flat_destinations = (
            torch.arange(
                flat_rows.shape[0],
                dtype=torch.int64,
                device=rows.values.device,
            )
            + 2 * flat_document_ids
            + 1
        )
        token_ids.index_copy_(0, flat_destinations, flat_rows)
        document_token_offsets = (
            document_row_offsets * tokens_per_row
            + 2 * torch.arange(
                document_count + 1,
                dtype=torch.int64,
                device=rows.values.device,
            )
        )
        token_ids.index_fill_(
            0,
            document_token_offsets[:-1],
            layout.document_begin,
        )
        token_ids.index_fill_(
            0,
            document_token_offsets[1:] - 1,
            layout.document_end,
        )
        row_token_starts = (
            torch.arange(
                row_count,
                dtype=torch.int64,
                device=rows.values.device,
            )
            * tokens_per_row
            + 2 * row_document_ids
            + 1
        )
        return PackedIntegerMetadataTokens(
            token_ids=token_ids,
            document_token_offsets=document_token_offsets,
            row_token_starts=row_token_starts,
            row_token_ends=row_token_starts + tokens_per_row,
            stage_indices=encoded.stage_indices,
            stage_counts=encoded.stage_counts,
            codebook_fit_loss=encoded.codebook_fit_loss,
        )

    def _project_rows(
        self,
        prepared: PreparedSparseMultiLOD,
        route_document_latents: torch.Tensor,
    ) -> torch.Tensor:
        tokens = prepared.coefficient_tokens
        projections = self.encoder.patch_embeddings
        projection_dtype = projections[0].weight.dtype
        normalized = tuple(
            values.to(projection_dtype) * scale.to(projection_dtype)
            for values, scale in zip(
                tokens.scale_values,
                tokens.scale_input_scales,
                strict=True,
            )
        )
        projected_by_scale = (
            projections[0](normalized[0]),
            *tuple(projections[1](values) for values in normalized[1:]),
        )
        projected_scale_major = torch.cat(projected_by_scale, dim=0)
        projected = projected_scale_major.new_empty(
            projected_scale_major.shape
        ).index_copy(
            0,
            torch.cat(tokens.scale_sequence_indices),
            projected_scale_major,
        )
        document_ids = torch.repeat_interleave(
            torch.arange(
                tokens.content_document_offsets.shape[0] - 1,
                dtype=torch.int64,
                device=projected.device,
            ),
            tokens.content_document_offsets.diff().to(torch.int64),
            output_size=projected.shape[0],
        )
        return (
            projected
            + self.analysis_address_embedding(
            tokens.sequence_scale_ids,
            tokens.sequence_ordinals,
            )
            + self.analysis_route_projection(
                route_document_latents
            ).index_select(0, document_ids)
        )

    def encode_with_auxiliary(
        self,
        prepared: PreparedSparseMultiLOD,
    ) -> SparseMultiLODEncoderForward:
        tokens = prepared.coefficient_tokens
        metadata = self._tokenize_metadata(prepared)
        route = self.route_codec.encode(
            tokens,
        )
        encoded = self.encoder.forward_projected_content(
            self._project_rows(prepared, route.document_latents),
            tokens.content_document_offsets,
            tokens.scale_sequence_indices,
            metadata,
        )
        public_encoding = SparseMultiLODEncoding(
            metadata_token_ids=encoded.encoding.metadata_token_ids,
            metadata_document_offsets=(
                encoded.encoding.metadata_document_offsets
            ),
            content_latents=encoded.encoding.content_latents,
            content_document_offsets=(
                encoded.encoding.content_document_offsets
            ),
            tree_route_code=route.code,
            metadata_rvq_fit_loss=(
                encoded.encoding.metadata_rvq_fit_loss
            ),
            route_fit_loss=route.fit_loss,
            route_accuracy=route.accuracy,
            route_exception_count=route.code.exception_operands.new_tensor(
                route.code.exception_operands.shape[0],
                dtype=torch.int64,
            ),
        )
        return SparseMultiLODEncoderForward(
            encoding=public_encoding,
            auxiliary_states=encoded.auxiliary_states,
            successor_logits=route.successor_logits,
            successor_targets=tokens.sequence_successor_masks.to(
                torch.int64
            ),
        )

    def encode(
        self,
        prepared: PreparedSparseMultiLOD,
    ) -> SparseMultiLODEncoding:
        return self.encode_with_auxiliary(prepared).encoding

    def _decoder_row_scales(
        self,
        scale_document_offsets: tuple[torch.Tensor, ...],
        scale_row_counts: tuple[int, ...],
        document_scale_input_scales: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        scales = []
        for scale, (offsets, row_count) in enumerate(zip(
            scale_document_offsets,
            scale_row_counts,
            strict=True,
        )):
            scales.append(
                document_scale_input_scales[:, scale]
                .repeat_interleave(
                    offsets.diff().to(torch.int64),
                    output_size=row_count,
                )[:, None]
            )
        return tuple(scales)

    def _decode_execution(
        self,
        encoding: SparseMultiLODEncoding,
        execution: SparseTreeExecution,
        document_scale_input_scales: torch.Tensor,
    ) -> SparseMultiLODDecoding:
        """Decode one already-lowered sparse execution without reparsing it."""

        route_document_latents = self.route_codec.decode_document_latents(
            encoding.tree_route_code
        )
        route_document_ids = torch.repeat_interleave(
            torch.arange(
                execution.content_document_offsets.shape[0] - 1,
                dtype=torch.int64,
                device=encoding.content_latents.device,
            ),
            execution.content_document_offsets.diff().to(torch.int64),
            output_size=encoding.content_latents.shape[0],
        )
        content_states = self.decoder.latent_embedding(
            encoding.content_latents
        ) + self.synthesis_address_embedding(
            execution.sequence_scale_ids,
            execution.sequence_ordinals,
        ) + self.synthesis_route_projection(
            route_document_latents
        ).index_select(
            0,
            route_document_ids,
        )
        packed = self.decoder.metadata_embedding(
            PackedLiteralPrefixInput(
                literal_token_ids=encoding.metadata_token_ids,
                literal_document_offsets=(
                    encoding.metadata_document_offsets
                ),
                continuous_rows=content_states,
                continuous_document_offsets=(
                    execution.content_document_offsets
                ),
            )
        )
        content_indices = packed.continuous_positions
        approximation_indices = torch.cat(
            (
                packed.literal_positions,
                content_indices.index_select(
                    0,
                    execution.scale_sequence_indices[0],
                ),
            )
        )
        detail_indices = content_indices.index_select(
            0,
            torch.cat(execution.scale_sequence_indices[1:]),
        )
        hidden = self.decoder.backbone(
            packed.values,
            packed.document_offsets,
            approximation_indices,
            detail_indices,
            packed.local_ordinals,
            packed.literal_positions,
            None,
        )
        content_hidden = hidden.index_select(0, content_indices)
        row_scales = self._decoder_row_scales(
            execution.scale_document_offsets,
            tuple(values.shape[0] for values in execution.scale_ordinals),
            document_scale_input_scales,
        )
        normalized_values = (
            self.decoder.patch_outputs[0](
                content_hidden.index_select(
                    0,
                    execution.scale_sequence_indices[0],
                )
            ),
            *tuple(
                self.decoder.patch_outputs[1](
                    content_hidden.index_select(0, indices)
                )
                for indices in execution.scale_sequence_indices[1:]
            ),
        )
        return SparseMultiLODDecoding(
            scale_values=tuple(
                values / scale.to(values.dtype)
                for values, scale in zip(
                    normalized_values,
                    row_scales,
                    strict=True,
                )
            ),
            scale_ordinals=execution.scale_ordinals,
            scale_document_offsets=(
                execution.scale_document_offsets
            ),
            states=hidden,
        )

    def decode(
        self,
        encoding: SparseMultiLODEncoding,
        *,
        execution_shape: SparseMultiLODDecodeExecutionShape | None = None,
    ) -> SparseMultiLODDecoding:
        decoded_metadata = self.encoder.metadata_rvq.decode(
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
        )
        (
            document_scale_input_scales,
            root_capacities,
            document_scale_counts,
        ) = (
            sparse_scale_input_scales_from_metadata_rows(
                decoded_metadata,
                execution_scale_count=(
                    None
                    if execution_shape is None
                    else execution_shape.scale_count
                ),
            )
        )
        tree_route = self.route_codec.decode(
            encoding.tree_route_code,
            root_capacities=root_capacities,
            document_scale_counts=document_scale_counts,
            scale_count=document_scale_input_scales.shape[1],
            root_row_count=(
                None
                if execution_shape is None
                else execution_shape.root_row_count
            ),
        )
        execution = prepare_sparse_tree_execution(tree_route)
        return self._decode_execution(
            encoding,
            execution,
            document_scale_input_scales,
        )

    def decode_teacher_routed(
        self,
        encoding: SparseMultiLODEncoding,
        prepared: PreparedSparseMultiLOD,
    ) -> SparseMultiLODDecoding:
        """Train synthesis before the learned structural channel is trusted.

        Coefficient addresses come from the sampled ground-truth execution
        tree.  Normalization still comes through the decoded metadata atoms,
        and ``encode_with_auxiliary`` still optimizes both metadata RVQ fit and
        public route likelihood.  No teacher structure enters public decode.
        """

        decoded_metadata = self.encoder.metadata_rvq.decode(
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
        )
        document_scale_input_scales, _, _ = (
            sparse_scale_input_scales_from_metadata_rows(
                decoded_metadata,
                execution_scale_count=len(
                    prepared.coefficients.scales
                ),
            )
        )
        execution = prepare_sparse_tree_execution(prepared.tree_route)
        return self._decode_execution(
            encoding,
            execution,
            document_scale_input_scales,
        )

    def begin_decode(
        self,
        encoding: SparseMultiLODEncoding,
        *,
        execution_shape: SparseMultiLODDecodeExecutionShape | None = None,
    ) -> SparseMultiLODDecodeState:
        """Parse the learned image code and expose its first sparse frontier."""

        decoded_metadata = self.encoder.metadata_rvq.decode(
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
        )
        (
            document_scale_input_scales,
            root_capacities,
            document_scale_counts,
        ) = sparse_scale_input_scales_from_metadata_rows(
            decoded_metadata,
            execution_scale_count=(
                None
                if execution_shape is None
                else execution_shape.scale_count
            ),
        )
        return SparseMultiLODDecodeState(
            document_scale_input_scales=document_scale_input_scales,
            route=self.route_codec.begin_decode(
                encoding.tree_route_code,
                root_capacities=root_capacities,
                document_scale_counts=document_scale_counts,
                scale_count=document_scale_input_scales.shape[1],
                root_row_count=(
                    None
                    if execution_shape is None
                    else execution_shape.root_row_count
                ),
            ),
            scale_successor_masks=(),
            scale_document_offsets=(),
        )

    @staticmethod
    def _prefix_encoding(
        encoding: SparseMultiLODEncoding,
        execution: SparseTreeExecution,
    ) -> SparseMultiLODEncoding:
        prefix_counts = execution.content_document_offsets.diff().to(
            torch.int64
        )
        documents = prefix_counts.shape[0]
        prefix_row_count = execution.sequence_ordinals.shape[0]
        document_ids = torch.repeat_interleave(
            torch.arange(
                documents,
                dtype=torch.int64,
                device=prefix_counts.device,
            ),
            prefix_counts,
            output_size=prefix_row_count,
        )
        local_ordinals = torch.arange(
            prefix_row_count,
            dtype=torch.int64,
            device=prefix_counts.device,
        ) - torch.repeat_interleave(
            execution.content_document_offsets[:-1],
            prefix_counts,
            output_size=prefix_row_count,
        )
        source_positions = encoding.content_document_offsets[:-1].index_select(
            0,
            document_ids,
        ) + local_ordinals
        return encoding._replace(
            content_latents=encoding.content_latents.index_select(
                0,
                source_positions,
            ),
            content_document_offsets=execution.content_document_offsets,
        )

    def decode_next_scale(
        self,
        encoding: SparseMultiLODEncoding,
        state: SparseMultiLODDecodeState,
    ) -> tuple[SparseMultiLODDecoding, SparseMultiLODDecodeState]:
        """Extend inference by one scale without expanding future addresses."""

        decoded_scale, route_state = self.route_codec.decode_next_scale(
            encoding.tree_route_code,
            state.route,
        )
        next_state = state._replace(
            route=route_state,
            scale_successor_masks=(
                *state.scale_successor_masks,
                decoded_scale.successor_masks,
            ),
            scale_document_offsets=(
                *state.scale_document_offsets,
                decoded_scale.document_offsets,
            ),
        )
        route = SparseTreeRoute(
            scale_successor_masks=next_state.scale_successor_masks,
            scale_document_offsets=next_state.scale_document_offsets,
            root_capacities=route_state.root_capacities,
        )
        execution = prepare_sparse_tree_execution(route)
        return (
            self._decode_execution(
                self._prefix_encoding(encoding, execution),
                execution,
                state.document_scale_input_scales,
            ),
            next_state,
        )

    def forward(
        self,
        prepared: PreparedSparseMultiLOD,
    ) -> SparseMultiLODOutput:
        encoding = self.encode(prepared)
        return SparseMultiLODOutput(
            encoding=encoding,
            decoding=self.decode_teacher_routed(
                encoding,
                prepared,
            ),
        )

    def initialize_metadata_rvq_from_rows_(
        self,
        metadata_rvq_values: torch.Tensor,
    ) -> None:
        self.encoder.initialize_metadata_rvq_from_rows_(metadata_rvq_values)

    def update_sparse_router_bias_(self) -> None:
        self.encoder.update_sparse_router_bias_()
        self.decoder.update_sparse_router_bias_()

    def refresh_low_precision_training_state_(self) -> None:
        self.encoder.refresh_low_precision_training_state_()
        self.decoder.refresh_low_precision_training_state_()


__all__ = [
    "SparseMultiLODContinuousSpectralImageTokenizer",
    "SparseMultiLODDecodeState",
    "SparseMultiLODDecodeExecutionShape",
    "SparseMultiLODDecoding",
    "SparseMultiLODEncoderForward",
    "SparseMultiLODEncoding",
    "SparseMultiLODOutput",
    "SparseMultiLODSITConfig",
    "SparseFrontierEstimatorHead",
    "SparseTreeAddressEmbedding",
]
