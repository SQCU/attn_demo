"""One-row/one-token SIT execution over sparse multi-LOD coefficient trees."""

from typing import NamedTuple, cast

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.factorized_projection import ConfiguredProjection
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerMetadataTokens,
)
from de_fault_transformer.model_execution import bind_model_execution_
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixEmbeddingResult,
    PackedLiteralPrefixLayout,
)
from de_fault_transformer.counted_terminal import (
    counted_gather_rows,
    counted_prefix_interleave,
    counted_scatter_rows,
)

from src.data.sparse_multilod import (
    SparseTreeRoute,
    SparseTreeExecution,
)
from src.data.sparse_multilod_autoencoding import (
    SparseCoefficientAutoencodingBatch,
    sparse_haar_row_valid_counts_from_geometry,
)
from src.data.sparse_scale_normalization import (
    sparse_scale_input_scales_from_metadata_rows,
)
from src.data.sparse_coefficient_statistics import (
    selected_sparse_coefficient_statistics,
)
from src.data.sparse_ztc_field_statistics import (
    measure_sparse_ztc_critical_edges,
)
from src.data.sparse_policy_operands import SparsityOperands
from src.data.sparse_metadata_triton import (
    SparseScaleDecodeWorkspace,
    allocate_sparse_scale_decode_workspace,
)

from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
    allocate_counted_epsilon_ztc_field_rvq_workspace,
)
from .epsilon_ztc_field_types import (
    ContinuousEpsilonZTCField,
    EpsilonZTCFieldRVQCode,
    EpsilonZTCFieldRVQEncoding,
    EpsilonZTCFieldEstimate,
    PackedEpsilonZTCSequence,
)
from .epsilon_ztc_field_estimator import EpsilonZTCFieldEstimator
from .epsilon_ztc_sample_weighting import EpsilonZTCSampleWeighting
from src.data.epsilon_ztc_field import EpsilonZTCFieldTargets
from .epsilon_successor import (
    CountedEpsilonSuccessorSequence,
    EpsilonSuccessorPredictor,
    IndependentEpsilonSuccessorPredictions,
)
from .epsilon_ztc_route import (
    CountedEpsilonZTCRoute,
    sample_counted_epsilon_ztc_carrier,
)
from .epsilon_ztc_public_route import decode_counted_epsilon_ztc_public_route
from .counted_epsilon_ztc_publication import (
    capture_counted_epsilon_ztc_program,
)
from .counted_epsilon_ztc_route_workspace import (
    CountedEpsilonZTCRouteWorkspace,
    allocate_counted_epsilon_ztc_route_workspace,
)
from .counted_coefficient_operands_triton import (
    CountedCoefficientProjectionWorkspace,
    allocate_counted_coefficient_projection_workspace,
    channel_lane_capacity_from_detail_width,
)
from .counted_coefficient_outputs_triton import (
    CountedCoefficientOutputWorkspace,
    allocate_counted_coefficient_output_workspace,
)
from .sparse_multilod_indices_triton import (
    SparseMultiLODIndexWorkspace,
    allocate_sparse_multilod_index_workspace,
    select_transport_route_code,
)
from .sparse_route_address_select_join import (
    SparseRouteAddressSelectJoinWorkspace,
    allocate_sparse_route_address_select_join_workspace,
    sparse_route_address_select_join,
)
from .sparse_route_join_workspace import (
    SparseRouteJoinWorkspace,
    allocate_sparse_route_join_workspace,
)
from .sparse_route_latent_join import (
    sparse_route_latent_join,
)
from .sparse_route_target_join import (
    SparseRouteTargetJoin,
    SparseRouteTargetJoinWorkspace,
    sparse_route_target_join,
)
from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_decoder import (
    ContinuousSITDecoder,
)
from .spectral_image_tokenizer_encoder import (
    ContinuousSITEncoder,
)
from .spectral_image_tokenizer_transformer import (
    PackedCausalTransformerWorkspace,
)
from .sparse_packed_attention import (
    SparseAttentionBandTensors,
    build_sparse_packed_local_causal_block_mask_from_tensors,
)
from .sparse_encoder_layout_triton import (
    SparseEncoderPrefixLayouts,
    allocate_sparse_attention_band_tensors,
    allocate_sparse_encoder_prefix_tensors,
    compose_counted_positions,
    fill_sparse_attention_band_tensors,
    fill_sparse_encoder_prefix_tensors,
)


from .sparse_multilod_types import (
    CountedRouteSupervision,
    SparseMultiLODAuxiliaryStates,
    SparseMultiLODDecode,
    SparseMultiLODDecoding,
    SparseMultiLODEncoderExecutionLayout,
    SparseMultiLODEncoding,
    SparseMultiLODExecutionWorkspace,
    SparseMultiLODForward,
    SparseMultiLODGeometryHeader,
    SparseMultiLODOnPolicyTargets,
    SparseMultiLODSITConfig,
    _SparseBackboneExecution,
)
from .sparse_multilod_prefix import pack_causal_route_prefix, prepend_metadata_prefix

class ContinuousSpectralImageTokenizer(nn.Module):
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
        if config.epsilon_ztc_field is None:
            raise ValueError(
                "sparse multi-LOD execution requires one epsilon-ZTC "
                "estimator configuration"
            )
        self.a_epsilon_ztc_estimator = EpsilonZTCFieldEstimator(
            config.epsilon_ztc_field,
            input_dim=config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.b_epsilon_ztc_estimator = EpsilonZTCFieldEstimator(
            config.epsilon_ztc_field,
            input_dim=config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.epsilon_successor = (
            None
            if config.epsilon_successor is None
            else EpsilonSuccessorPredictor(
                config.epsilon_successor,
                input_dim=config.hidden_dim,
                device=device,
                dtype=dtype,
            )
        )
        field_config = config.epsilon_ztc_field
        # Stage-identity table only: token CONTENT enters through the
        # learned continuous dequant projection; no id byte is ever a
        # table index (docs/yagni-positional-doctrine.md).
        self.route_token_embedding = nn.Embedding(
            field_config.rvq_stage_count,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        if field_config.quantizer == "finite_scalar_residual":
            # Learned codebook for embedding the WHOLE token: the id's
            # arithmetic dequant (its continuous code vector) is projected
            # per stage into the hidden dimension, so the causal prefix
            # conditions on all configured id bits, not one byte of them.
            self.route_token_value_dims = (
                field_config.rvq_index_bits // 3
            )
            self.route_token_value_projection = nn.Parameter(
                torch.randn(
                    field_config.rvq_stage_count,
                    self.route_token_value_dims,
                    config.hidden_dim,
                    device=device,
                    dtype=torch.float32,
                )
                * self.route_token_value_dims**-0.5
            )
        else:
            self.route_token_value_projection = None
        self.config = config
        self.sparse_config = sparse_config
        self.sample_weighting = EpsilonZTCSampleWeighting(
            sparse_config.sample_weighting_function,
            sparse_config.sample_weighting_count_bounds,
            device=device,
        )
        bind_model_execution_(self)

    def _allocate_execution_layout(
        self,
        reference: torch.Tensor,
        *,
        row_capacity: int,
        document_capacity: int,
        metadata_token_capacity_per_document: int,
        backbone_context_length: int,
        field_context_length: int,
    ) -> SparseMultiLODEncoderExecutionLayout:
        prefixes = allocate_sparse_encoder_prefix_tensors(
            reference,
            content_row_count=row_capacity,
            document_count=document_capacity,
            route_rows_per_document=(
                self.config.epsilon_ztc_field.rvq_stage_count
            ),
            metadata_token_capacity_per_document=(
                metadata_token_capacity_per_document
            ),
        )
        backbone_band = allocate_sparse_attention_band_tensors(
            prefixes.metadata.document_offsets,
            prefixes.metadata.local_ordinals,
            local_window=backbone_context_length,
        )
        field_band = allocate_sparse_attention_band_tensors(
            prefixes.field.document_offsets,
            prefixes.field.local_ordinals,
            local_window=field_context_length,
        )
        def allocate_terminal() -> torch.Tensor:
            # These terminals index the physically resident transformer carrier,
            # not the int64 Morton/scale geometry of the virtual image. DCA route
            # offsets, gather rows, and permutation positions share this int32
            # execution-index domain.
            return torch.zeros((), dtype=torch.int32, device=reference.device)

        route_literal_terminal = allocate_terminal()
        metadata_literal_terminal = allocate_terminal()
        field_literal_terminal = allocate_terminal()
        content_logical_terminal = allocate_terminal()
        route_logical_terminal = allocate_terminal()
        metadata_logical_terminal = allocate_terminal()
        field_logical_terminal = allocate_terminal()
        return SparseMultiLODEncoderExecutionLayout(
            prefixes=prefixes,
            backbone_band=backbone_band,
            backbone=build_sparse_packed_local_causal_block_mask_from_tensors(
                document_offsets=prefixes.metadata.document_offsets,
                positions=prefixes.metadata.local_ordinals,
                logical_row_terminal=metadata_logical_terminal,
                local_window=backbone_context_length,
                block_size=128,
                tensors=backbone_band,
            ),
            field_band=field_band,
            field_block_mask=(
                build_sparse_packed_local_causal_block_mask_from_tensors(
                    document_offsets=prefixes.field.document_offsets,
                    positions=prefixes.field.local_ordinals,
                    logical_row_terminal=field_logical_terminal,
                    local_window=field_context_length,
                    block_size=128,
                    tensors=field_band,
                )
            ),
            backbone_context_length=backbone_context_length,
            field_context_length=field_context_length,
            route_literal_terminal=route_literal_terminal,
            metadata_literal_terminal=metadata_literal_terminal,
            field_literal_terminal=field_literal_terminal,
            content_logical_terminal=content_logical_terminal,
            route_logical_terminal=route_logical_terminal,
            metadata_logical_terminal=metadata_logical_terminal,
            field_logical_terminal=field_logical_terminal,
        )

    def allocate_execution_workspace(
        self,
        reference: torch.Tensor,
        *,
        row_capacity: int,
        a_row_capacity: int | None = None,
        b_row_capacity: int | None = None,
        document_capacity: int,
        scale_capacity: int,
        metadata_token_capacity_per_document: int,
        channel_lane_capacity: int,
    ) -> SparseMultiLODExecutionWorkspace:
        """Allocate source, post-A, and post-B capacity buckets for one NFE."""

        field_config = self.config.epsilon_ztc_field
        source_row_capacity = row_capacity
        a_row_capacity = (
            source_row_capacity
            if a_row_capacity is None
            else a_row_capacity
        )
        b_row_capacity = (
            a_row_capacity
            if b_row_capacity is None
            else b_row_capacity
        )
        route_arguments = dict(
            document_capacity=document_capacity,
            scale_capacity=scale_capacity,
            stage_count=field_config.rvq_stage_count,
            feature_dtype=self.encoder.coefficient_projection_dtype,
        )
        projection_arguments = dict(
            channel_lane_capacity=channel_lane_capacity,
            coarse_width=self.config.patch_dimensions[0],
            detail_width=self.config.patch_dimensions[1],
            projected_width=self.config.hidden_dim,
            dtype=self.encoder.coefficient_projection_dtype,
        )
        rvq_arguments = dict(
            document_capacity=document_capacity,
            latent_dim=field_config.rvq_document_latent_dim,
            stage_count=field_config.rvq_stage_count,
            codebook_size=field_config.rvq_codebook_size,
            feature_dtype=self.encoder.coefficient_projection_dtype,
        )
        ground_truth_layout = self._allocate_execution_layout(
            reference,
            row_capacity=source_row_capacity,
            document_capacity=document_capacity,
            metadata_token_capacity_per_document=(
                metadata_token_capacity_per_document
            ),
            backbone_context_length=self.encoder.backbone.config.context_length,
            field_context_length=self.a_epsilon_ztc_estimator.context_length,
        )
        a_layout = self._allocate_execution_layout(
            reference,
            row_capacity=a_row_capacity,
            document_capacity=document_capacity,
            metadata_token_capacity_per_document=(
                metadata_token_capacity_per_document
            ),
            backbone_context_length=self.encoder.backbone.config.context_length,
            field_context_length=self.b_epsilon_ztc_estimator.context_length,
        )
        b_layout = self._allocate_execution_layout(
            reference,
            row_capacity=b_row_capacity,
            document_capacity=document_capacity,
            metadata_token_capacity_per_document=(
                metadata_token_capacity_per_document
            ),
            backbone_context_length=self.decoder.backbone.config.context_length,
            field_context_length=self.b_epsilon_ztc_estimator.context_length,
        )
        encoder_packed_row_capacity = (
            a_layout.metadata_prefix.local_ordinals.shape[0]
        )
        decoder_packed_row_capacity = (
            b_layout.metadata_prefix.local_ordinals.shape[0]
        )
        workspace = SparseMultiLODExecutionWorkspace(
            a_route=allocate_counted_epsilon_ztc_route_workspace(
                reference,
                source_row_capacity=source_row_capacity,
                row_capacity=a_row_capacity,
                **route_arguments,
            ),
            b_route=allocate_counted_epsilon_ztc_route_workspace(
                reference,
                source_row_capacity=a_row_capacity,
                row_capacity=b_row_capacity,
                **route_arguments,
            ),
            ground_truth_projection=(
                allocate_counted_coefficient_projection_workspace(
                    reference,
                    row_capacity=source_row_capacity,
                    **projection_arguments,
                )
            ),
            a_projection=allocate_counted_coefficient_projection_workspace(
                reference,
                row_capacity=a_row_capacity,
                **projection_arguments,
            ),
            decoder_projection=allocate_counted_coefficient_output_workspace(
                reference,
                row_capacity=b_row_capacity,
                channel_lane_capacity=channel_lane_capacity,
                hidden_dim=self.config.hidden_dim,
                coarse_width=self.config.patch_dimensions[0],
                detail_width=self.config.patch_dimensions[1],
                output_width=reference.shape[1],
                dtype=self.encoder.coefficient_projection_dtype,
            ),
            a_rvq=allocate_counted_epsilon_ztc_field_rvq_workspace(
                reference,
                row_capacity=source_row_capacity,
                **rvq_arguments,
            ),
            b_rvq=allocate_counted_epsilon_ztc_field_rvq_workspace(
                reference,
                row_capacity=a_row_capacity,
                **rvq_arguments,
            ),
            route_field_decode=allocate_counted_epsilon_ztc_field_rvq_workspace(
                reference,
                row_capacity=b_row_capacity,
                **rvq_arguments,
            ),
            ground_truth_layout=ground_truth_layout,
            a_layout=a_layout,
            b_layout=b_layout,
            encoder_backbone=self.encoder.backbone.allocate_execution_workspace(
                row_capacity=encoder_packed_row_capacity,
                device=reference.device,
            ),
            decoder_backbone=self.decoder.backbone.allocate_execution_workspace(
                row_capacity=decoder_packed_row_capacity,
                device=reference.device,
            ),
            indices=allocate_sparse_multilod_index_workspace(
                reference,
                document_capacity=document_capacity,
                route_stage_count=field_config.rvq_stage_count,
                scale_capacity=scale_capacity,
                feature_dtype=self.encoder.coefficient_projection_dtype,
            ),
            joins=allocate_sparse_route_join_workspace(
                reference,
                a_query_capacity=a_row_capacity,
                b_query_capacity=b_row_capacity,
                document_capacity=document_capacity,
                scale_capacity=scale_capacity,
                latent_width=self.config.latent_dim,
                latent_dtype=self.encoder.coefficient_projection_dtype,
            ),
            a_to_b_field_location_join=(
                allocate_sparse_route_address_select_join_workspace(
                    reference,
                    query_capacity=a_row_capacity,
                    source_capacity=source_row_capacity,
                    width=4,
                    dtype=torch.float32,
                )
            ),
            a_to_b_field_precision_join=(
                allocate_sparse_route_address_select_join_workspace(
                    reference,
                    query_capacity=a_row_capacity,
                    source_capacity=source_row_capacity,
                    width=4,
                    dtype=torch.float32,
                )
            ),
            scale_decode=allocate_sparse_scale_decode_workspace(
                reference,
                document_capacity=document_capacity,
                scale_capacity=scale_capacity,
                descriptor_width=(
                    self.encoder.metadata_rvq.codebooks[0].shape[1]
                ),
                descriptor_dtype=self.encoder.coefficient_projection_dtype,
            ),
        )
        return workspace

    def channel_lane_capacity_for_reference(
        self,
        reference: torch.Tensor,
        row_capacity: int,
    ) -> int:
        """Return high-water runtime channel lanes from physical detail storage."""

        return (
            channel_lane_capacity_from_detail_width(
                row_capacity,
                reference.shape[1],
                self.config.patch_dimensions[1],
            )
        )

    def prepare_decode_workspace(
        self,
        workspace: SparseMultiLODExecutionWorkspace,
    ) -> None:
        """Compile the public decode program outside training execution."""

        capture_counted_epsilon_ztc_program(
            workspace.b_route,
            workspace.route_field_decode,
            self.b_epsilon_ztc_estimator.rvq,
            self.sample_weighting,
        )

    def initialize_route_estimators_from_field_targets_(
        self,
        log_critical_epsilon: torch.Tensor,
        field_validity: torch.Tensor,
    ) -> None:
        """Apply the reference field initializer to both estimator sites."""

        targets = EpsilonZTCFieldTargets(
            log_critical_epsilon=log_critical_epsilon,
            validity=field_validity,
            document_offsets=log_critical_epsilon.new_zeros(
                1, dtype=torch.int64
            ),
            positions=log_critical_epsilon.new_zeros(
                log_critical_epsilon.shape[0], dtype=torch.int64
            ),
            rate_ids=log_critical_epsilon.new_zeros(
                log_critical_epsilon.shape[0], dtype=torch.int64
            ),
            rate_count=1,
        )

        for estimator in (
            self.a_epsilon_ztc_estimator,
            self.b_epsilon_ztc_estimator,
        ):
            estimator.initialize_from_targets_(targets)

    def _fill_execution_layout(
        self,
        layout: SparseMultiLODEncoderExecutionLayout,
        execution: SparseTreeExecution,
        metadata_document_offsets: torch.Tensor,
        active_route_stage_counts: torch.Tensor,
    ) -> SparseMultiLODEncoderExecutionLayout:
        """Fill capacity-shaped prefix and attention carriers for one route."""

        fill_sparse_encoder_prefix_tensors(
            layout.prefixes,
            execution.content_document_offsets,
            metadata_document_offsets,
            execution.logical_row_count,
            active_route_stage_counts,
            route_literal_terminal=layout.route_literal_terminal,
            metadata_literal_terminal=layout.metadata_literal_terminal,
            field_literal_terminal=layout.field_literal_terminal,
            content_logical_terminal=layout.content_logical_terminal,
            route_logical_terminal=layout.route_logical_terminal,
            metadata_logical_terminal=layout.metadata_logical_terminal,
            field_logical_terminal=layout.field_logical_terminal,
        )
        fill_sparse_attention_band_tensors(
            layout.backbone_band,
            layout.metadata_prefix.document_offsets,
            layout.metadata_prefix.local_ordinals,
            layout.metadata_logical_terminal,
            document_count=(
                execution.content_document_offsets.shape[0] - 1
            ),
            local_window=layout.backbone_context_length,
        )
        fill_sparse_attention_band_tensors(
            layout.field_band,
            layout.field_prefix.document_offsets,
            layout.field_prefix.local_ordinals,
            layout.field_logical_terminal,
            document_count=(
                execution.content_document_offsets.shape[0] - 1
            ),
            local_window=layout.field_context_length,
        )
        return layout

    @staticmethod
    def _geometry_header(
        prepared: SparseCoefficientAutoencodingBatch,
    ) -> SparseMultiLODGeometryHeader:
        coefficients = prepared.ground_truth_coefficients
        return SparseMultiLODGeometryHeader(
            values=coefficients.field_geometry.to(torch.int64),
            scale_count=coefficients.scale_count,
        )

    def _join_policy_targets(
        self,
        execution: SparseTreeExecution,
        source_execution: SparseTreeExecution,
        source_values: torch.Tensor,
        source_log_critical_epsilon: torch.Tensor,
        source_valid_counts: torch.Tensor,
        source_source_positions: torch.Tensor | None,
        source_source_present: torch.Tensor | None,
        layout_geometry: torch.Tensor,
        workspace: SparseRouteTargetJoinWorkspace,
        scale_count: int,
    ) -> SparseRouteTargetJoin:
        """Join sampled rows to their sole coefficient-task presentation."""

        target = sparse_route_target_join(
            query_documents=execution.document_ids,
            query_scales=execution.scale_ids,
            query_ordinals=execution.ordinals,
            logical_query_count=execution.logical_row_count,
            source_documents=source_execution.document_ids,
            source_scales=source_execution.scale_ids,
            source_ordinals=source_execution.ordinals,
            logical_source_count=source_execution.logical_row_count,
            source_values=source_values,
            source_log_critical_epsilon=source_log_critical_epsilon,
            source_valid_counts=source_valid_counts,
            source_source_positions=source_source_positions,
            source_source_present=source_source_present,
            layout_geometry=layout_geometry,
            workspace=workspace,
            scale_count=scale_count,
        )
        statistics = selected_sparse_coefficient_statistics(
            execution.document_ids,
            execution.scale_ids,
            target.source_values,
            target.source_positions,
            target.source_present,
            target.valid_counts,
            execution.logical_row_count,
            layout_geometry,
            workspace.document_energy,
            target.document_rms,
            target.scale_squared_sums,
            target.scale_nonzero_counts,
            scale_count=scale_count,
        )
        if torch.compiler.is_compiling():
            # Compile-visible path: the statistics were published into
            # fresh tensors rather than the workspace arena slices carried
            # by ``target``; rebind so the critical-edge measurement below
            # and every downstream reader see the fresh values.
            document_rms, scale_squared_sums, scale_nonzero_counts = cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor], statistics
            )
            target = target._replace(
                document_rms=document_rms,
                scale_squared_sums=scale_squared_sums,
                scale_nonzero_counts=scale_nonzero_counts,
            )
        edges = measure_sparse_ztc_critical_edges(
            execution.document_ids,
            execution.scale_ids,
            execution.ordinals,
            target.source_values,
            execution.logical_row_count,
            execution.document_ids,
            execution.scale_ids,
            execution.ordinals,
            execution.logical_row_count,
            target.document_rms,
            target.log_critical_epsilon,
            coefficient_source_positions=target.source_positions,
            coefficient_source_present=target.source_present,
            scale_capacity=scale_count,
        )
        if torch.compiler.is_compiling():
            # Compile-visible path: the epsilon targets live in a fresh
            # tensor, not the join workspace's ``log_critical_epsilon``.
            (log_critical_epsilon,) = cast(tuple[torch.Tensor], edges)
            target = target._replace(
                log_critical_epsilon=log_critical_epsilon
            )
        return target

    def _route_token_rows(
        self,
        code: EpsilonZTCFieldRVQCode,
        workspace: SparseMultiLODIndexWorkspace,
        output_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Embed public RVQ IDs with their stage identity for causal prefixes."""

        stage_count = self.config.epsilon_ztc_field.rvq_stage_count
        capacity = output_ids.shape[0]
        span = min(capacity, code.token_ids.shape[0])
        positions = torch.arange(
            span,
            dtype=code.token_document_offsets.dtype,
            device=code.token_ids.device,
        )
        documents = code.token_document_offsets.shape[0] - 1
        document_of = (
            torch.searchsorted(
                code.token_document_offsets, positions, right=True
            ) - 1
        ).clamp(0, documents - 1)
        stage_of = (
            positions - code.token_document_offsets.gather(0, document_of)
        ).clamp(0, stage_count - 1)
        live = (
            positions < code.token_document_offsets[-1]
        )
        embedded = torch.zeros(
            capacity,
            self.route_token_embedding.embedding_dim,
            dtype=self.route_token_embedding.weight.dtype,
            device=code.token_ids.device,
        )
        stage_term = self.route_token_embedding(stage_of)
        if self.route_token_value_projection is not None:
            shifts = 3 * torch.arange(
                self.route_token_value_dims,
                dtype=torch.int64,
                device=code.token_ids.device,
            )
            values = (
                ((code.token_ids[:span, None] >> shifts) & 7).to(
                    torch.float32
                )
                * (2.0 / 7.0)
                - 1.0
            )
            continuous = torch.einsum(
                "te,teh->th",
                values,
                self.route_token_value_projection[stage_of],
            ).to(embedded.dtype)
            stage_term = stage_term + continuous
        embedded[:span] = stage_term * live[:, None].to(embedded.dtype)
        return embedded

    def _metadata_token_states(
        self,
        metadata_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Embed the complete capacity-backed metadata token series.

        Field-prefix layout consumes only the device logical terminal from
        the matching ragged document offsets.  The remaining arena is
        storage, so this embedding neither pools rows nor makes a padded
        header document semantically visible.
        """

        table = self.encoder.metadata_embedding.embedding
        return table(metadata_token_ids.to(torch.int64))

    def _metadata_token_arena(
        self,
        metadata: PackedIntegerMetadataTokens,
        token_capacity: int,
    ) -> PackedIntegerMetadataTokens:
        """Extend the physical metadata arena without changing live offsets.

        IntegerMetadataRVQ already initializes its unpublished candidate tail
        to ``row_end``.  The sparse workspace may reserve room for one
        optional source row per document, so this appends the same grammar
        token for storage only.  All token consumers remain bounded by the
        ragged device terminal in ``document_token_offsets``.
        """

        token_ids = metadata.token_ids
        tail = token_ids.new_full(
            (token_capacity - token_ids.shape[0],),
            self.encoder.metadata_rvq.token_layout.row_end,
        )
        return metadata._replace(token_ids=torch.cat((token_ids, tail)))

    def _estimate_epsilon_ztc_program(
        self,
        estimator: EpsilonZTCFieldEstimator,
        rvq_workspace: CountedEpsilonZTCFieldRVQWorkspace,
        states: torch.Tensor,
        execution: SparseTreeExecution,
        encoder_execution_layout: SparseMultiLODEncoderExecutionLayout,
        metadata_token_states: torch.Tensor,
        rvq_sampling_temperatures: torch.Tensor,
        rvq_active_stage_counts: torch.Tensor,
        rvq_rng_state: torch.Tensor,
    ) -> tuple[EpsilonZTCFieldEstimate, torch.Tensor, torch.Tensor]:
        """Apply the common field module once to one complete sparse stream.

        The complete ordered metadata token series is the field prefix.  It
        keeps row framing and stage order, without copying header values into
        coefficient rows or replacing them with a document-level pool.
        """

        packed = pack_causal_route_prefix(
            metadata_token_states,
            states,
            encoder_execution_layout.field_prefix,
            encoder_execution_layout.field_literal_terminal,
            encoder_execution_layout.content_logical_terminal,
        )
        estimate = estimator.forward_counted(
            PackedEpsilonZTCSequence(
                states=packed.values,
                document_offsets=packed.document_offsets,
                positions=packed.local_ordinals,
                query_indices=packed.continuous_positions,
                field_document_offsets=execution.content_document_offsets,
                field_positions=(
                    execution.sequence_scale_ids,
                    execution.sequence_ordinals,
                ),
                packed_logical_row_count=(
                    encoder_execution_layout.field_logical_terminal
                ),
                field_logical_row_count=(
                    encoder_execution_layout.content_logical_terminal
                ),
                contextualizer_block_mask=(
                    encoder_execution_layout.field_block_mask
                ),
            ),
            rvq_workspace,
            rvq_sampling_temperatures=rvq_sampling_temperatures,
            rvq_active_stage_counts=rvq_active_stage_counts,
            rvq_rng_state=rvq_rng_state,
        )
        return estimate, metadata_token_states, packed.values

    def _sample_epsilon_ztc_route(
        self,
        workspace: CountedEpsilonZTCRouteWorkspace,
        program: EpsilonZTCFieldRVQEncoding,
        target_route: SparseTreeRoute,
        target_execution: SparseTreeExecution,
        target_log_critical_epsilon: torch.Tensor,
        log_relative_epsilon: torch.Tensor,
        rejection_w_own: torch.Tensor,
        rejection_w_sibling_deviation: torch.Tensor,
        rejection_w_concentration: torch.Tensor,
        rejection_budget: torch.Tensor,
        rejection_rng_state: torch.Tensor,
        active_scale_count: torch.Tensor,
        minimum_threshold_scale: torch.Tensor,
        budget_minimum_scale: torch.Tensor,
        *,
        estimator_selections: torch.Tensor,
        scale_count: int,
    ) -> CountedEpsilonZTCRoute:
        """Sample the shared continuous field program for either A or B."""

        return sample_counted_epsilon_ztc_carrier(
            sample_weighting=self.sample_weighting,
            workspace=workspace,
            supervision_field=program.field,
            log_relative_epsilon=log_relative_epsilon,
            target_route=target_route,
            target_execution=target_execution,
            target_log_critical_epsilon=target_log_critical_epsilon,
            estimator_selections=estimator_selections,
            rejection_w_own=rejection_w_own,
            rejection_w_sibling_deviation=rejection_w_sibling_deviation,
            rejection_w_concentration=rejection_w_concentration,
            rejection_budget=rejection_budget,
            rejection_rng_state=rejection_rng_state,
            active_scale_count=active_scale_count,
            minimum_threshold_scale=minimum_threshold_scale,
            budget_minimum_scale=budget_minimum_scale,
            scale_count=scale_count,
        )

    def _sample_policy_presentation(
        self,
        route_workspace: CountedEpsilonZTCRouteWorkspace,
        join_workspace: SparseRouteTargetJoinWorkspace,
        program: EpsilonZTCFieldRVQEncoding,
        target_route: SparseTreeRoute,
        source_execution: SparseTreeExecution,
        source_values: torch.Tensor,
        source_log_critical_epsilon: torch.Tensor,
        source_valid_counts: torch.Tensor,
        source_source_positions: torch.Tensor | None,
        source_source_present: torch.Tensor | None,
        log_relative_epsilon: torch.Tensor,
        rejection_w_own: torch.Tensor,
        rejection_w_sibling_deviation: torch.Tensor,
        rejection_w_concentration: torch.Tensor,
        rejection_budget: torch.Tensor,
        rejection_rng_state: torch.Tensor,
        active_scale_count: torch.Tensor,
        minimum_threshold_scale: torch.Tensor,
        budget_minimum_scale: torch.Tensor,
        *,
        layout_geometry: torch.Tensor,
        estimator_selections: torch.Tensor,
        scale_count: int,
    ) -> tuple[CountedEpsilonZTCRoute, SparseRouteTargetJoin]:
        """Derive execution and value targets from one sampled ZTC program."""

        counted = self._sample_epsilon_ztc_route(
            route_workspace,
            program,
            target_route,
            source_execution,
            source_log_critical_epsilon,
            log_relative_epsilon,
            rejection_w_own,
            rejection_w_sibling_deviation,
            rejection_w_concentration,
            rejection_budget,
            rejection_rng_state,
            active_scale_count,
            minimum_threshold_scale,
            budget_minimum_scale,
            estimator_selections=estimator_selections,
            scale_count=scale_count,
        )
        targets = self._join_policy_targets(
            counted.execution,
            source_execution,
            source_values,
            source_log_critical_epsilon,
            source_valid_counts,
            source_source_positions,
            source_source_present,
            layout_geometry,
            join_workspace,
            scale_count,
        )
        return counted, targets

    @staticmethod
    def _route_supervision_result(
        counted: CountedEpsilonZTCRoute,
        workspace: CountedEpsilonZTCRouteWorkspace,
    ) -> CountedRouteSupervision:
        return CountedRouteSupervision(
            nll_sum=cast(torch.Tensor, counted.nll_sum),
            correct_count=cast(torch.Tensor, counted.correct_count),
            supervised_count=cast(torch.Tensor, counted.supervised_count),
            document_ids=counted.execution.document_ids,
            logical_row_count=counted.execution.logical_row_count,
            scale_offsets=counted.execution.scale_offsets,
            scale_document_offsets=counted.execution.scale_document_offsets,
            status=workspace.status,
            required_row_capacity=workspace.required_row_capacity,
        )

    def encode(
        self,
        sparsity_operand: EpsilonZTCFieldRVQCode,
        metadata: PackedIntegerMetadataTokens,
        content_rows: torch.Tensor,
        execution: SparseTreeExecution,
        layout: SparseMultiLODEncoderExecutionLayout,
        backbone_workspace: PackedCausalTransformerWorkspace,
        index_workspace: SparseMultiLODIndexWorkspace,
    ) -> _SparseBackboneExecution:
        """Encode the representation selected by the sparsity operands."""

        route_rows = self._route_token_rows(
            sparsity_operand,
            index_workspace,
            index_workspace.a_route_embedding_ids,
        )
        routed = pack_causal_route_prefix(
            route_rows,
            content_rows,
            layout.route_prefix,
            layout.route_literal_terminal,
            layout.content_logical_terminal,
        )
        packed = prepend_metadata_prefix(
            self.encoder.metadata_embedding,
            metadata.token_ids,
            routed,
            layout.metadata_prefix,
            layout.prefixes.composed_content_positions,
            layout.metadata_literal_terminal,
            layout.route_logical_terminal,
            layout.content_logical_terminal,
        )
        packed_terminal = layout.metadata_logical_terminal
        hidden = self.encoder.backbone(
            packed.values,
            packed.local_ordinals,
            layout.backbone,
            packed_terminal,
            backbone_workspace,
        )
        content_hidden = counted_gather_rows(
            hidden,
            packed.continuous_positions,
            layout.content_logical_terminal,
            packed_terminal,
        )
        return _SparseBackboneExecution(
            content=self.encoder.latent_projection.forward_with_terminal_offset(
                content_hidden,
                layout.content_logical_terminal,
            ),
            sequence=CountedEpsilonSuccessorSequence(
                states=hidden,
                positions=packed.local_ordinals,
                query_indices=packed.continuous_positions,
                block_mask=layout.backbone,
                packed_terminal=packed_terminal,
                query_terminal=layout.content_logical_terminal,
            ),
            content_hidden=content_hidden,
        )

    def _decode_backbone(
        self,
        sparsity_operand: EpsilonZTCFieldRVQCode,
        metadata_token_ids: torch.Tensor,
        metadata_document_offsets: torch.Tensor,
        content_latents: torch.Tensor,
        counted: CountedEpsilonZTCRoute,
        layout: SparseMultiLODEncoderExecutionLayout,
        output_workspace: CountedCoefficientOutputWorkspace,
        backbone_workspace: PackedCausalTransformerWorkspace,
        index_workspace: SparseMultiLODIndexWorkspace,
        coefficient_layout_geometry: torch.Tensor,
        document_scale_output_scales: torch.Tensor | None = None,
    ) -> tuple[SparseMultiLODDecoding, CountedEpsilonSuccessorSequence]:
        """Run the ordinary decoder backbone on one selected representation.

        With ``document_scale_output_scales`` supplied, decoded values are
        divided by the transmitted per-(document, scale) input scale, the
        analytic c_out of EDM-style preconditioning (REFERENCE: Karras et
        al., arXiv:2206.00364; docs/span-class-preconditioning-receipt-
        20260820.md): the network emits in the same normalized magnitude
        space it consumes, and the transmitted scale program restores raw
        units.  Loss targets and export remain in raw coefficients.
        """
        execution = counted.execution
        content_states = self.decoder.latent_embedding.forward_with_terminal_offset(
            content_latents,
            layout.content_logical_terminal,
        )
        route_rows = self._route_token_rows(
            sparsity_operand,
            index_workspace,
            index_workspace.b_route_embedding_ids,
        )
        routed = pack_causal_route_prefix(
            route_rows,
            content_states,
            layout.route_prefix,
            layout.route_literal_terminal,
            layout.content_logical_terminal,
        )
        packed = prepend_metadata_prefix(
            self.decoder.metadata_embedding,
            metadata_token_ids,
            routed,
            layout.metadata_prefix,
            layout.prefixes.composed_content_positions,
            layout.metadata_literal_terminal,
            layout.route_logical_terminal,
            layout.content_logical_terminal,
        )
        packed_terminal = layout.metadata_logical_terminal
        hidden = self.decoder.backbone(
            packed.values,
            packed.local_ordinals,
            layout.backbone,
            packed_terminal,
            backbone_workspace,
        )
        content_hidden = counted_gather_rows(
            hidden,
            packed.continuous_positions,
            layout.content_logical_terminal,
            packed_terminal,
        )
        values = self.decoder.project_counted_sparse_rows(
            output_workspace,
            content_hidden,
            source_to_sequence=execution.source_to_sequence,
            scale_offsets=execution.scale_offsets,
            logical_row_count=layout.content_logical_terminal,
            document_ids=execution.document_ids,
            coefficient_layout_geometry=coefficient_layout_geometry,
        )
        if document_scale_output_scales is not None:
            row_documents = execution.document_ids.clamp(
                min=0,
                max=document_scale_output_scales.shape[0] - 1,
            )
            row_scales = execution.scale_ids.clamp(
                min=0,
                max=document_scale_output_scales.shape[1] - 1,
            )
            values = values / (
                document_scale_output_scales[row_documents, row_scales]
                .to(values.dtype)[:, None]
            )
        valid_counts = sparse_haar_row_valid_counts_from_geometry(
            execution.document_ids,
            execution.scale_ids,
            execution.ordinals,
            execution.logical_row_count,
            coefficient_layout_geometry,
        )
        return (
            SparseMultiLODDecoding(
                values=values,
                document_ids=execution.document_ids,
                scale_ids=execution.scale_ids,
                ordinals=execution.ordinals,
                valid_counts=valid_counts,
                logical_row_count=execution.logical_row_count,
                scale_offsets=execution.scale_offsets,
                scale_document_offsets=execution.scale_document_offsets,
                successor_masks=counted.route.successor_masks,
            ),
            CountedEpsilonSuccessorSequence(
                states=hidden,
                positions=packed.local_ordinals,
                query_indices=packed.continuous_positions,
                block_mask=layout.backbone,
                packed_terminal=packed_terminal,
                query_terminal=layout.content_logical_terminal,
            ),
        )

    def predict_epsilon_successors(
        self,
        forward: SparseMultiLODForward,
        log_relative_epsilons: torch.Tensor,
    ) -> IndependentEpsilonSuccessorPredictions:
        """Evaluate retained heads without changing either routing policy."""

        if self.epsilon_successor is None:
            raise RuntimeError("epsilon-successor heads are not configured")
        auxiliary = forward.auxiliary_states
        return self.epsilon_successor.forward_independent_counted(
            auxiliary.teacher_successor_sequence,
            auxiliary.student_successor_sequence,
            auxiliary.decoder_successor_sequence,
            log_relative_epsilons[:, None],
        )

    def forward(
        self,
        prepared: SparseCoefficientAutoencodingBatch,
        *,
        workspace: SparseMultiLODExecutionWorkspace,
        sparsity_operands: SparsityOperands,
    ) -> SparseMultiLODForward:
        """Execute the sole GT-to-A-to-encoder-to-B-to-decoder program.

        Mixed GT/estimator selectors define an on-policy training transaction;
        its transient bottleneck tensors are not an exported bitstream. Public
        encode/eval uses this identical operation with every B selector true,
        making the stored B program and B-aligned latents self-contained.
        """

        tokens = prepared.coefficient_tokens
        source_execution = prepared.source_execution
        ground_truth = prepared.ground_truth_coefficients
        geometry = self._geometry_header(prepared)
        metadata_document_stage_counts = None
        if self.config.metadata_rvq_rate_adaptive_stages:
            document_count = (
                prepared.metadata_rvq_rows.document_row_offsets.shape[0] - 1
            )
            omitted_route_stages = (
                self.config.epsilon_ztc_field.rvq_stage_count
                - sparsity_operands.a_rvq_active_stage_counts[
                    :document_count
                ].to(torch.int64)
            )
            metadata_document_stage_counts = torch.clamp(
                self.config.metadata_rvq_stage_count - omitted_route_stages,
                min=1,
                max=self.config.metadata_rvq_stage_count,
            )
        metadata = self.encoder.tokenize_metadata_rows(
            prepared.metadata_rvq_rows,
            residual_emission=prepared.metadata_residual_flags,
            document_stage_counts=metadata_document_stage_counts,
        )
        metadata = self._metadata_token_arena(
            metadata,
            workspace.ground_truth_layout.metadata_prefix.literal_positions.shape[
                0
            ],
        )
        # Normalization is the first published row in each ragged document;
        # no downstream operation assumes a constant metadata row count.
        decoded_normalization_rows = metadata.decoded_values.index_select(
            0,
            prepared.metadata_rvq_rows.document_row_offsets[:-1].to(
                device=metadata.decoded_values.device,
                dtype=torch.int64,
            ),
        )
        document_scale_input_scales = sparse_scale_input_scales_from_metadata_rows(
            decoded_normalization_rows,
            document_scale_counts=ground_truth.field_geometry[:, 4],
            scale_count=geometry.scale_count,
            fractional_bits=self.sparse_config.scale_normalization_fractional_bits,
            workspace=workspace.scale_decode,
        )

        ground_truth_layout = self._fill_execution_layout(
            workspace.ground_truth_layout,
            source_execution,
            metadata.document_token_offsets,
            sparsity_operands.a_rvq_active_stage_counts,
        )
        shallow_ground_truth = self.encoder.project_counted_sparse_rows(
            workspace.ground_truth_projection,
            values=tokens.values,
            valid_counts=tokens.valid_counts,
            document_ids=tokens.document_ids,
            scale_ids=tokens.scale_ids,
            coefficient_layout_geometry=(
                ground_truth.coefficient_layout_geometry
            ),
            document_scale_input_scales=tokens.document_scale_input_scales,
            source_to_sequence=(
                source_execution.source_to_sequence
            ),
            scale_offsets=source_execution.scale_offsets,
            logical_row_count=ground_truth_layout.content_logical_terminal,
            source_index_base=source_execution.sequence_index_base,
        )
        metadata_token_states = self._metadata_token_states(
            metadata.token_ids,
        )
        a_estimate, a_header_states, a_packed_states = (
            self._estimate_epsilon_ztc_program(
                self.a_epsilon_ztc_estimator,
                workspace.a_rvq,
                shallow_ground_truth,
                source_execution,
                ground_truth_layout,
                metadata_token_states,
                sparsity_operands.a_rvq_sampling_temperatures,
                sparsity_operands.a_rvq_active_stage_counts,
                sparsity_operands.a_rvq_rng_state,
            )
        )
        a_program = a_estimate.program
        a_transport = select_transport_route_code(
            workspace.indices,
            source_token_ids=a_program.token_ids,
            source_document_offsets=a_program.token_document_offsets,
            source_stage_counts=a_program.active_stage_counts,
            selections=sparsity_operands.a_estimator_selections,
            output_token_ids=workspace.indices.a_transport_token_ids,
            output_document_offsets=(
                workspace.indices.a_transport_document_offsets
            ),
            output_stage_counts=workspace.indices.a_transport_stage_counts,
        )
        if a_transport is None:
            a_transport = (
                workspace.indices.a_transport_token_ids,
                workspace.indices.a_transport_document_offsets,
                workspace.indices.a_transport_stage_counts,
            )
        a_transport_code = EpsilonZTCFieldRVQCode(
            token_ids=a_transport[0],
            token_document_offsets=(
                a_transport[1][: a_program.active_stage_counts.shape[0] + 1]
            ),
            active_stage_counts=a_transport[2][
                : a_program.active_stage_counts.shape[0]
            ],
        )
        a_route, a_targets = self._sample_policy_presentation(
            workspace.a_route,
            workspace.joins.a_target_join,
            a_program,
            prepared.ground_truth_tree_route,
            source_execution,
            ground_truth.values,
            ground_truth.log_critical_epsilon,
            ground_truth.valid_counts,
            None,
            None,
            prepared.log_relative_epsilon,
            prepared.rejection_w_own,
            prepared.rejection_w_sibling_deviation,
            prepared.rejection_w_concentration,
            prepared.rejection_budget,
            sparsity_operands.a_rvq_rng_state,
            sparsity_operands.active_scale_count,
            sparsity_operands.minimum_threshold_scale,
            sparsity_operands.budget_minimum_scale,
            layout_geometry=ground_truth.coefficient_layout_geometry,
            estimator_selections=sparsity_operands.a_estimator_selections,
            scale_count=geometry.scale_count,
        )
        a_layout = self._fill_execution_layout(
            workspace.a_layout,
            a_route.execution,
            metadata.document_token_offsets,
            a_transport_code.active_stage_counts,
        )
        a_rows = self.encoder.project_counted_sparse_rows(
            workspace.a_projection,
            values=a_targets.source_values,
            value_source_positions=a_targets.source_positions,
            value_source_present=a_targets.source_present,
            valid_counts=a_targets.valid_counts,
            document_ids=a_route.execution.document_ids,
            scale_ids=a_route.execution.scale_ids,
            coefficient_layout_geometry=(
                ground_truth.coefficient_layout_geometry
            ),
            document_scale_input_scales=tokens.document_scale_input_scales,
            source_to_sequence=a_route.execution.source_to_sequence,
            scale_offsets=a_route.execution.scale_offsets,
            logical_row_count=a_layout.content_logical_terminal,
        )
        encoder_execution = self.encode(
            a_transport_code,
            metadata,
            a_rows,
            a_route.execution,
            a_layout,
            workspace.encoder_backbone,
            workspace.indices,
        )
        a_content_latents = encoder_execution.content
        b_estimator_states = encoder_execution.content_hidden
        b_estimate, b_header_states, b_packed_states = (
            self._estimate_epsilon_ztc_program(
                self.b_epsilon_ztc_estimator,
                workspace.b_rvq,
                b_estimator_states,
                a_route.execution,
                a_layout,
                metadata_token_states,
                sparsity_operands.b_rvq_sampling_temperatures,
                sparsity_operands.b_rvq_active_stage_counts,
                sparsity_operands.b_rvq_rng_state,
            )
        )
        b_program = b_estimate.program
        b_transport = select_transport_route_code(
            workspace.indices,
            source_token_ids=b_program.token_ids,
            source_document_offsets=b_program.token_document_offsets,
            source_stage_counts=b_program.active_stage_counts,
            selections=sparsity_operands.b_estimator_selections,
            output_token_ids=workspace.indices.b_transport_token_ids,
            output_document_offsets=(
                workspace.indices.b_transport_document_offsets
            ),
            output_stage_counts=workspace.indices.b_transport_stage_counts,
        )
        if b_transport is None:
            b_transport = (
                workspace.indices.b_transport_token_ids,
                workspace.indices.b_transport_document_offsets,
                workspace.indices.b_transport_stage_counts,
            )
        b_transport_code = EpsilonZTCFieldRVQCode(
            token_ids=b_transport[0],
            token_document_offsets=(
                b_transport[1][: b_program.active_stage_counts.shape[0] + 1]
            ),
            active_stage_counts=b_transport[2][
                : b_program.active_stage_counts.shape[0]
            ],
        )
        a_log_critical_epsilon_target = counted_scatter_rows(
            ground_truth.log_critical_epsilon,
            source_execution.source_to_sequence,
            source_execution.logical_row_count,
            output_rows=a_estimate.program.field.log_critical_epsilon.shape[0],
        )
        b_log_critical_epsilon_target = counted_scatter_rows(
            a_targets.log_critical_epsilon,
            a_route.execution.source_to_sequence,
            a_route.execution.logical_row_count,
            output_rows=b_estimate.program.field.log_critical_epsilon.shape[0],
        )
        zero = a_route.execution.scale_offsets[:1]
        a_field_on_b_execution = ContinuousEpsilonZTCField(
            log_critical_epsilon=sparse_route_address_select_join(
                query_scales=a_route.execution.sequence_scale_ids,
                query_documents=workspace.b_rvq.document_ids,
                query_ordinals=a_route.execution.sequence_ordinals,
                query_row_base=zero,
                logical_query_count=a_route.execution.logical_row_count,
                source_scales=source_execution.scale_ids,
                source_documents=source_execution.document_ids,
                source_ordinals=source_execution.ordinals,
                logical_source_count=source_execution.logical_row_count,
                source_to_sequence=source_execution.source_to_sequence,
                query_values=b_program.field.log_critical_epsilon,
                source_values=a_program.field.log_critical_epsilon,
                source_index_base=source_execution.sequence_index_base,
                workspace=workspace.a_to_b_field_location_join,
            ),
            precision=sparse_route_address_select_join(
                query_scales=a_route.execution.sequence_scale_ids,
                query_documents=workspace.b_rvq.document_ids,
                query_ordinals=a_route.execution.sequence_ordinals,
                query_row_base=zero,
                logical_query_count=a_route.execution.logical_row_count,
                source_scales=source_execution.scale_ids,
                source_documents=source_execution.document_ids,
                source_ordinals=source_execution.ordinals,
                logical_source_count=source_execution.logical_row_count,
                source_to_sequence=source_execution.source_to_sequence,
                query_values=b_program.field.precision,
                source_values=a_program.field.precision,
                source_index_base=source_execution.sequence_index_base,
                workspace=workspace.a_to_b_field_precision_join,
            ),
        )
        b_route, b_targets = self._sample_policy_presentation(
            workspace.b_route,
            workspace.joins.b_target_join,
            b_program,
            a_route.route,
            a_route.execution,
            a_targets.source_values,
            a_targets.log_critical_epsilon,
            a_targets.valid_counts,
            a_targets.source_positions,
            a_targets.source_present,
            prepared.log_relative_epsilon,
            prepared.rejection_w_own,
            prepared.rejection_w_sibling_deviation,
            prepared.rejection_w_concentration,
            prepared.rejection_budget,
            sparsity_operands.b_rvq_rng_state,
            sparsity_operands.active_scale_count,
            sparsity_operands.minimum_threshold_scale,
            sparsity_operands.budget_minimum_scale,
            layout_geometry=ground_truth.coefficient_layout_geometry,
            estimator_selections=sparsity_operands.b_estimator_selections,
            scale_count=geometry.scale_count,
        )
        b_content_latents = sparse_route_latent_join(
            query_documents=b_route.execution.document_ids,
            query_scales=b_route.execution.scale_ids,
            query_ordinals=b_route.execution.ordinals,
            logical_query_count=b_route.execution.logical_row_count,
            query_to_sequence=b_route.execution.source_to_sequence,
            query_index_base=b_route.execution.sequence_index_base,
            source_documents=a_route.execution.document_ids,
            source_scales=a_route.execution.scale_ids,
            source_ordinals=a_route.execution.ordinals,
            logical_source_count=a_route.execution.logical_row_count,
            source_to_sequence=a_route.execution.source_to_sequence,
            source_latents=a_content_latents,
            source_index_base=a_route.execution.sequence_index_base,
            workspace=workspace.joins.a_to_b_latent_join,
        )
        on_policy_targets = SparseMultiLODOnPolicyTargets(
            route=b_route.route,
            execution=b_route.execution,
            source_values=b_targets.source_values,
            source_positions=b_targets.source_positions,
            source_present=b_targets.source_present,
            valid_counts=b_targets.valid_counts,
            present=b_targets.present,
            selected_ground_truth_row_count=b_targets.selected_count,
            content_latents=b_content_latents,
            document_rms=b_targets.document_rms,
        )
        b_layout = self._fill_execution_layout(
            workspace.b_layout,
            b_route.execution,
            metadata.document_token_offsets,
            b_transport_code.active_stage_counts,
        )
        decoding, decoder_successor_sequence = self._decode_backbone(
            b_transport_code,
            metadata.token_ids,
            metadata.document_token_offsets,
            b_content_latents,
            b_route,
            b_layout,
            workspace.decoder_projection,
            workspace.decoder_backbone,
            workspace.indices,
            ground_truth.coefficient_layout_geometry,
            document_scale_output_scales=(
                document_scale_input_scales
                if self.sparse_config.coefficient_output_denormalization
                else None
            ),
        )

        route_correct = a_route.correct_count + b_route.correct_count
        route_count = a_route.supervised_count + b_route.supervised_count
        encoding = SparseMultiLODEncoding(
            metadata_token_ids=metadata.token_ids,
            metadata_document_offsets=metadata.document_token_offsets,
            geometry=geometry,
            geometry_word_count=(
                geometry.word_count
                + prepared.log_relative_epsilon.numel()
                + prepared.rejection_w_own.numel()
                + prepared.rejection_w_sibling_deviation.numel()
                + prepared.rejection_w_concentration.numel()
                + prepared.rejection_budget.numel()
                + prepared.rejection_tiebreak_seed.numel()
                + sparsity_operands.b_rvq_rng_state.numel()
                + 2
            ),
            log_relative_epsilon=prepared.log_relative_epsilon,
            rejection_w_own=prepared.rejection_w_own,
            rejection_w_sibling_deviation=(
                prepared.rejection_w_sibling_deviation
            ),
            rejection_w_concentration=prepared.rejection_w_concentration,
            rejection_budget=prepared.rejection_budget,
            rejection_tiebreak_seed=prepared.rejection_tiebreak_seed,
            route_rng_state=sparsity_operands.b_rvq_rng_state,
            rejection_minimum_threshold_scale=(
                prepared.rejection_minimum_threshold_scale
            ),
            rejection_budget_minimum_scale=(
                prepared.rejection_budget_minimum_scale
            ),
            content_latents=b_content_latents,
            metadata_rvq_fit_loss=metadata.codebook_fit_loss,
            route_fit_loss=0.5 * (a_program.fit_loss + b_program.fit_loss),
            a_route_field_fit_loss=a_program.field_fit_loss,
            a_route_latent_fit_loss=a_program.latent_fit_loss,
            b_route_field_fit_loss=b_program.field_fit_loss,
            b_route_latent_fit_loss=b_program.latent_fit_loss,
            route_accuracy=(
                route_correct.to(torch.float32)
                / route_count.clamp_min(1).to(torch.float32)
            ),
            a_route_entropy_bits_per_document=a_program.entropy_bits_per_document,
            b_route_entropy_bits_per_document=b_program.entropy_bits_per_document,
            document_scale_input_scales=document_scale_input_scales,
        )
        return SparseMultiLODForward(
            encoding=encoding,
            sparsity_operand=b_transport_code,
            decoding=decoding,
            a_route=self._route_supervision_result(a_route, workspace.a_route),
            b_route=self._route_supervision_result(b_route, workspace.b_route),
            on_policy_targets=on_policy_targets,
            auxiliary_states=SparseMultiLODAuxiliaryStates(
                a_estimator_states=shallow_ground_truth,
                b_estimator_states=b_estimator_states,
                a_estimator_header_states=a_header_states,
                b_estimator_header_states=b_header_states,
                a_estimator_packed_states=a_packed_states,
                b_estimator_packed_states=b_packed_states,
                a_content_latents=a_content_latents,
                a_estimate=a_estimate,
                b_estimate=b_estimate,
                a_log_critical_epsilon_target=(
                    a_log_critical_epsilon_target
                ),
                b_log_critical_epsilon_target=(
                    b_log_critical_epsilon_target
                ),
                a_field_document_ids=workspace.a_rvq.document_ids,
                a_field_scale_ids=source_execution.sequence_scale_ids,
                a_field_ordinals=source_execution.sequence_ordinals,
                b_field_document_ids=workspace.b_rvq.document_ids,
                b_field_scale_ids=a_route.execution.sequence_scale_ids,
                b_field_ordinals=a_route.execution.sequence_ordinals,
                coefficient_layout_geometry=(
                    ground_truth.coefficient_layout_geometry
                ),
                field_scale_count=geometry.scale_count,
                a_field_on_b_execution=a_field_on_b_execution,
                a_field_logical_row_count=source_execution.logical_row_count,
                b_field_logical_row_count=a_route.execution.logical_row_count,
                decoded_document_scale_input_scales=(
                    document_scale_input_scales
                ),
                student_successor_sequence=CountedEpsilonSuccessorSequence(
                    states=a_packed_states,
                    positions=ground_truth_layout.field_prefix.local_ordinals,
                    query_indices=(
                        ground_truth_layout.field_prefix.continuous_positions
                    ),
                    block_mask=ground_truth_layout.field_block_mask,
                    packed_terminal=ground_truth_layout.field_logical_terminal,
                    query_terminal=(
                        source_execution.logical_row_count
                    ),
                ),
                teacher_successor_sequence=encoder_execution.sequence,
                decoder_successor_sequence=decoder_successor_sequence,
                student_successor_execution=source_execution,
                teacher_successor_execution=a_route.execution,
                decoder_successor_execution=b_route.execution,
                student_successor_target=a_log_critical_epsilon_target,
                teacher_successor_target=b_log_critical_epsilon_target,
                decoder_successor_target=b_targets.log_critical_epsilon,
            ),
        )

    def decode(
        self,
        sparsity_operand: EpsilonZTCFieldRVQCode,
        encoding: SparseMultiLODEncoding,
        *,
        workspace: SparseMultiLODExecutionWorkspace,
    ) -> SparseMultiLODDecode:
        """Decode an all-estimator public encoding through the common lowering.

        Public encodings come from the ordinary forward operation with every B
        selector true. No alternate encode graph or GT exception topology is
        admitted by this decoder.
        """

        geometry = encoding.geometry
        decoded_metadata_rows = self.encoder.metadata_rvq.decode(
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
        )
        geometry_rows = decoded_metadata_rows.values.index_select(
            0,
            decoded_metadata_rows.document_row_offsets[:-1].to(torch.int64) + 1,
        )
        coefficient_layout_geometry = geometry_rows[:, 1:6].to(torch.int64)
        counted = decode_counted_epsilon_ztc_public_route(
            workspace=workspace.b_route,
            field_decode_workspace=workspace.route_field_decode,
            rvq=self.b_epsilon_ztc_estimator.rvq,
            code=sparsity_operand,
            log_relative_epsilon=encoding.log_relative_epsilon,
            field_geometry=geometry.values,
            rejection_w_own=encoding.rejection_w_own,
            rejection_w_sibling_deviation=(
                encoding.rejection_w_sibling_deviation
            ),
            rejection_w_concentration=encoding.rejection_w_concentration,
            rejection_budget=encoding.rejection_budget,
            route_rng_state=encoding.route_rng_state,
            rejection_minimum_threshold_scale=(
                encoding.rejection_minimum_threshold_scale
            ),
            rejection_budget_minimum_scale=(
                encoding.rejection_budget_minimum_scale
            ),
            scale_count=geometry.scale_count,
        )
        b_layout = self._fill_execution_layout(
            workspace.b_layout,
            counted.execution,
            encoding.metadata_document_offsets,
            sparsity_operand.active_stage_counts,
        )
        decoding, _ = self._decode_backbone(
            sparsity_operand,
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
            encoding.content_latents,
            counted,
            b_layout,
            workspace.decoder_projection,
            workspace.decoder_backbone,
            workspace.indices,
            coefficient_layout_geometry,
            document_scale_output_scales=(
                encoding.document_scale_input_scales
                if self.sparse_config.coefficient_output_denormalization
                else None
            ),
        )
        return SparseMultiLODDecode(
            decoding=decoding,
            status=workspace.b_route.status,
            required_row_capacity=workspace.b_route.required_row_capacity,
        )

    def initialize_metadata_rvq_from_rows_(
        self,
        metadata_rvq_values: torch.Tensor,
    ) -> None:
        self.encoder.initialize_metadata_rvq_from_rows_(metadata_rvq_values)

__all__ = ["ContinuousSpectralImageTokenizer"]
