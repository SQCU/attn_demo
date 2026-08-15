"""One-row/one-token SIT execution over sparse multi-LOD coefficient trees."""

from dataclasses import dataclass
from typing import NamedTuple, cast

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.factorized_projection import ConfiguredProjection
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
    PackedIntegerMetadataTokens,
)
from de_fault_transformer.human_sand_execution import (
    HumanSandExecutionWorkspace,
)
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
)
from src.data.sparse_multilod_autoencoding import (
    sparse_scale_input_scales_from_metadata_rows,
)
from src.data.sparse_policy_operands import SparsityOperands
from src.data.sparse_metadata_triton import (
    SparseScaleDecodeWorkspace,
    allocate_sparse_scale_decode_workspace,
)

from .epsilon_ztc_field import (
    CountedEpsilonZTCFieldRVQWorkspace,
    ContinuousEpsilonZTCField,
    EpsilonZTCFieldRVQCode,
    EpsilonZTCFieldRVQEncoding,
    EpsilonZTCFieldEstimate,
    EpsilonZTCFieldEstimator,
    PackedEpsilonZTCSequence,
    allocate_counted_epsilon_ztc_field_rvq_workspace,
)
from src.data.epsilon_ztc_field import EpsilonZTCFieldTargets
from .epsilon_successor import (
    CountedEpsilonSuccessorSequence,
    EpsilonSuccessorPredictor,
    IndependentEpsilonSuccessorPredictions,
)
from .epsilon_ztc_route import (
    CountedEpsilonZTCRoute,
    epsilon_ztc_field_positions,
    execute_stable_counted_epsilon_ztc_route,
)
from .counted_epsilon_ztc_route import (
    CountedEpsilonZTCRouteWorkspace,
    allocate_counted_epsilon_ztc_route_workspace,
)
from .counted_coefficient_operands_triton import (
    CountedCoefficientProjectionWorkspace,
    allocate_counted_coefficient_projection_workspace,
)
from .counted_coefficient_outputs_triton import (
    CountedCoefficientOutputWorkspace,
    allocate_counted_coefficient_output_workspace,
)
from .sparse_multilod_indices_triton import (
    SparseMultiLODIndexWorkspace,
    allocate_sparse_multilod_index_workspace,
    fill_field_geometry_log2,
    fill_route_embedding_ids,
    select_transport_route_code,
)
from .sparse_route_join_triton import (
    SparseRouteAddressSelectJoinWorkspace,
    SparseRouteJoinWorkspace,
    SparseRouteTargetJoinWorkspace,
    SparseRouteTargetJoin,
    allocate_sparse_route_join_workspace,
    allocate_sparse_route_address_select_join_workspace,
    sparse_route_address_select_join,
    sparse_route_latent_join,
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
    PackedAttentionTileLayout,
    SparseEncoderPrefixLayouts,
    allocate_packed_attention_tile_layout,
    allocate_sparse_attention_band_tensors,
    allocate_sparse_encoder_prefix_tensors,
    compose_counted_positions,
    fill_packed_attention_tile_layout,
    fill_sparse_attention_band_tensors,
    fill_sparse_encoder_prefix_tensors,
)


class SparseMultiLODEncoderExecutionLayout(NamedTuple):
    """Background-authored prefix placement and causal attention geometry."""

    prefixes: SparseEncoderPrefixLayouts
    backbone_tiles: PackedAttentionTileLayout
    backbone_band: SparseAttentionBandTensors
    backbone: BlockMask
    field_tiles: PackedAttentionTileLayout
    field_band: SparseAttentionBandTensors
    field_block_mask: BlockMask
    backbone_context_length: int
    field_context_length: int
    route_literal_terminal: torch.Tensor
    metadata_literal_terminal: torch.Tensor
    field_literal_terminal: torch.Tensor
    content_logical_terminal: torch.Tensor
    route_logical_terminal: torch.Tensor
    metadata_logical_terminal: torch.Tensor
    field_logical_terminal: torch.Tensor

    @property
    def route_prefix(self) -> PackedLiteralPrefixLayout:
        return self.prefixes.route

    @property
    def metadata_prefix(self) -> PackedLiteralPrefixLayout:
        return self.prefixes.metadata

    @property
    def field_prefix(self) -> PackedLiteralPrefixLayout:
        return self.prefixes.field


class SparseMultiLODEncoding(NamedTuple):
    """Public metadata and one latent per selected coefficient row."""

    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    geometry: "SparseMultiLODGeometryHeader"
    geometry_word_count: int
    log_relative_epsilon: torch.Tensor
    rejection_w_own: torch.Tensor
    rejection_w_sibling_deviation: torch.Tensor
    rejection_w_concentration: torch.Tensor
    rejection_budget: torch.Tensor
    rejection_tiebreak_seed: torch.Tensor
    rejection_minimum_threshold_scale: int
    rejection_budget_minimum_scale: int
    content_latents: torch.Tensor
    metadata_rvq_fit_loss: torch.Tensor
    route_fit_loss: torch.Tensor
    a_route_field_fit_loss: torch.Tensor
    a_route_latent_fit_loss: torch.Tensor
    b_route_field_fit_loss: torch.Tensor
    b_route_latent_fit_loss: torch.Tensor
    route_accuracy: torch.Tensor
    a_route_entropy_bits_per_document: torch.Tensor
    b_route_entropy_bits_per_document: torch.Tensor


class SparseMultiLODGeometryHeader(NamedTuple):
    """Device-resident exact task extents, never predicted by the DNN."""

    values: torch.Tensor
    scale_count: int

    @property
    def heights(self) -> torch.Tensor:
        return self.values[:, 0]

    @property
    def widths(self) -> torch.Tensor:
        return self.values[:, 1]

    @property
    def full_levels(self) -> torch.Tensor:
        return self.values[:, 2]

    @property
    def cells_per_brick(self) -> torch.Tensor:
        return self.values[:, 3]

    @property
    def admitted_scale_counts(self) -> torch.Tensor:
        return self.values[:, 4]

    @property
    def word_count(self) -> int:
        return self.values.numel()


class SparseMultiLODOnPolicyTargets(NamedTuple):
    """Sparse targets aligned to the B route actually executed by the model.

    Values first pass through A's sampled address join and then B's.  Thus the
    exact same composed support determines encoder evidence, decoder execution,
    and coefficient-value supervision. ``present`` identifies B rows retained
    by that composition, and ``selected_ground_truth_row_count`` counts them
    without constructing a coefficient-capacity mask.
    """

    route: SparseTreeRoute
    execution: SparseTreeExecution
    values: torch.Tensor
    valid_counts: torch.Tensor
    present: torch.Tensor
    selected_ground_truth_row_count: torch.Tensor
    content_latents: torch.Tensor
    document_rms: torch.Tensor


class SparseMultiLODDecoding(NamedTuple):
    """Coefficient rows and topology emitted by the learned B route."""

    values: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    logical_row_count: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor
    successor_masks: torch.Tensor


class CountedRouteSupervision(NamedTuple):
    """One sampled policy and its direct GT categorical supervision."""

    nll_sum: torch.Tensor
    correct_count: torch.Tensor
    supervised_count: torch.Tensor
    document_ids: torch.Tensor
    logical_row_count: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor
    status: torch.Tensor
    required_row_capacity: torch.Tensor


class SparseMultiLODForward(NamedTuple):
    """The sole public A-to-encoder-to-B-to-decoder operation result."""

    encoding: SparseMultiLODEncoding
    sparsity_operand: EpsilonZTCFieldRVQCode
    decoding: SparseMultiLODDecoding
    a_route: CountedRouteSupervision
    b_route: CountedRouteSupervision
    on_policy_targets: SparseMultiLODOnPolicyTargets
    auxiliary_states: "SparseMultiLODAuxiliaryStates"


class SparseMultiLODAuxiliaryStates(NamedTuple):
    """Existing A/B operands and direct fields retained for training evidence."""

    a_estimator_states: torch.Tensor
    b_estimator_states: torch.Tensor
    a_estimator_header_states: torch.Tensor
    b_estimator_header_states: torch.Tensor
    a_estimator_packed_states: torch.Tensor
    b_estimator_packed_states: torch.Tensor
    a_content_latents: torch.Tensor
    a_estimate: EpsilonZTCFieldEstimate
    b_estimate: EpsilonZTCFieldEstimate
    a_log_critical_epsilon_target: torch.Tensor
    b_log_critical_epsilon_target: torch.Tensor
    a_field_document_ids: torch.Tensor
    a_field_scale_ids: torch.Tensor
    a_field_ordinals: torch.Tensor
    b_field_document_ids: torch.Tensor
    b_field_scale_ids: torch.Tensor
    b_field_ordinals: torch.Tensor
    coefficient_layout_geometry: torch.Tensor
    field_scale_count: int
    a_field_on_b_execution: ContinuousEpsilonZTCField
    a_field_logical_row_count: torch.Tensor
    b_field_logical_row_count: torch.Tensor
    decoded_document_scale_input_scales: torch.Tensor
    student_successor_sequence: CountedEpsilonSuccessorSequence
    teacher_successor_sequence: CountedEpsilonSuccessorSequence
    decoder_successor_sequence: CountedEpsilonSuccessorSequence
    student_successor_execution: SparseTreeExecution
    teacher_successor_execution: SparseTreeExecution
    decoder_successor_execution: SparseTreeExecution
    student_successor_target: torch.Tensor
    teacher_successor_target: torch.Tensor
    decoder_successor_target: torch.Tensor


class _SparseBackboneExecution(NamedTuple):
    """Counted backbone result and the exact sequence seen by an aux head."""

    content: torch.Tensor
    sequence: CountedEpsilonSuccessorSequence
    content_hidden: torch.Tensor


class SparseMultiLODDecode(NamedTuple):
    """One bounded public decode transaction and its replay status."""

    decoding: SparseMultiLODDecoding
    status: torch.Tensor
    required_row_capacity: torch.Tensor


@dataclass(slots=True)
class SparseMultiLODExecutionWorkspace:
    """Caller-owned stable arenas reused by one complete model operation."""

    a_route: CountedEpsilonZTCRouteWorkspace
    b_route: CountedEpsilonZTCRouteWorkspace
    ground_truth_projection: CountedCoefficientProjectionWorkspace
    a_projection: CountedCoefficientProjectionWorkspace
    decoder_projection: CountedCoefficientOutputWorkspace
    a_rvq: CountedEpsilonZTCFieldRVQWorkspace
    b_rvq: CountedEpsilonZTCFieldRVQWorkspace
    ground_truth_layout: SparseMultiLODEncoderExecutionLayout
    a_layout: SparseMultiLODEncoderExecutionLayout
    b_layout: SparseMultiLODEncoderExecutionLayout
    encoder_backbone: PackedCausalTransformerWorkspace
    decoder_backbone: PackedCausalTransformerWorkspace
    indices: SparseMultiLODIndexWorkspace
    joins: SparseRouteJoinWorkspace
    a_to_b_field_location_join: SparseRouteAddressSelectJoinWorkspace
    a_to_b_field_precision_join: SparseRouteAddressSelectJoinWorkspace
    scale_decode: SparseScaleDecodeWorkspace



@dataclass(slots=True)
class SparseMultiLODSITConfig:
    """Open-depth address and compact public route-code dimensions."""

    route_prior_pseudocount: float
    scale_normalization_fractional_bits: int
    minimum_stream_scale: int
    avoided_row_threshold: int


def _pack_causal_route_prefix(
    route_rows: torch.Tensor,
    content_rows: torch.Tensor,
    layout: PackedLiteralPrefixLayout,
    literal_terminal: torch.Tensor,
    content_terminal: torch.Tensor,
) -> PackedLiteralPrefixEmbeddingResult:
    """Place public route-code rows before the coefficients they govern."""

    values = counted_prefix_interleave(
        route_rows.to(content_rows.dtype),
        content_rows,
        layout.literal_positions,
        layout.continuous_positions,
        literal_terminal,
        content_terminal,
    )
    return PackedLiteralPrefixEmbeddingResult(
        values=values,
        document_offsets=layout.document_offsets,
        local_ordinals=layout.local_ordinals,
        literal_positions=layout.literal_positions,
        continuous_positions=layout.continuous_positions,
    )


def _prepend_metadata_prefix(
    metadata_embedding: nn.Module,
    metadata_token_ids: torch.Tensor,
    routed: PackedLiteralPrefixEmbeddingResult,
    layout: PackedLiteralPrefixLayout,
    composed_content_positions: torch.Tensor,
    literal_terminal: torch.Tensor,
    routed_terminal: torch.Tensor,
    content_terminal: torch.Tensor,
) -> PackedLiteralPrefixEmbeddingResult:
    """Compose ``metadata, route code, coefficients`` for every document."""

    packed = metadata_embedding.forward_prepared_counted(
        metadata_token_ids,
        routed.values,
        layout,
        literal_terminal,
        routed_terminal,
    )
    content_positions = compose_counted_positions(
        packed.continuous_positions,
        routed.continuous_positions,
        content_terminal,
        composed_content_positions,
    )
    return PackedLiteralPrefixEmbeddingResult(
        values=packed.values,
        document_offsets=packed.document_offsets,
        local_ordinals=packed.local_ordinals,
        literal_positions=packed.literal_positions,
        continuous_positions=content_positions,
    )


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
        self.human_sand_execution_workspace = HumanSandExecutionWorkspace()
        self.encoder = ContinuousSITEncoder(
            config,
            human_sand_workspace=self.human_sand_execution_workspace,
            device=device,
            dtype=dtype,
        )
        self.decoder = ContinuousSITDecoder(
            config,
            human_sand_workspace=self.human_sand_execution_workspace,
            device=device,
            dtype=dtype,
        )
        self.sparsity_geometry_projection = ConfiguredProjection(
            5,
            config.hidden_dim,
            config.encoder_backbone.projection,
            seed_offset=30000,
            human_sand_workspace=self.human_sand_execution_workspace,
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
            human_sand_workspace=self.human_sand_execution_workspace,
            device=device,
            dtype=dtype,
        )
        self.b_epsilon_ztc_estimator = EpsilonZTCFieldEstimator(
            config.epsilon_ztc_field,
            input_dim=config.hidden_dim,
            human_sand_workspace=self.human_sand_execution_workspace,
            device=device,
            dtype=dtype,
        )
        self.epsilon_successor = (
            None
            if config.epsilon_successor is None
            else EpsilonSuccessorPredictor(
                config.epsilon_successor,
                input_dim=config.hidden_dim,
                human_sand_workspace=self.human_sand_execution_workspace,
                device=device,
                dtype=dtype,
            )
        )
        field_config = config.epsilon_ztc_field
        self.route_token_embedding = nn.Embedding(
            field_config.rvq_stage_count * field_config.rvq_codebook_size,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.config = config
        self.sparse_config = sparse_config
        self.register_buffer(
            "minimum_stream_scale",
            torch.tensor(
                [sparse_config.minimum_stream_scale],
                dtype=torch.int64,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "avoided_row_threshold",
            torch.tensor(
                [sparse_config.avoided_row_threshold],
                dtype=torch.int64,
                device=device,
            ),
            persistent=False,
        )

    def _allocate_execution_layout(
        self,
        reference: torch.Tensor,
        *,
        row_capacity: int,
        document_capacity: int,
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
            metadata_rows_per_document=(
                self.encoder.maximum_single_row_metadata_token_count
            ),
        )
        backbone_tiles = allocate_packed_attention_tile_layout(
            reference,
            compact_row_capacity=prefixes.metadata.local_ordinals.shape[0],
            expected_tile_count=document_capacity,
        )
        field_tiles = allocate_packed_attention_tile_layout(
            reference,
            compact_row_capacity=prefixes.field.local_ordinals.shape[0],
            expected_tile_count=document_capacity,
        )
        backbone_band = allocate_sparse_attention_band_tensors(
            prefixes.metadata.document_offsets,
            backbone_tiles.positions.view(-1),
            local_window=backbone_context_length,
        )
        field_band = allocate_sparse_attention_band_tensors(
            prefixes.field.document_offsets,
            field_tiles.positions.view(-1),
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
            backbone_tiles=backbone_tiles,
            backbone_band=backbone_band,
            backbone=build_sparse_packed_local_causal_block_mask_from_tensors(
                document_offsets=prefixes.metadata.document_offsets,
                positions=backbone_tiles.positions.view(-1),
                logical_row_terminal=metadata_logical_terminal,
                local_window=backbone_context_length,
                block_size=128,
                tensors=backbone_band,
            ),
            field_tiles=field_tiles,
            field_band=field_band,
            field_block_mask=(
                build_sparse_packed_local_causal_block_mask_from_tensors(
                    document_offsets=prefixes.field.document_offsets,
                    positions=field_tiles.positions.view(-1),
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
        document_capacity: int,
        scale_capacity: int,
    ) -> SparseMultiLODExecutionWorkspace:
        """Allocate one reusable high-water arena for the complete NFE."""

        route_arguments = dict(
            row_capacity=row_capacity,
            document_capacity=document_capacity,
            scale_capacity=scale_capacity,
            latent_dim=self.config.epsilon_ztc_field.rvq_document_latent_dim,
            stage_count=self.config.epsilon_ztc_field.rvq_stage_count,
            codebook_size=self.config.epsilon_ztc_field.rvq_codebook_size,
            feature_dtype=self.encoder.coefficient_projection_dtype,
        )
        projection_arguments = dict(
            row_capacity=row_capacity,
            coarse_width=self.config.patch_dimensions[0],
            detail_width=self.config.patch_dimensions[1],
            projected_width=self.config.hidden_dim,
            dtype=self.encoder.coefficient_projection_dtype,
        )
        field_config = self.config.epsilon_ztc_field
        rvq_arguments = dict(
            row_capacity=row_capacity,
            document_capacity=document_capacity,
            latent_dim=field_config.rvq_document_latent_dim,
            stage_count=field_config.rvq_stage_count,
            codebook_size=field_config.rvq_codebook_size,
            feature_dtype=self.encoder.coefficient_projection_dtype,
        )
        ground_truth_layout = self._allocate_execution_layout(
            reference,
            row_capacity=row_capacity,
            document_capacity=document_capacity,
            backbone_context_length=self.encoder.backbone.config.context_length,
            field_context_length=self.a_epsilon_ztc_estimator.context_length,
        )
        a_layout = self._allocate_execution_layout(
            reference,
            row_capacity=row_capacity,
            document_capacity=document_capacity,
            backbone_context_length=self.encoder.backbone.config.context_length,
            field_context_length=self.b_epsilon_ztc_estimator.context_length,
        )
        b_layout = self._allocate_execution_layout(
            reference,
            row_capacity=row_capacity,
            document_capacity=document_capacity,
            backbone_context_length=self.decoder.backbone.config.context_length,
            field_context_length=self.b_epsilon_ztc_estimator.context_length,
        )
        packed_row_capacity = a_layout.backbone_tiles.positions.numel()
        return SparseMultiLODExecutionWorkspace(
            a_route=allocate_counted_epsilon_ztc_route_workspace(
                reference,
                **route_arguments,
            ),
            b_route=allocate_counted_epsilon_ztc_route_workspace(
                reference,
                **route_arguments,
            ),
            ground_truth_projection=(
                allocate_counted_coefficient_projection_workspace(
                    reference,
                    **projection_arguments,
                )
            ),
            a_projection=allocate_counted_coefficient_projection_workspace(
                reference,
                **projection_arguments,
            ),
            decoder_projection=allocate_counted_coefficient_output_workspace(
                reference,
                row_capacity=row_capacity,
                hidden_dim=self.config.hidden_dim,
                coarse_width=self.config.patch_dimensions[0],
                detail_width=self.config.patch_dimensions[1],
                dtype=self.encoder.coefficient_projection_dtype,
            ),
            a_rvq=allocate_counted_epsilon_ztc_field_rvq_workspace(
                reference,
                **rvq_arguments,
            ),
            b_rvq=allocate_counted_epsilon_ztc_field_rvq_workspace(
                reference,
                **rvq_arguments,
            ),
            ground_truth_layout=ground_truth_layout,
            a_layout=a_layout,
            b_layout=b_layout,
            encoder_backbone=self.encoder.backbone.allocate_execution_workspace(
                row_capacity=packed_row_capacity,
                device=reference.device,
            ),
            decoder_backbone=self.decoder.backbone.allocate_execution_workspace(
                row_capacity=packed_row_capacity,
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
                query_capacity=row_capacity,
                source_capacity=row_capacity,
                document_capacity=document_capacity,
                scale_capacity=scale_capacity,
                value_width=max(self.config.patch_dimensions),
                latent_width=self.config.latent_dim,
                value_dtype=self.encoder.coefficient_projection_dtype,
                latent_dtype=self.encoder.coefficient_projection_dtype,
            ),
            a_to_b_field_location_join=(
                allocate_sparse_route_address_select_join_workspace(
                    reference,
                    query_capacity=row_capacity,
                    source_capacity=row_capacity,
                    width=4,
                    dtype=torch.float32,
                )
            ),
            a_to_b_field_precision_join=(
                allocate_sparse_route_address_select_join_workspace(
                    reference,
                    query_capacity=row_capacity,
                    source_capacity=row_capacity,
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
        fill_packed_attention_tile_layout(
            layout.backbone_tiles,
            layout.metadata_prefix.local_ordinals,
        )
        fill_sparse_attention_band_tensors(
            layout.backbone_band,
            layout.metadata_prefix.document_offsets,
            layout.backbone_tiles.positions.view(-1),
            layout.metadata_logical_terminal,
            document_count=(
                execution.content_document_offsets.shape[0] - 1
            ),
            local_window=layout.backbone_context_length,
        )
        fill_packed_attention_tile_layout(
            layout.field_tiles,
            layout.field_prefix.local_ordinals,
        )
        fill_sparse_attention_band_tensors(
            layout.field_band,
            layout.field_prefix.document_offsets,
            layout.field_tiles.positions.view(-1),
            layout.field_logical_terminal,
            document_count=(
                execution.content_document_offsets.shape[0] - 1
            ),
            local_window=layout.field_context_length,
        )
        return layout

    @staticmethod
    def _tile_sequence(
        packed: PackedLiteralPrefixEmbeddingResult,
        compact_terminal: torch.Tensor,
        tiles: PackedAttentionTileLayout,
    ) -> torch.Tensor:
        """Expose aggregate ragged rows through one bounded physical tile axis."""

        return counted_scatter_rows(
            packed.values,
            tiles.compact_to_tiled,
            compact_terminal,
            output_rows=tiles.positions.numel(),
            output_terminal=compact_terminal,
        )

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
        layout_geometry: torch.Tensor,
        workspace: SparseRouteTargetJoinWorkspace,
        scale_count: int,
    ) -> SparseRouteTargetJoin:
        """Join sampled rows to their sole coefficient-task presentation."""

        return sparse_route_target_join(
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
            layout_geometry=layout_geometry,
            workspace=workspace,
            scale_count=scale_count,
        )

    @staticmethod
    def _field_positions(
        scale_ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        """Encode stable scale/Morton addresses, independent of route density.

        Separate int64 coordinates preserve the complete scale and ordinal
        domains. Unlike packed sequence indices, they do not shift when an
        earlier policy edge is missed or added, so the same short field
        program means the same function in A, B, and public decoding.
        """

        return epsilon_ztc_field_positions(scale_ids, ordinals)

    def _route_token_rows(
        self,
        code: EpsilonZTCFieldRVQCode,
        workspace: SparseMultiLODIndexWorkspace,
        output_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Embed public RVQ IDs with their stage identity for causal prefixes."""

        codebook_size = self.config.epsilon_ztc_field.rvq_codebook_size
        fill_route_embedding_ids(
            workspace,
            code.token_ids,
            code.token_document_offsets,
            code.active_stage_counts,
            output_ids,
            codebook_size=codebook_size,
        )
        return self.route_token_embedding(output_ids)

    def _estimate_epsilon_ztc_program(
        self,
        estimator: EpsilonZTCFieldEstimator,
        rvq_workspace: CountedEpsilonZTCFieldRVQWorkspace,
        states: torch.Tensor,
        execution: SparseTreeExecution,
        encoder_execution_layout: SparseMultiLODEncoderExecutionLayout,
        index_workspace: SparseMultiLODIndexWorkspace,
        rvq_sampling_temperatures: torch.Tensor,
        rvq_active_stage_counts: torch.Tensor,
        rvq_rng_state: torch.Tensor,
    ) -> tuple[EpsilonZTCFieldEstimate, torch.Tensor, torch.Tensor]:
        """Apply the common field module once to one complete sparse stream."""

        header_states = self.sparsity_geometry_projection(
            index_workspace.field_geometry_log2
        )
        packed = _pack_causal_route_prefix(
            header_states,
            states,
            encoder_execution_layout.field_prefix,
            encoder_execution_layout.field_literal_terminal,
            encoder_execution_layout.content_logical_terminal,
        )
        tiled_states = self._tile_sequence(
            packed,
            encoder_execution_layout.field_logical_terminal,
            encoder_execution_layout.field_tiles,
        )
        estimate = estimator.forward_counted(
            PackedEpsilonZTCSequence(
                states=tiled_states,
                document_offsets=packed.document_offsets,
                positions=encoder_execution_layout.field_tiles.positions,
                query_indices=packed.continuous_positions,
                field_document_offsets=execution.content_document_offsets,
                field_positions=self._field_positions(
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
        return estimate, header_states, tiled_states

    def _sample_epsilon_ztc_route(
        self,
        estimator: EpsilonZTCFieldEstimator,
        workspace: CountedEpsilonZTCRouteWorkspace,
        program: EpsilonZTCFieldRVQEncoding,
        target_route: SparseTreeRoute,
        target_execution: SparseTreeExecution,
        target_execution_logical_terminal: torch.Tensor,
        target_log_critical_epsilon: torch.Tensor,
        log_relative_epsilon: torch.Tensor,
        rejection_w_own: torch.Tensor,
        rejection_w_sibling_deviation: torch.Tensor,
        rejection_w_concentration: torch.Tensor,
        rejection_budget: torch.Tensor,
        rejection_tiebreak_seed: torch.Tensor,
        rejection_minimum_threshold_scale: int,
        rejection_budget_minimum_scale: int,
        *,
        field_geometry: torch.Tensor,
        estimator_selections: torch.Tensor,
        scale_count: int,
    ) -> CountedEpsilonZTCRoute:
        """Execute the identical stable categorical route program for A or B."""

        return execute_stable_counted_epsilon_ztc_route(
            workspace=workspace,
            rvq=estimator.rvq,
            code=program.code,
            log_relative_epsilon=log_relative_epsilon,
            field_geometry=field_geometry,
            target_route=target_route,
            target_execution=target_execution,
            target_execution_logical_terminal=(
                target_execution_logical_terminal
            ),
            target_log_critical_epsilon=target_log_critical_epsilon,
            estimator_selections=estimator_selections,
            rejection_w_own=rejection_w_own,
            rejection_w_sibling_deviation=rejection_w_sibling_deviation,
            rejection_w_concentration=rejection_w_concentration,
            rejection_budget=rejection_budget,
            rejection_tiebreak_seed=rejection_tiebreak_seed,
            minimum_stream_scale=self.minimum_stream_scale,
            avoided_row_threshold=self.avoided_row_threshold,
            rejection_minimum_threshold_scale=(
                rejection_minimum_threshold_scale
            ),
            rejection_budget_minimum_scale=rejection_budget_minimum_scale,
            scale_count=scale_count,
        )

    def _sample_policy_presentation(
        self,
        estimator: EpsilonZTCFieldEstimator,
        route_workspace: CountedEpsilonZTCRouteWorkspace,
        join_workspace: SparseRouteTargetJoinWorkspace,
        program: EpsilonZTCFieldRVQEncoding,
        target_route: SparseTreeRoute,
        source_execution: SparseTreeExecution,
        source_execution_logical_terminal: torch.Tensor,
        source_values: torch.Tensor,
        source_log_critical_epsilon: torch.Tensor,
        source_valid_counts: torch.Tensor,
        log_relative_epsilon: torch.Tensor,
        rejection_w_own: torch.Tensor,
        rejection_w_sibling_deviation: torch.Tensor,
        rejection_w_concentration: torch.Tensor,
        rejection_budget: torch.Tensor,
        rejection_tiebreak_seed: torch.Tensor,
        rejection_minimum_threshold_scale: int,
        rejection_budget_minimum_scale: int,
        *,
        field_geometry: torch.Tensor,
        layout_geometry: torch.Tensor,
        estimator_selections: torch.Tensor,
        scale_count: int,
    ) -> tuple[CountedEpsilonZTCRoute, SparseRouteTargetJoin]:
        """Derive execution and value targets from one sampled ZTC program."""

        counted = self._sample_epsilon_ztc_route(
            estimator,
            route_workspace,
            program,
            target_route,
            source_execution,
            source_execution_logical_terminal,
            source_log_critical_epsilon,
            log_relative_epsilon,
            rejection_w_own,
            rejection_w_sibling_deviation,
            rejection_w_concentration,
            rejection_budget,
            rejection_tiebreak_seed,
            rejection_minimum_threshold_scale,
            rejection_budget_minimum_scale,
            field_geometry=field_geometry,
            estimator_selections=estimator_selections,
            scale_count=scale_count,
        )
        targets = self._join_policy_targets(
            counted.execution,
            source_execution,
            source_values,
            source_log_critical_epsilon,
            source_valid_counts,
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
        routed = _pack_causal_route_prefix(
            route_rows,
            content_rows,
            layout.route_prefix,
            layout.route_literal_terminal,
            layout.content_logical_terminal,
        )
        packed = _prepend_metadata_prefix(
            self.encoder.metadata_embedding,
            metadata.token_ids,
            routed,
            layout.metadata_prefix,
            layout.prefixes.composed_content_positions,
            layout.metadata_literal_terminal,
            layout.route_logical_terminal,
            layout.content_logical_terminal,
        )
        tiled_values = self._tile_sequence(
            packed,
            layout.metadata_logical_terminal,
            layout.backbone_tiles,
        )
        packed_terminal = layout.metadata_logical_terminal
        hidden = self.encoder.backbone(
            tiled_values,
            layout.backbone_tiles.positions,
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
                positions=layout.backbone_tiles.positions,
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
        document_scale_input_scales: torch.Tensor,
    ) -> tuple[SparseMultiLODDecoding, CountedEpsilonSuccessorSequence]:
        """Run the ordinary decoder backbone on one selected representation."""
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
        routed = _pack_causal_route_prefix(
            route_rows,
            content_states,
            layout.route_prefix,
            layout.route_literal_terminal,
            layout.content_logical_terminal,
        )
        packed = _prepend_metadata_prefix(
            self.decoder.metadata_embedding,
            metadata_token_ids,
            routed,
            layout.metadata_prefix,
            layout.prefixes.composed_content_positions,
            layout.metadata_literal_terminal,
            layout.route_logical_terminal,
            layout.content_logical_terminal,
        )
        tiled_values = self._tile_sequence(
            packed,
            layout.metadata_logical_terminal,
            layout.backbone_tiles,
        )
        packed_terminal = layout.metadata_logical_terminal
        hidden = self.decoder.backbone(
            tiled_values,
            layout.backbone_tiles.positions,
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
            scale_ids=execution.scale_ids,
            document_scale_input_scales=document_scale_input_scales,
        )
        return (
            SparseMultiLODDecoding(
                values=values,
                document_ids=execution.document_ids,
                scale_ids=execution.scale_ids,
                ordinals=execution.ordinals,
                logical_row_count=execution.logical_row_count,
                scale_offsets=execution.scale_offsets,
                scale_document_offsets=execution.scale_document_offsets,
                successor_masks=counted.route.successor_masks,
            ),
            CountedEpsilonSuccessorSequence(
                states=hidden,
                positions=layout.backbone_tiles.positions,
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
        streaming_source_execution = prepared.streaming_source_execution
        ground_truth = prepared.ground_truth_coefficients
        geometry = self._geometry_header(prepared)
        metadata = self.encoder.tokenize_metadata_rows(
            prepared.metadata_rvq_rows
        )
        decoded_metadata_rows = self.encoder.metadata_rvq.decode(
            metadata.token_ids,
            metadata.document_token_offsets,
        )
        fill_field_geometry_log2(workspace.indices, ground_truth.field_geometry)
        document_scale_input_scales = sparse_scale_input_scales_from_metadata_rows(
            decoded_metadata_rows,
            document_scale_counts=ground_truth.field_geometry[:, 4],
            scale_count=geometry.scale_count,
            fractional_bits=self.sparse_config.scale_normalization_fractional_bits,
            workspace=workspace.scale_decode,
        )

        ground_truth_layout = self._fill_execution_layout(
            workspace.ground_truth_layout,
            streaming_source_execution,
            metadata.document_token_offsets,
            sparsity_operands.a_rvq_active_stage_counts,
        )
        shallow_ground_truth = self.encoder.project_counted_sparse_rows(
            workspace.ground_truth_projection,
            values=tokens.values,
            valid_counts=tokens.valid_counts,
            document_ids=tokens.document_ids,
            scale_ids=tokens.scale_ids,
            document_scale_input_scales=tokens.document_scale_input_scales,
            source_to_sequence=(
                streaming_source_execution.source_to_sequence
            ),
            scale_offsets=streaming_source_execution.scale_offsets,
            logical_row_count=ground_truth_layout.content_logical_terminal,
            source_index_base=streaming_source_execution.sequence_index_base,
        )
        a_estimate, a_header_states, a_packed_states = (
            self._estimate_epsilon_ztc_program(
                self.a_epsilon_ztc_estimator,
                workspace.a_rvq,
                shallow_ground_truth,
                streaming_source_execution,
                ground_truth_layout,
                workspace.indices,
                sparsity_operands.a_rvq_sampling_temperatures,
                sparsity_operands.a_rvq_active_stage_counts,
                sparsity_operands.a_rvq_rng_state,
            )
        )
        a_program = a_estimate.program
        select_transport_route_code(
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
        a_transport_code = EpsilonZTCFieldRVQCode(
            token_ids=workspace.indices.a_transport_token_ids,
            token_document_offsets=(
                workspace.indices.a_transport_document_offsets[:
                    a_program.active_stage_counts.shape[0] + 1
                ]
            ),
            active_stage_counts=workspace.indices.a_transport_stage_counts[:
                a_program.active_stage_counts.shape[0]
            ],
        )
        a_route, a_targets = self._sample_policy_presentation(
            self.a_epsilon_ztc_estimator,
            workspace.a_route,
            workspace.joins.a_target_join,
            a_program,
            prepared.ground_truth_tree_route,
            source_execution,
            source_execution.logical_row_count,
            ground_truth.values,
            ground_truth.log_critical_epsilon,
            ground_truth.valid_counts,
            prepared.log_relative_epsilon,
            prepared.rejection_w_own,
            prepared.rejection_w_sibling_deviation,
            prepared.rejection_w_concentration,
            prepared.rejection_budget,
            prepared.rejection_tiebreak_seed,
            prepared.rejection_minimum_threshold_scale,
            prepared.rejection_budget_minimum_scale,
            field_geometry=ground_truth.field_geometry,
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
            values=a_targets.values,
            valid_counts=a_targets.valid_counts,
            document_ids=a_route.execution.document_ids,
            scale_ids=a_route.execution.scale_ids,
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
                workspace.indices,
                sparsity_operands.b_rvq_sampling_temperatures,
                sparsity_operands.b_rvq_active_stage_counts,
                sparsity_operands.b_rvq_rng_state,
            )
        )
        b_program = b_estimate.program
        select_transport_route_code(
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
        b_transport_code = EpsilonZTCFieldRVQCode(
            token_ids=workspace.indices.b_transport_token_ids,
            token_document_offsets=(
                workspace.indices.b_transport_document_offsets[:
                    b_program.active_stage_counts.shape[0] + 1
                ]
            ),
            active_stage_counts=workspace.indices.b_transport_stage_counts[:
                b_program.active_stage_counts.shape[0]
            ],
        )
        a_log_critical_epsilon_target = counted_scatter_rows(
            ground_truth.log_critical_epsilon,
            streaming_source_execution.source_to_sequence,
            streaming_source_execution.logical_row_count,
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
            self.b_epsilon_ztc_estimator,
            workspace.b_route,
            workspace.joins.b_target_join,
            b_program,
            a_route.route,
            a_route.execution,
            a_layout.content_logical_terminal,
            a_targets.values,
            a_targets.log_critical_epsilon,
            a_targets.valid_counts,
            prepared.log_relative_epsilon,
            prepared.rejection_w_own,
            prepared.rejection_w_sibling_deviation,
            prepared.rejection_w_concentration,
            prepared.rejection_budget,
            prepared.rejection_tiebreak_seed,
            prepared.rejection_minimum_threshold_scale,
            prepared.rejection_budget_minimum_scale,
            field_geometry=ground_truth.field_geometry,
            layout_geometry=ground_truth.coefficient_layout_geometry,
            estimator_selections=sparsity_operands.b_estimator_selections,
            scale_count=geometry.scale_count,
        )
        b_scale_major_latents = sparse_route_latent_join(
            query_documents=b_route.execution.document_ids,
            query_scales=b_route.execution.scale_ids,
            query_ordinals=b_route.execution.ordinals,
            logical_query_count=b_route.execution.logical_row_count,
            source_documents=a_route.execution.document_ids,
            source_scales=a_route.execution.scale_ids,
            source_ordinals=a_route.execution.ordinals,
            logical_source_count=a_route.execution.logical_row_count,
            source_to_sequence=a_route.execution.source_to_sequence,
            source_latents=a_content_latents,
            source_index_base=a_route.execution.sequence_index_base,
            workspace=workspace.joins.a_to_b_latent_join,
        )
        b_content_latents = counted_scatter_rows(
            b_scale_major_latents,
            b_route.execution.source_to_sequence,
            b_route.execution.logical_row_count,
            output_rows=b_scale_major_latents.shape[0],
        )
        on_policy_targets = SparseMultiLODOnPolicyTargets(
            route=b_route.route,
            execution=b_route.execution,
            values=b_targets.values,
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
            document_scale_input_scales,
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
                    positions=ground_truth_layout.field_tiles.positions,
                    query_indices=(
                        ground_truth_layout.field_prefix.continuous_positions
                    ),
                    block_mask=ground_truth_layout.field_block_mask,
                    packed_terminal=ground_truth_layout.field_logical_terminal,
                    query_terminal=(
                        streaming_source_execution.logical_row_count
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
        document_count = geometry.values.shape[0]
        fill_field_geometry_log2(workspace.indices, geometry.values)
        decoded_metadata_rows = self.encoder.metadata_rvq.decode(
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
        )
        document_scale_input_scales = sparse_scale_input_scales_from_metadata_rows(
            decoded_metadata_rows,
            document_scale_counts=geometry.values[:, 4],
            scale_count=geometry.scale_count,
            fractional_bits=self.sparse_config.scale_normalization_fractional_bits,
            workspace=workspace.scale_decode,
        )
        counted = execute_stable_counted_epsilon_ztc_route(
            workspace=workspace.b_route,
            rvq=self.b_epsilon_ztc_estimator.rvq,
            code=sparsity_operand,
            log_relative_epsilon=encoding.log_relative_epsilon,
            field_geometry=geometry.values,
            target_route=None,
            target_execution=None,
            target_execution_logical_terminal=None,
            target_log_critical_epsilon=None,
            estimator_selections=None,
            rejection_w_own=encoding.rejection_w_own,
            rejection_w_sibling_deviation=(
                encoding.rejection_w_sibling_deviation
            ),
            rejection_w_concentration=encoding.rejection_w_concentration,
            rejection_budget=encoding.rejection_budget,
            rejection_tiebreak_seed=encoding.rejection_tiebreak_seed,
            minimum_stream_scale=self.minimum_stream_scale,
            avoided_row_threshold=self.avoided_row_threshold,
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
            document_scale_input_scales,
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


__all__ = [
    "CountedRouteSupervision",
    "ContinuousSpectralImageTokenizer",
    "SparseMultiLODDecoding",
    "SparseMultiLODDecode",
    "SparseMultiLODEncoding",
    "SparseMultiLODEncoderExecutionLayout",
    "SparseMultiLODGeometryHeader",
    "SparseMultiLODForward",
    "SparseMultiLODAuxiliaryStates",
    "SparseMultiLODExecutionWorkspace",
    "SparseMultiLODOnPolicyTargets",
    "SparseMultiLODSITConfig",
]
