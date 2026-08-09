"""One-row/one-token SIT execution over sparse multi-LOD coefficient trees."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.factorized_projection import ConfiguredProjection
from de_fault_transformer.causal_auxiliary_head import (
    CausalSampleableCache,
)
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
    PackedIntegerMetadataTokens,
    straight_through_integer_atoms,
)
from de_fault_transformer.human_sand_execution import (
    HumanSandExecutionWorkspace,
)
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixEmbeddingResult,
    PackedLiteralPrefixLayout,
    prepare_packed_literal_prefix_layout,
)

from src.data.sparse_multilod import (
    SparseTreeRoute,
    SparseTreeRouteSample,
    SparseTreeExecution,
)
from src.data.sparse_ordered_lookup import sparse_ordered_lookup
from src.data.sparse_multilod_autoencoding import (
    SparseCoefficientAutoencodingBatch,
)
from src.data.sparse_multilod_autoencoding import (
    sparse_scale_input_scales_from_metadata_rows,
)
from src.data.sparse_frontier_sampling import (
    SparseFrontierEstimatorSequence,
)

from .epsilon_ztc_field import (
    EpsilonZTCFieldRVQCode,
    EpsilonZTCFieldRVQEncoding,
    EpsilonZTCFieldEstimator,
    PackedEpsilonZTCSequence,
    epsilon_ztc_mask_logits,
)
from .epsilon_ztc_route import (
    epsilon_ztc_field_positions,
    execute_counted_epsilon_ztc_route,
)
from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_decoder import (
    ContinuousSITDecoder,
)
from .spectral_image_tokenizer_encoder import (
    ContinuousSITEncoder,
    ContinuousSITEncoding,
)
from .sparse_packed_attention import (
    build_sparse_packed_local_causal_block_mask,
    build_sparse_packed_local_causal_block_mask_from_tensors,
)
from .sparse_encoder_layout_triton import (
    prepare_sparse_attention_band_tensors,
    prepare_sparse_encoder_prefix_tensors,
)
class SparseMultiLODEncoderExecutionLayout(NamedTuple):
    """Background-authored prefix placement and causal attention geometry."""

    route_prefix: PackedLiteralPrefixLayout
    metadata_prefix: PackedLiteralPrefixLayout
    backbone: BlockMask
    field_prefix: PackedLiteralPrefixLayout
    field_block_mask: BlockMask
    field_geometry_values: torch.Tensor
    document_scale_capacities: torch.Tensor
    coefficient_layout_geometry: torch.Tensor


class SparseFrontierPrediction(NamedTuple):
    """A-head successor logits and their explicit causal continuation."""

    logits: torch.Tensor
    cache: CausalSampleableCache


class SparseMetadataTokenization(NamedTuple):
    """Public metadata tokens and the descriptor rows they reconstruct."""

    tokens: PackedIntegerMetadataTokens
    decoded_rows: PackedIntegerDescriptorRows


class SparseRouteCodeStatistics(NamedTuple):
    """Per-stage occupancy statistics for one public route program."""

    perplexity: torch.Tensor
    codebook_utilization: torch.Tensor


class SampledEpsilonZTCRoute(NamedTuple):
    """B policy, its sparse latent operand, and exact execution topology."""

    policy: SparseTreeRouteSample
    content_latents: torch.Tensor
    execution: SparseTreeExecution


class DecodedEpsilonZTCRoute(NamedTuple):
    """Topology decoded from a public route program."""

    route: SparseTreeRoute
    execution: SparseTreeExecution


class SparseMultiLODEncoding(NamedTuple):
    """Public metadata, compact learned route, and one latent per policy row."""

    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    geometry: "SparseMultiLODGeometryHeader"
    geometry_word_count: int
    log_relative_epsilon: torch.Tensor
    content_latents: torch.Tensor
    tree_route_code: EpsilonZTCFieldRVQCode
    metadata_rvq_fit_loss: torch.Tensor
    route_fit_loss: torch.Tensor
    route_accuracy: torch.Tensor
    a_route_entropy_bits_per_document: torch.Tensor
    b_route_entropy_bits_per_document: torch.Tensor
    a_route_stage_perplexity: torch.Tensor
    b_route_stage_perplexity: torch.Tensor
    a_route_stage_codebook_utilization: torch.Tensor
    b_route_stage_codebook_utilization: torch.Tensor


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

    ``present`` distinguishes coefficient rows found in the sampled
    ground-truth tree from policy false positives, whose coefficient target is
    exactly zero. ``selected_ground_truth_row_count`` counts the join matches,
    so false negatives need no coefficient-sized selection mask.
    ``content_latents`` follows B's raw execution exactly; a B row absent from
    A carries the formal additive-identity latent and remains an ordinary
    reconstruction operand.
    """

    route: SparseTreeRoute
    execution: SparseTreeExecution
    values: torch.Tensor
    valid_counts: torch.Tensor
    input_scales: torch.Tensor
    present: torch.Tensor
    selected_ground_truth_row_count: torch.Tensor
    document_scale_input_scales: torch.Tensor
    content_latents: torch.Tensor


class SparseMultiLODEncoderForward(NamedTuple):
    """Sparse encoding plus states and causal successor-mask predictions."""

    encoding: SparseMultiLODEncoding
    successor_logits: torch.Tensor
    successor_targets: torch.Tensor
    policy_successor_logits: torch.Tensor
    policy_successor_targets: torch.Tensor
    on_policy_targets: SparseMultiLODOnPolicyTargets


class SparseMultiLODEncoderDNNForward(NamedTuple):
    """Static-shape learned encoder work preceding discrete B traversal."""

    metadata: PackedIntegerMetadataTokens
    geometry: SparseMultiLODGeometryHeader
    document_scale_input_scales: torch.Tensor
    encoded: ContinuousSITEncoding
    a_program: EpsilonZTCFieldRVQEncoding
    b_program: EpsilonZTCFieldRVQEncoding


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
    input_scales: torch.Tensor


class SparseMultiLODOutput(NamedTuple):
    encoding: SparseMultiLODEncoding
    decoding: SparseMultiLODDecoding



@dataclass(slots=True)
class SparseMultiLODSITConfig:
    """Open-depth address and compact public route-code dimensions."""

    frontier_prior_pseudocount: float
    scale_normalization_fractional_bits: int


def _pack_causal_route_prefix(
    route_rows: torch.Tensor,
    route_document_offsets: torch.Tensor,
    content_rows: torch.Tensor,
    layout: PackedLiteralPrefixLayout,
) -> PackedLiteralPrefixEmbeddingResult:
    """Place public route-code rows before the coefficients they govern."""

    if route_document_offsets.shape != layout.document_offsets.shape:
        raise ValueError("route prefix layout has the wrong document count")
    values = content_rows.new_empty(
        route_rows.shape[0] + content_rows.shape[0],
        content_rows.shape[-1],
    )
    values.index_copy_(
        0,
        layout.literal_positions,
        route_rows.to(content_rows.dtype),
    )
    values.index_copy_(0, layout.continuous_positions, content_rows)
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
    metadata_document_offsets: torch.Tensor,
    routed: PackedLiteralPrefixEmbeddingResult,
    layout: PackedLiteralPrefixLayout,
) -> PackedLiteralPrefixEmbeddingResult:
    """Compose ``metadata, route code, coefficients`` for every document."""

    if metadata_document_offsets.shape != layout.document_offsets.shape:
        raise ValueError("metadata prefix layout has the wrong document count")
    packed = metadata_embedding.forward_prepared(
        metadata_token_ids,
        routed.values,
        layout,
    )
    route_positions = packed.continuous_positions.index_select(
        0,
        routed.literal_positions,
    )
    content_positions = packed.continuous_positions.index_select(
        0,
        routed.continuous_positions,
    )
    return PackedLiteralPrefixEmbeddingResult(
        values=packed.values,
        document_offsets=packed.document_offsets,
        local_ordinals=packed.local_ordinals,
        literal_positions=torch.cat((
            packed.literal_positions,
            route_positions,
        )),
        continuous_positions=content_positions,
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
        if config.epsilon_successor is not None:
            raise ValueError(
                "sparse multi-LOD execution rejects the legacy categorical "
                "epsilon-successor estimator"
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
        field_config = config.epsilon_ztc_field
        self.route_token_embedding = nn.Embedding(
            field_config.rvq_stage_count * field_config.rvq_codebook_size,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.config = config
        self.sparse_config = sparse_config

    def _project_frontier_rows(
        self,
        sequence: SparseFrontierEstimatorSequence,
    ) -> torch.Tensor:
        """Apply the two statistically justified coefficient embeddings."""

        projection_dtype = self.encoder.coefficient_projection_dtype
        values = sequence.values.to(projection_dtype)
        valid = torch.arange(
            values.shape[-1], dtype=torch.int64, device=values.device
        )[None, :].lt(sequence.valid_counts[:, None])
        normalized = values.masked_fill(~valid, 0.0) * (
            sequence.input_scales.to(projection_dtype)
        )
        approximation = sequence.scale_ids.eq(0)
        detail = ~approximation
        return self.encoder.project_content_rows(
            (
                normalized[
                    approximation, : self.config.patch_dimensions[0]
                ],
                normalized[detail, : self.config.patch_dimensions[1]],
            ),
            (
                sequence.source_to_sequence[approximation],
                sequence.source_to_sequence[detail],
            ),
        )

    def _packed_frontier_prefill(
        self,
        sequence: SparseFrontierEstimatorSequence,
        states: torch.Tensor,
    ) -> PackedEpsilonZTCSequence:
        """Prepend one geometry row and bind the common field-head operand."""

        header_states = self.sparsity_geometry_projection(
            sequence.geometry_headers.add(1.0).log2().to(states.dtype)
        )
        header_offsets = torch.arange(
            sequence.geometry_headers.shape[0] + 1,
            dtype=torch.int64,
            device=states.device,
        )
        packed = _pack_causal_route_prefix(
            header_states,
            header_offsets,
            states,
            prepare_packed_literal_prefix_layout(
                header_offsets,
                sequence.document_offsets,
            ),
        )
        sequence_scale_ids = torch.empty_like(sequence.scale_ids).index_copy(
            0, sequence.source_to_sequence, sequence.scale_ids
        )
        sequence_ordinals = torch.empty_like(sequence.ordinals).index_copy(
            0, sequence.source_to_sequence, sequence.ordinals
        )
        return PackedEpsilonZTCSequence(
            states=packed.values,
            document_offsets=packed.document_offsets,
            positions=packed.local_ordinals,
            query_indices=packed.continuous_positions,
            field_document_offsets=sequence.document_offsets,
            field_positions=self._field_positions(
                sequence_scale_ids,
                sequence_ordinals,
            ),
            contextualizer_block_mask=(
                self.a_epsilon_ztc_estimator.build_block_mask(
                    packed.document_offsets,
                    packed.local_ordinals,
                )
            ),
        )

    def predict_frontier_successors(
        self,
        sequence: SparseFrontierEstimatorSequence,
    ) -> torch.Tensor:
        """Teacher-force the same direct field used by causal A rollout."""

        states = self._project_frontier_rows(sequence)
        field = self.a_epsilon_ztc_estimator.estimate_field(
            self._packed_frontier_prefill(sequence, states)
        )
        return epsilon_ztc_mask_logits(
            field.index_select(sequence.query_indices),
            sequence.conditions[:, 0],
        )

    @torch.no_grad()
    def sample_frontier_prefill(
        self,
        sequence: SparseFrontierEstimatorSequence,
    ) -> SparseFrontierPrediction:
        """Begin A rollout without RVQ fitting or an autograd graph."""

        states = self._project_frontier_rows(sequence)
        sampled = self.a_epsilon_ztc_estimator.sample_prefill(
            self._packed_frontier_prefill(sequence, states)
        )
        return SparseFrontierPrediction(
            logits=epsilon_ztc_mask_logits(
                sampled.field.index_select(sequence.query_indices),
                sequence.conditions[:, 0],
            ),
            cache=sampled.cache,
        )

    @torch.no_grad()
    def sample_frontier_append(
        self,
        sequence: SparseFrontierEstimatorSequence,
        state: CausalSampleableCache,
    ) -> SparseFrontierPrediction:
        """Append only the newly selected Morton frontier to A's cache."""

        states = self._project_frontier_rows(sequence)
        document_counts = sequence.document_offsets.diff().to(torch.int64)
        document_ids = torch.repeat_interleave(
            torch.arange(
                document_counts.shape[0],
                dtype=torch.int64,
                device=states.device,
            ),
            document_counts,
            output_size=states.shape[0],
        )
        positions = sequence.positions + state.next_positions.index_select(
            0, document_ids
        )
        sampled = self.a_epsilon_ztc_estimator.sample_append(
            states,
            sequence.document_offsets,
            positions,
            state,
        )
        return SparseFrontierPrediction(
            logits=epsilon_ztc_mask_logits(
                sampled.field.index_select(sequence.query_indices),
                sequence.conditions[:, 0],
            ),
            cache=sampled.cache,
        )

    def initialize_frontier_estimator_from_mask_counts_(
        self,
        mask_counts: torch.Tensor,
        log_relative_epsilon: torch.Tensor,
    ) -> None:
        """Install the observed sparse-tree mask law before meta-sampling."""

        for estimator in (
            self.a_epsilon_ztc_estimator,
            self.b_epsilon_ztc_estimator,
        ):
            estimator.initialize_from_mask_counts_(
                mask_counts,
                log_relative_epsilon,
                pseudocount=self.sparse_config.frontier_prior_pseudocount,
            )

    def _tokenize_metadata(
        self,
        prepared: SparseCoefficientAutoencodingBatch,
    ) -> SparseMetadataTokenization:
        """Emit a fixed learned RVQ prefix without residual correction."""

        rows = prepared.metadata_rvq_rows
        stage_count = self.config.metadata_rvq_stage_count
        if not 0 < stage_count <= len(self.encoder.metadata_rvq.codebooks):
            raise ValueError(
                "fixed metadata prefix requires at least one configured stage"
            )
        residual = rows.values.to(torch.int64)
        decoded_values = torch.zeros_like(residual)
        selected_ids = []
        fit_terms = []
        for codebook in tuple(
            self.encoder.metadata_rvq.codebooks
        )[:stage_count]:
            integer_atoms = straight_through_integer_atoms(codebook)
            source = residual.to(integer_atoms.dtype)
            squared_distance = (
                source[:, None, :] - integer_atoms[None, :, :]
            ).to(torch.float32).square().mean(dim=-1)
            selected_id = squared_distance.argmin(dim=-1)
            selected_ids.append(selected_id)
            selected_atom = integer_atoms.index_select(0, selected_id)
            source_float = source.to(torch.float32).detach()
            source_scale = source_float.square().mean(dim=-1).clamp_min(1.0)
            fit_terms.append(
                (
                    selected_atom.to(torch.float32) - source_float
                ).square().mean(dim=-1) / source_scale
            )
            selected_integer_atom = torch.round(
                codebook.detach()
            ).to(torch.int64).index_select(0, selected_id)
            decoded_values = decoded_values + selected_integer_atom
            residual = residual - selected_integer_atom
        stage_indices = torch.stack(tuple(selected_ids), dim=1)
        codebook_fit_loss = torch.stack(tuple(fit_terms), dim=1).mean()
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
        row_tokens = torch.cat((
            torch.full(
                (row_count, 1),
                layout.row_begin,
                dtype=torch.int64,
                device=rows.values.device,
            ),
            stage_indices
            + self.encoder.metadata_rvq.stage_offsets[None, :stage_count],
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
        ), dim=1)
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
        document_token_offsets = self._metadata_document_token_offsets(
            prepared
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
        metadata = PackedIntegerMetadataTokens(
            token_ids=token_ids,
            document_token_offsets=document_token_offsets,
            row_token_starts=row_token_starts,
            row_token_ends=row_token_starts + tokens_per_row,
            stage_indices=stage_indices,
            stage_counts=torch.full(
                (row_count,),
                stage_count,
                dtype=torch.int64,
                device=rows.values.device,
            ),
            codebook_fit_loss=codebook_fit_loss,
        )
        return SparseMetadataTokenization(
            tokens=metadata,
            decoded_rows=PackedIntegerDescriptorRows(
                values=decoded_values,
                document_row_offsets=rows.document_row_offsets,
            ),
        )

    def _metadata_document_token_offsets(
        self,
        prepared: SparseCoefficientAutoencodingBatch,
    ) -> torch.Tensor:
        """Derive public metadata framing offsets without tokenizing values."""

        document_row_offsets = (
            prepared.metadata_rvq_rows.document_row_offsets.to(torch.int64)
        )
        tokens_per_row = self.config.metadata_rvq_stage_count + 3
        document_count = document_row_offsets.shape[0] - 1
        return (
            document_row_offsets * tokens_per_row
            + 2 * torch.arange(
                document_count + 1,
                dtype=torch.int64,
                device=document_row_offsets.device,
            )
        )

    def prepare_encoder_execution_layout(
        self,
        prepared: SparseCoefficientAutoencodingBatch,
    ) -> SparseMultiLODEncoderExecutionLayout:
        """Prepare all source-prefix and attention geometry off the NFE path."""

        document_count = (
            prepared.ground_truth_coefficients.document_scale_counts.shape[0]
        )
        device = prepared.coefficient_tokens.content_document_offsets.device
        content_row_count = prepared.coefficient_tokens.row_count
        prefixes = prepare_sparse_encoder_prefix_tensors(
            prepared.coefficient_tokens.content_document_offsets,
            content_row_count=content_row_count,
            route_rows_per_document=(
                self.config.epsilon_ztc_field.rvq_stage_count
            ),
            metadata_rows_per_document=(
                self.config.metadata_rvq_stage_count + 5
            ),
        )
        route_prefix = prefixes.route
        metadata_prefix = prefixes.metadata
        field_prefix = prefixes.field
        backbone_mask_tensors = prepare_sparse_attention_band_tensors(
            metadata_prefix.document_offsets,
            metadata_prefix.local_ordinals,
            local_window=self.encoder.backbone.config.context_length,
        )
        field_mask_tensors = prepare_sparse_attention_band_tensors(
            field_prefix.document_offsets,
            field_prefix.local_ordinals,
            local_window=self.a_epsilon_ztc_estimator.context_length,
        )
        backbone_mask = (
            build_sparse_packed_local_causal_block_mask_from_tensors(
                document_offsets=metadata_prefix.document_offsets,
                positions=metadata_prefix.local_ordinals,
                local_window=self.encoder.backbone.config.context_length,
                block_size=128,
                tensors=backbone_mask_tensors,
            )
        )
        field_mask = build_sparse_packed_local_causal_block_mask_from_tensors(
            document_offsets=field_prefix.document_offsets,
            positions=field_prefix.local_ordinals,
            local_window=self.a_epsilon_ztc_estimator.context_length,
            block_size=128,
            tensors=field_mask_tensors,
        )
        geometry = self._geometry_header(prepared)
        ground_truth = prepared.ground_truth_coefficients
        field_geometry_values = ground_truth.field_geometry
        coefficient_layout_geometry = (
            ground_truth.coefficient_layout_geometry
        )
        document_scale_capacities = (
            ground_truth.scale_capacities
        )
        return SparseMultiLODEncoderExecutionLayout(
            route_prefix=route_prefix,
            metadata_prefix=metadata_prefix,
            backbone=backbone_mask,
            field_prefix=field_prefix,
            field_block_mask=field_mask,
            field_geometry_values=field_geometry_values,
            document_scale_capacities=document_scale_capacities,
            coefficient_layout_geometry=coefficient_layout_geometry,
        )

    def _route_code_statistics(
        self,
        program: EpsilonZTCFieldRVQEncoding,
    ) -> SparseRouteCodeStatistics:
        """Return per-stage perplexity and occupied codebook fraction."""

        field_config = self.config.epsilon_ztc_field
        stage_count = field_config.rvq_stage_count
        codebook_size = field_config.rvq_codebook_size
        ids = program.token_ids.reshape(-1, stage_count)
        perplexities = []
        utilizations = []
        for stage in range(stage_count):
            stage_ids = ids[:, stage]
            counts = torch.zeros(
                codebook_size,
                dtype=torch.float32,
                device=stage_ids.device,
            ).scatter_add_(
                0,
                stage_ids,
                torch.ones_like(stage_ids, dtype=torch.float32),
            )
            probability = counts / counts.sum().clamp_min(1.0)
            entropy = -(
                probability
                * probability.clamp_min(1.0e-12).log2()
            ).sum()
            perplexities.append(entropy.exp2())
            utilizations.append(
                counts.ne(0).to(torch.float32).mean()
            )
        return SparseRouteCodeStatistics(
            perplexity=torch.stack(tuple(perplexities)),
            codebook_utilization=torch.stack(tuple(utilizations)),
        )

    @staticmethod
    def _geometry_header(
        prepared: SparseCoefficientAutoencodingBatch,
    ) -> SparseMultiLODGeometryHeader:
        coefficients = prepared.ground_truth_coefficients
        return SparseMultiLODGeometryHeader(
            values=coefficients.field_geometry.to(torch.int64),
            scale_count=coefficients.scale_capacities.shape[1],
        )

    @staticmethod
    def _document_scale_capacities(
        geometry: SparseMultiLODGeometryHeader,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        values = geometry.values.to(device=device, dtype=torch.int64)
        scales = torch.arange(
            geometry.scale_count, dtype=torch.int64, device=device
        )
        levels = values[:, 2:3]
        exponents = torch.where(
            scales[None, :].eq(0),
            levels,
            levels - scales[None, :] + 1,
        ).clamp_min(0)
        spans = torch.ones_like(exponents).bitwise_left_shift(exponents)
        heights = torch.div(
            values[:, 0:1] + spans - 1, spans, rounding_mode="floor"
        )
        widths = torch.div(
            values[:, 1:2] + spans - 1, spans, rounding_mode="floor"
        )
        cells = heights * widths
        brick_width = values[:, 3:4]
        capacities = torch.div(
            cells + brick_width - 1,
            brick_width,
            rounding_mode="floor",
        )
        return torch.where(
            scales[None, :].lt(values[:, 4:5]),
            capacities,
            torch.zeros_like(capacities),
        )

    @staticmethod
    def _row_document_ids(
        offsets: torch.Tensor,
        row_count: int,
    ) -> torch.Tensor:
        counts = offsets.diff().to(torch.int64)
        return torch.repeat_interleave(
            torch.arange(
                counts.shape[0],
                dtype=torch.int64,
                device=offsets.device,
            ),
            counts,
            output_size=row_count,
        )

    def _align_policy_targets(
        self,
        prepared: SparseCoefficientAutoencodingBatch,
        route: SparseTreeRoute,
        execution: SparseTreeExecution,
        document_scale_input_scales: torch.Tensor,
        policy_content_latents: torch.Tensor,
        layout_geometry: torch.Tensor,
    ) -> SparseMultiLODOnPolicyTargets:
        """Join all B rows to GT by one packed (scale, document, ordinal) key."""

        target = prepared.ground_truth_coefficients
        document_count = target.document_scale_counts.shape[0]
        query_documents = execution.document_ids
        query_scales = execution.scale_ids
        query_ordinals = execution.ordinals
        query_geometry = layout_geometry.index_select(0, query_documents)
        levels = query_geometry[:, 2]
        shifts = torch.where(
            query_scales.eq(0), levels, levels - query_scales + 1
        ).clamp_min(0)
        divisors = torch.ones_like(shifts).bitwise_left_shift(shifts)
        heights = torch.div(
            query_geometry[:, 0] + divisors - 1,
            divisors,
            rounding_mode="floor",
        )
        widths = torch.div(
            query_geometry[:, 1] + divisors - 1,
            divisors,
            rounding_mode="floor",
        )
        cells_per_brick = query_geometry[:, 3]
        valid_cells = (
            heights * widths - query_ordinals * cells_per_brick
        ).clamp_min(0).minimum(cells_per_brick)
        query_valid_counts = (
            valid_cells
            * query_geometry[:, 4]
            * torch.where(
                query_scales.eq(0),
                torch.ones_like(query_scales),
                torch.full_like(query_scales, 3),
            )
        ).to(torch.int32)
        query_keys = query_scales * document_count + query_documents
        target_keys = target.scale_ids * document_count + target.document_ids
        target_indices, target_present = sparse_ordered_lookup(
            query_keys,
            query_ordinals,
            target_keys,
            target.ordinals,
            logical_query_count=execution.logical_row_count,
            logical_source_count=target.logical_row_count,
        )
        gathered_values = target.values.index_select(0, target_indices)
        gathered_valid_counts = target.valid_counts.index_select(
            0, target_indices
        ).to(torch.int32)
        row_input_scales = document_scale_input_scales[
            query_documents, query_scales
        ][:, None]
        return SparseMultiLODOnPolicyTargets(
            route=route,
            execution=execution,
            values=torch.where(
                target_present[:, None],
                gathered_values,
                torch.zeros_like(gathered_values),
            ),
            valid_counts=torch.where(
                target_present, gathered_valid_counts, query_valid_counts
            ),
            input_scales=row_input_scales,
            present=target_present,
            selected_ground_truth_row_count=(
                target_present.to(torch.int64).sum()
            ),
            document_scale_input_scales=document_scale_input_scales,
            content_latents=policy_content_latents,
        )

    def _project_coefficient_tokens(
        self,
        tokens,
    ) -> torch.Tensor:
        """Project one flat A-sampled row program in one grouped model call."""

        projection_dtype = self.encoder.coefficient_projection_dtype
        approximation = tokens.scale_ids.eq(0)
        detail = ~approximation
        approximation_values = tokens.values[
            approximation, : self.config.patch_dimensions[0]
        ].to(projection_dtype) * tokens.input_scales[approximation].to(
            projection_dtype
        )
        detail_values = tokens.values[
            detail, : self.config.patch_dimensions[1]
        ].to(projection_dtype) * tokens.input_scales[detail].to(
            projection_dtype
        )
        return self.encoder.project_content_rows(
            (approximation_values, detail_values),
            (
                tokens.source_to_sequence[approximation]
                - tokens.sequence_index_base,
                tokens.source_to_sequence[detail] - tokens.sequence_index_base,
            ),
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
    ) -> torch.Tensor:
        """Embed public RVQ IDs with their stage identity for causal prefixes."""

        stage_count = self.config.epsilon_ztc_field.rvq_stage_count
        codebook_size = self.config.epsilon_ztc_field.rvq_codebook_size
        stages = torch.arange(
            code.token_ids.shape[0],
            dtype=torch.int64,
            device=code.token_ids.device,
        ).remainder(stage_count)
        return self.route_token_embedding(
            stages * codebook_size + code.token_ids.to(torch.int64)
        )

    def _estimate_epsilon_ztc_program(
        self,
        estimator: EpsilonZTCFieldEstimator,
        states: torch.Tensor,
        execution: SparseTreeExecution,
        geometry: SparseMultiLODGeometryHeader,
        encoder_execution_layout: SparseMultiLODEncoderExecutionLayout,
    ) -> EpsilonZTCFieldRVQEncoding:
        """Apply the common field module once to one complete sparse stream."""

        geometry_values = encoder_execution_layout.field_geometry_values
        header_states = self.sparsity_geometry_projection(
            geometry_values.add(1.0).log2().to(states.dtype)
        )
        header_offsets = torch.arange(
            geometry_values.shape[0] + 1,
            dtype=torch.int64,
            device=states.device,
        )
        packed = _pack_causal_route_prefix(
            header_states,
            header_offsets,
            states,
            encoder_execution_layout.field_prefix,
        )
        estimate = estimator(
            PackedEpsilonZTCSequence(
                states=packed.values,
                document_offsets=packed.document_offsets,
                positions=packed.local_ordinals,
                query_indices=packed.continuous_positions,
                field_document_offsets=execution.content_document_offsets,
                field_positions=self._field_positions(
                    execution.sequence_scale_ids,
                    execution.sequence_ordinals,
                ),
                contextualizer_block_mask=(
                    encoder_execution_layout.field_block_mask
                ),
            )
        )
        return estimate.program

    def _sample_epsilon_ztc_route(
        self,
        content_latents: torch.Tensor,
        program: EpsilonZTCFieldRVQEncoding,
        target_route: SparseTreeRoute,
        source_execution: SparseTreeExecution,
        log_relative_epsilon: torch.Tensor,
        *,
        document_scale_capacities: torch.Tensor,
        estimator_probability: float | None,
        temperature: float,
        generator: torch.Generator | None,
    ) -> SampledEpsilonZTCRoute:
        """Run raw B and bind every selected row to A value or identity."""
        counted = execute_counted_epsilon_ztc_route(
            rvq=self.b_epsilon_ztc_estimator.rvq,
            code=program.code,
            log_relative_epsilon=log_relative_epsilon,
            document_scale_capacities=document_scale_capacities,
            target_route=target_route,
            straight_through_field=program.field,
            straight_through_execution=source_execution,
            estimator_probability=estimator_probability,
            temperature=temperature,
            generator=generator,
        )
        document_count = document_scale_capacities.shape[0]
        query_keys = (
            counted.execution.scale_ids * document_count
            + counted.execution.document_ids
        )
        source_keys = (
            source_execution.scale_ids * document_count
            + source_execution.document_ids
        )
        source_indices, source_present = sparse_ordered_lookup(
            query_keys,
            counted.execution.ordinals,
            source_keys,
            source_execution.ordinals,
            logical_query_count=counted.execution.logical_row_count,
            logical_source_count=source_execution.logical_row_count,
        )
        source_sequence_indices = (
            source_execution.source_to_sequence.index_select(
                0, source_indices
            )
            - source_execution.sequence_index_base
        )
        source_sequence_indices = torch.where(
            source_present,
            source_sequence_indices,
            torch.zeros_like(source_sequence_indices),
        )
        gathered = content_latents.index_select(0, source_sequence_indices)
        # A missing a B-selected address is the model's ordinary on-policy
        # mistake: B receives the additive-identity latent and the losses see
        # the unmodified B topology.
        scale_major_latents = torch.where(
            source_present[:, None], gathered, torch.zeros_like(gathered)
        )
        sampled_content_latents = scale_major_latents.new_empty(
            scale_major_latents.shape
        ).index_copy(
            0,
            counted.execution.source_to_sequence,
            scale_major_latents,
        )
        return SampledEpsilonZTCRoute(
            policy=SparseTreeRouteSample(
                route=counted.route,
                successor_logits=counted.successor_logits,
                successor_targets=counted.successor_targets,
            ),
            content_latents=sampled_content_latents,
            execution=counted.execution,
        )

    def encode_dnn_with_auxiliary(
        self,
        prepared: SparseCoefficientAutoencodingBatch,
        execution_layout: SparseMultiLODEncoderExecutionLayout,
    ) -> SparseMultiLODEncoderDNNForward:
        tokens = prepared.coefficient_tokens
        metadata_result = self._tokenize_metadata(prepared)
        metadata = metadata_result.tokens
        decoded_metadata = metadata_result.decoded_rows
        geometry = self._geometry_header(prepared)
        document_scale_capacities = execution_layout.document_scale_capacities
        document_scale_input_scales = (
            sparse_scale_input_scales_from_metadata_rows(
                decoded_metadata,
                document_scale_counts=(
                    execution_layout.field_geometry_values[:, 4]
                ),
                scale_count=geometry.scale_count,
                fractional_bits=(
                    self.sparse_config.scale_normalization_fractional_bits
                ),
            )
        )
        coefficient_rows = self._project_coefficient_tokens(tokens)
        source_execution = prepared.source_execution
        a_program = self._estimate_epsilon_ztc_program(
            self.a_epsilon_ztc_estimator,
            coefficient_rows,
            source_execution,
            geometry,
            execution_layout,
        )
        routed = _pack_causal_route_prefix(
            self._route_token_rows(a_program.code),
            a_program.token_document_offsets,
            coefficient_rows,
            execution_layout.route_prefix,
        )
        packed = _prepend_metadata_prefix(
            self.encoder.metadata_embedding,
            metadata.token_ids,
            metadata.document_token_offsets,
            routed,
            execution_layout.metadata_prefix,
        )
        hidden = self.encoder.backbone(
            packed.values,
            packed.local_ordinals,
            execution_layout.backbone,
        )
        content_hidden = hidden.index_select(0, packed.continuous_positions)
        encoded = ContinuousSITEncoding(
            metadata_token_ids=metadata.token_ids,
            metadata_document_offsets=metadata.document_token_offsets,
            content_latents=self.encoder.latent_projection(content_hidden),
            content_document_offsets=tokens.content_document_offsets,
            metadata_rvq_fit_loss=metadata.codebook_fit_loss,
        )
        b_program = self._estimate_epsilon_ztc_program(
            self.b_epsilon_ztc_estimator,
            self.decoder.latent_embedding(encoded.content_latents),
            source_execution,
            geometry,
            execution_layout,
        )
        return SparseMultiLODEncoderDNNForward(
            metadata=metadata,
            geometry=geometry,
            document_scale_input_scales=document_scale_input_scales,
            encoded=encoded,
            a_program=a_program,
            b_program=b_program,
        )

    def encode_with_auxiliary(
        self,
        prepared: SparseCoefficientAutoencodingBatch,
        execution_layout: SparseMultiLODEncoderExecutionLayout,
        *,
        route_estimator_probability: float | None = None,
        route_sampling_temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> SparseMultiLODEncoderForward:
        dnn = self.encode_dnn_with_auxiliary(prepared, execution_layout)
        tokens = prepared.coefficient_tokens
        metadata = dnn.metadata
        geometry = dnn.geometry
        document_scale_input_scales = dnn.document_scale_input_scales
        encoded = dnn.encoded
        a_program = dnn.a_program
        b_program = dnn.b_program
        source_execution = prepared.source_execution
        document_scale_capacities = execution_layout.document_scale_capacities
        a_route_statistics = self._route_code_statistics(a_program)
        b_route_statistics = self._route_code_statistics(b_program)
        sampled = self._sample_epsilon_ztc_route(
            encoded.content_latents,
            b_program,
            prepared.ground_truth_tree_route,
            source_execution,
            prepared.log_relative_epsilon,
            document_scale_capacities=document_scale_capacities,
            estimator_probability=route_estimator_probability,
            temperature=route_sampling_temperature,
            generator=generator,
        )
        sampled_policy = sampled.policy
        sampled_content_latents = sampled.content_latents
        policy_execution = sampled.execution
        policy_route = sampled_policy.route
        policy_targets = self._align_policy_targets(
            prepared,
            policy_route,
            policy_execution,
            document_scale_input_scales,
            sampled_content_latents,
            execution_layout.coefficient_layout_geometry,
        )
        source_row_epsilon = prepared.log_relative_epsilon.index_select(
            0, tokens.document_ids
        )
        row_log_relative_epsilon = source_row_epsilon.new_empty(
            source_row_epsilon.shape
        ).index_copy(
            0, tokens.source_to_sequence, source_row_epsilon
        )
        sequence_successor_logits = epsilon_ztc_mask_logits(
            a_program.field,
            row_log_relative_epsilon,
        )
        successor_logits = sequence_successor_logits.index_select(
            0, tokens.source_to_sequence - tokens.sequence_index_base
        )
        successor_targets = tokens.successor_masks.to(torch.int64)
        public_encoding = SparseMultiLODEncoding(
            metadata_token_ids=encoded.metadata_token_ids,
            metadata_document_offsets=(
                encoded.metadata_document_offsets
            ),
            geometry=geometry,
            geometry_word_count=(
                geometry.word_count
                + prepared.log_relative_epsilon.numel()
                + geometry.scale_count
            ),
            log_relative_epsilon=prepared.log_relative_epsilon,
            content_latents=sampled_content_latents,
            tree_route_code=b_program.code,
            metadata_rvq_fit_loss=(
                encoded.metadata_rvq_fit_loss
            ),
            route_fit_loss=0.5 * (
                a_program.fit_loss + b_program.fit_loss
            ),
            route_accuracy=(
                successor_logits.argmax(dim=-1)
                .eq(successor_targets)
                .to(torch.float32)
                .mean()
            ),
            a_route_entropy_bits_per_document=(
                a_program.entropy_bits_per_document
            ),
            b_route_entropy_bits_per_document=(
                b_program.entropy_bits_per_document
            ),
            a_route_stage_perplexity=a_route_statistics.perplexity,
            b_route_stage_perplexity=b_route_statistics.perplexity,
            a_route_stage_codebook_utilization=(
                a_route_statistics.codebook_utilization
            ),
            b_route_stage_codebook_utilization=(
                b_route_statistics.codebook_utilization
            ),
        )
        return SparseMultiLODEncoderForward(
            encoding=public_encoding,
            successor_logits=successor_logits,
            successor_targets=successor_targets,
            policy_successor_logits=sampled_policy.successor_logits,
            policy_successor_targets=sampled_policy.successor_targets,
            on_policy_targets=policy_targets,
        )

    def encode(
        self,
        prepared: SparseCoefficientAutoencodingBatch,
        execution_layout: SparseMultiLODEncoderExecutionLayout,
    ) -> SparseMultiLODEncoding:
        return self.encode_with_auxiliary(
            prepared,
            execution_layout,
        ).encoding

    def _decode_execution(
        self,
        encoding: SparseMultiLODEncoding,
        route: SparseTreeRoute,
        execution: SparseTreeExecution,
        document_scale_input_scales: torch.Tensor,
    ) -> SparseMultiLODDecoding:
        """Decode one already-lowered sparse execution without reparsing it."""

        content_states = self.decoder.latent_embedding(
            encoding.content_latents
        )
        route_rows = self._route_token_rows(encoding.tree_route_code)
        route_prefix_layout = prepare_packed_literal_prefix_layout(
            encoding.tree_route_code.token_document_offsets,
            execution.content_document_offsets,
        )
        routed = _pack_causal_route_prefix(
            route_rows,
            encoding.tree_route_code.token_document_offsets,
            content_states,
            route_prefix_layout,
        )
        metadata_prefix_layout = prepare_packed_literal_prefix_layout(
            encoding.metadata_document_offsets,
            route_prefix_layout.document_offsets,
        )
        packed = _prepend_metadata_prefix(
            self.decoder.metadata_embedding,
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
            routed,
            metadata_prefix_layout,
        )
        content_indices = packed.continuous_positions
        backbone_mask = build_sparse_packed_local_causal_block_mask(
            document_offsets=metadata_prefix_layout.document_offsets,
            document_ids=self._row_document_ids(
                metadata_prefix_layout.document_offsets,
                metadata_prefix_layout.local_ordinals.shape[0],
            ),
            positions=metadata_prefix_layout.local_ordinals,
            local_window=self.decoder.backbone.config.context_length,
        )
        hidden = self.decoder.backbone(
            packed.values,
            packed.local_ordinals,
            backbone_mask,
        )
        row_scales = document_scale_input_scales[
            execution.document_ids, execution.scale_ids
        ][:, None]
        content_hidden = hidden.index_select(0, content_indices)
        approximation = execution.scale_ids.eq(0)
        detail = ~approximation
        coarse_values, detail_values = self.decoder.project_content_rows(
            content_hidden,
            (
                execution.source_to_sequence[approximation],
                execution.source_to_sequence[detail],
            ),
        )
        width = max(self.config.patch_dimensions)
        padded_coarse = coarse_values.new_zeros((coarse_values.shape[0], width))
        padded_coarse[:, : coarse_values.shape[1]] = coarse_values
        normalized_values = torch.cat((padded_coarse, detail_values), dim=0)
        return SparseMultiLODDecoding(
            values=normalized_values / row_scales.to(normalized_values.dtype),
            document_ids=execution.document_ids,
            scale_ids=execution.scale_ids,
            ordinals=execution.ordinals,
            logical_row_count=execution.logical_row_count,
            scale_offsets=execution.scale_offsets,
            scale_document_offsets=execution.scale_document_offsets,
            successor_masks=route.successor_masks,
            input_scales=row_scales,
        )

    def _decode_epsilon_ztc_route(
        self,
        code: EpsilonZTCFieldRVQCode,
        log_relative_epsilon: torch.Tensor,
        document_scale_capacities: torch.Tensor,
    ) -> DecodedEpsilonZTCRoute:
        """Invoke the same counted route operation used by training B."""

        counted = execute_counted_epsilon_ztc_route(
            rvq=self.b_epsilon_ztc_estimator.rvq,
            code=code,
            log_relative_epsilon=log_relative_epsilon,
            document_scale_capacities=document_scale_capacities,
            target_route=None,
            straight_through_field=None,
            straight_through_execution=None,
            estimator_probability=None,
            temperature=1.0,
            generator=None,
        )
        return DecodedEpsilonZTCRoute(
            route=counted.route,
            execution=counted.execution,
        )

    def decode(
        self,
        encoding: SparseMultiLODEncoding,
    ) -> SparseMultiLODDecoding:
        decoded_metadata = self.encoder.metadata_rvq.decode(
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
        )
        document_scale_input_scales = (
            sparse_scale_input_scales_from_metadata_rows(
                decoded_metadata,
                document_scale_counts=(
                    encoding.geometry.admitted_scale_counts
                ),
                scale_count=encoding.geometry.scale_count,
                fractional_bits=(
                    self.sparse_config.scale_normalization_fractional_bits
                ),
            )
        )
        document_scale_capacities = self._document_scale_capacities(
            encoding.geometry,
            device=encoding.content_latents.device,
        )
        source = self._decode_epsilon_ztc_route(
            encoding.tree_route_code,
            encoding.log_relative_epsilon,
            document_scale_capacities,
        )
        return self._decode_execution(
            encoding,
            source.route,
            source.execution,
            document_scale_input_scales,
        )

    def decode_on_policy(
        self,
        encoding: SparseMultiLODEncoding,
        policy: SparseMultiLODOnPolicyTargets,
    ) -> SparseMultiLODDecoding:
        """Decode the explicit mixed B policy selected by the curriculum.

        This route is constructed before content packing and contains every
        learned mistake selected by meta-sampling. It is not an exact target
        route and performs no correction after routing.
        """

        decoded_metadata = self.encoder.metadata_rvq.decode(
            encoding.metadata_token_ids,
            encoding.metadata_document_offsets,
        )
        document_scale_input_scales = (
            sparse_scale_input_scales_from_metadata_rows(
                decoded_metadata,
                document_scale_counts=(
                    encoding.geometry.admitted_scale_counts
                ),
                scale_count=encoding.geometry.scale_count,
                fractional_bits=(
                    self.sparse_config.scale_normalization_fractional_bits
                ),
            )
        )
        return self._decode_execution(
            encoding._replace(
                content_latents=policy.content_latents,
            ),
            policy.route,
            policy.execution,
            document_scale_input_scales,
        )


    def forward(
        self,
        prepared: SparseCoefficientAutoencodingBatch,
        execution_layout: SparseMultiLODEncoderExecutionLayout,
    ) -> SparseMultiLODOutput:
        encoder_forward = self.encode_with_auxiliary(
            prepared,
            execution_layout,
        )
        return SparseMultiLODOutput(
            encoding=encoder_forward.encoding,
            decoding=self.decode(encoder_forward.encoding),
        )

    def initialize_metadata_rvq_from_rows_(
        self,
        metadata_rvq_values: torch.Tensor,
    ) -> None:
        self.encoder.initialize_metadata_rvq_from_rows_(metadata_rvq_values)


__all__ = [
    "DecodedEpsilonZTCRoute",
    "SampledEpsilonZTCRoute",
    "SparseFrontierPrediction",
    "SparseMetadataTokenization",
    "SparseMultiLODContinuousSpectralImageTokenizer",
    "SparseMultiLODDecoding",
    "SparseMultiLODEncoderDNNForward",
    "SparseMultiLODEncoderForward",
    "SparseMultiLODEncoding",
    "SparseMultiLODEncoderExecutionLayout",
    "SparseMultiLODGeometryHeader",
    "SparseMultiLODOnPolicyTargets",
    "SparseMultiLODOutput",
    "SparseMultiLODSITConfig",
    "SparseRouteCodeStatistics",
]
