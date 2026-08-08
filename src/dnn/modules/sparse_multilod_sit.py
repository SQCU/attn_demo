"""One-row/one-token SIT execution over sparse multi-LOD coefficient trees."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from de_fault_transformer.causal_auxiliary_head import (
    CausalAuxiliaryExecutionLayout,
)
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
    PackedIntegerMetadataTokens,
    straight_through_integer_atoms,
)
from de_fault_transformer.packed_literal_prefix import (
    PackedLiteralPrefixEmbeddingResult,
    PackedLiteralPrefixLayout,
    prepare_packed_literal_prefix_layout,
)

from src.data.sparse_multilod import (
    SparseCoefficientRows,
    SparseTreeRoute,
    SparseTreeRouteSample,
    SparseTreeExecution,
    SparseTreeTraversalState,
    advance_sparse_tree_traversal,
    begin_sparse_tree_traversal,
)
from src.data.sparse_ordered_lookup import sparse_ordered_lookup
from src.data.sparse_multilod_autoencoding import PreparedSparseMultiLOD
from src.data.sparse_multilod_autoencoding import (
    sparse_scale_input_scales_from_metadata_rows,
)
from src.data.sparse_frontier_sampling import SparseFrontierEstimatorSequence

from .epsilon_ztc_field import (
    ContinuousEpsilonZTCField,
    EpsilonZTCFieldRVQCode,
    EpsilonZTCFieldRVQEncoding,
    EpsilonZTCFieldEstimator,
    PackedEpsilonZTCSequence,
    epsilon_ztc_mask_logits,
)
from .spectral_image_tokenizer_config import ContinuousSITConfig
from .spectral_image_tokenizer_decoder import (
    ContinuousSITDecoder,
)
from .spectral_image_tokenizer_encoder import (
    ContinuousSITEncoder,
    ContinuousSITEncoding,
)
from .spectral_image_tokenizer_transformer import (
    PackedCausalExecutionLayout,
    prepare_shared_quack_training_workspace_,
)


class SparseMultiLODEncoderExecutionLayout(NamedTuple):
    """Background-authored prefix placement and causal attention geometry."""

    route_prefix: PackedLiteralPrefixLayout
    metadata_prefix: PackedLiteralPrefixLayout
    backbone: PackedCausalExecutionLayout
    field_prefix: PackedLiteralPrefixLayout
    field_contextualizer: CausalAuxiliaryExecutionLayout
    field_geometry_values: torch.Tensor
    document_scale_capacities: torch.Tensor
    b_route_root: SparseTreeTraversalState
    coefficient_layout_geometry: torch.Tensor


class SparseMultiLODEncoding(NamedTuple):
    """Public metadata, compact learned route, and one latent per policy row."""

    metadata_token_ids: torch.Tensor
    metadata_document_offsets: torch.Tensor
    geometry: "SparseMultiLODGeometryHeader"
    geometry_word_count: int
    log_relative_epsilon: torch.Tensor
    content_latents: torch.Tensor
    content_document_offsets: torch.Tensor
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
    """Exact counted task extents, never predicted by the DNN.

    These five integer words per document bound sparse execution without
    allocating any tensor over the coefficient address space.
    """

    heights: tuple[int, ...]
    widths: tuple[int, ...]
    full_levels: tuple[int, ...]
    cells_per_brick: tuple[int, ...]
    admitted_scale_counts: tuple[int, ...]

    @property
    def scale_count(self) -> int:
        return max(self.admitted_scale_counts)

    @property
    def word_count(self) -> int:
        return 5 * len(self.heights)


class SparseMultiLODOnPolicyTargets(NamedTuple):
    """Sparse targets aligned to the B route actually executed by the model.

    ``scale_present`` distinguishes coefficient rows found in the sampled
    ground-truth tree from policy false positives, whose coefficient target is
    exactly zero. ``ground_truth_selected`` identifies false negatives without
    allocating any tensor over unvisited coefficient capacity.
    """

    route: SparseTreeRoute
    execution: SparseTreeExecution
    scale_values: tuple[torch.Tensor, ...]
    scale_valid_counts: tuple[torch.Tensor, ...]
    scale_input_scales: tuple[torch.Tensor, ...]
    scale_present: tuple[torch.Tensor, ...]
    ground_truth_selected: tuple[torch.Tensor, ...]
    document_scale_input_scales: torch.Tensor
    content_latents: torch.Tensor


class SparseMultiLODEncoderForward(NamedTuple):
    """Sparse encoding plus states and causal successor-mask predictions."""

    encoding: SparseMultiLODEncoding
    successor_logits: torch.Tensor
    successor_targets: torch.Tensor
    policy_successor_logits: torch.Tensor
    policy_successor_targets: torch.Tensor
    policy_successor_active: torch.Tensor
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

    scale_values: tuple[torch.Tensor, ...]
    scale_ordinals: tuple[torch.Tensor, ...]
    scale_document_offsets: tuple[torch.Tensor, ...]
    scale_successor_masks: tuple[torch.Tensor, ...]
    scale_input_scales: tuple[torch.Tensor, ...]
    scale_active: tuple[torch.Tensor, ...] = ()


class SparseMultiLODOutput(NamedTuple):
    encoding: SparseMultiLODEncoding
    decoding: SparseMultiLODDecoding



@dataclass(frozen=True, slots=True)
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
        self.sparsity_geometry_projection = nn.Linear(
            5,
            config.hidden_dim,
            bias=config.projection_bias,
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
        self.epsilon_ztc_estimators = nn.ModuleList(tuple(
            EpsilonZTCFieldEstimator(
                config.epsilon_ztc_field,
                input_dim=config.hidden_dim,
                device=device,
                dtype=dtype,
            )
            for _ in range(2)
        ))
        field_config = config.epsilon_ztc_field
        self.route_token_embedding = nn.Embedding(
            field_config.rvq_stage_count * field_config.rvq_codebook_size,
            config.hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.config = config
        self.sparse_config = sparse_config

    def predict_frontier_successors(
        self,
        sequence: SparseFrontierEstimatorSequence,
    ) -> torch.Tensor:
        """Run A on the complete coarse-to-fine causal coefficient prefix."""

        device = sequence.scale_ids.device
        projection_dtype = self.encoder.coefficient_projection_dtype
        # There may be thousands of independent (document, scale) groups, but
        # there are exactly two embedding parameter sets: scale zero and the
        # statistically normalized shared detail projection.  Gather each
        # parameter class into one ragged operand instead of launching one
        # tiny GEMM and one index-copy for every group.
        grouped = ([], [])
        for rows, sequence_indices, scale in zip(
            sequence.row_groups,
            sequence.row_group_sequence_indices,
            sequence.row_group_scales,
            strict=True,
        ):
            grouped[0 if scale == 0 else 1].append((rows, sequence_indices))
        type_values = []
        type_indices = []
        for projection_index, members in enumerate(grouped):
            if members:
                values = torch.cat(tuple(
                    rows.values for rows, _ in members
                )).to(projection_dtype)
                valid_counts = torch.cat(tuple(
                    rows.valid_counts for rows, _ in members
                )).to(torch.int64)
                sequence_indices = torch.cat(tuple(
                    indices for _, indices in members
                ))
            else:
                values = torch.empty(
                    (0, self.config.patch_dimensions[projection_index]),
                    dtype=projection_dtype,
                    device=device,
                )
                valid_counts = torch.empty(
                    0,
                    dtype=torch.int64,
                    device=device,
                )
                sequence_indices = torch.empty(
                    0,
                    dtype=torch.int64,
                    device=device,
                )
            valid = torch.arange(
                values.shape[-1],
                dtype=torch.int64,
                device=values.device,
            )[None, :].lt(valid_counts[:, None])
            normalized = values.masked_fill(~valid, 0.0) * (
                sequence.input_scales.index_select(0, sequence_indices).to(
                    values.dtype
                )
            )
            type_values.append(normalized)
            type_indices.append(sequence_indices)
        states = self.encoder.project_content_rows(
            tuple(type_values),
            tuple(type_indices),
        )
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
        estimate = self.epsilon_ztc_estimators[0](PackedEpsilonZTCSequence(
            states=packed.values,
            document_offsets=packed.document_offsets,
            positions=packed.local_ordinals,
            query_indices=packed.continuous_positions,
            field_document_offsets=sequence.document_offsets,
            field_positions=self._field_positions(
                sequence.scale_ids,
                sequence.sequence_ordinals,
            ),
            contextualizer_layout=(
                self.epsilon_ztc_estimators[0].prepare_execution_layout(
                    packed.document_offsets,
                    packed.local_ordinals,
                )
            ),
        ))
        return epsilon_ztc_mask_logits(
            estimate.program.field.index_select(sequence.query_indices),
            sequence.conditions[:, 0],
        )

    def initialize_frontier_estimator_from_mask_counts_(
        self,
        mask_counts: torch.Tensor,
        log_relative_epsilon: torch.Tensor,
    ) -> None:
        """Install the observed sparse-tree mask law before meta-sampling."""

        for estimator in self.epsilon_ztc_estimators:
            estimator.initialize_from_mask_counts_(
                mask_counts,
                log_relative_epsilon,
                pseudocount=self.sparse_config.frontier_prior_pseudocount,
            )

    def prepare_compiled_execution_(
        self,
        *,
        maximum_documents: int | None = None,
        maximum_content_rows: int | None = None,
    ) -> "SparseMultiLODContinuousSpectralImageTokenizer":
        if maximum_documents is None or maximum_content_rows is None:
            raise ValueError(
                "open-depth sparse execution requires document and retained-"
                "row allocation estimates"
            )
        metadata_tokens_per_document = (
            self.config.metadata_rvq_stage_count + 5
        )
        maximum_sequence_rows = maximum_content_rows + maximum_documents * (
            metadata_tokens_per_document
            + self.config.epsilon_ztc_field.rvq_stage_count
        )
        self.encoder.backbone.enable_layer_recomputation_()
        self.decoder.backbone.enable_layer_recomputation_()
        self.encoder.prepare_compiled_execution_(
            maximum_documents=maximum_documents,
            maximum_sequence_rows=maximum_sequence_rows,
            prepare_expert_providers=False,
        )
        self.decoder.prepare_compiled_execution_(
            maximum_documents=maximum_documents,
            maximum_sequence_rows=maximum_sequence_rows,
            prepare_expert_providers=False,
        )
        encoder_top_k = self.config.encoder_backbone.ffn.top_k
        decoder_top_k = self.config.decoder_backbone.ffn.top_k
        if encoder_top_k != decoder_top_k:
            raise ValueError(
                "one shared QuACK lane requires matching encoder/decoder top-k"
            )
        if (
            self.config.encoder_backbone.quack_dynamic_scheduler
            != self.config.decoder_backbone.quack_dynamic_scheduler
        ):
            raise ValueError(
                "one shared QuACK lane requires one scheduler configuration"
            )
        self._quack_training_workspace = (
            prepare_shared_quack_training_workspace_(
                self,
                maximum_routed_rows=maximum_sequence_rows * encoder_top_k,
                dynamic_scheduler=(
                    self.config.encoder_backbone.quack_dynamic_scheduler
                ),
            )
        )
        for estimator in self.epsilon_ztc_estimators:
            estimator.prepare_compiled_execution_()
        return self

    def _tokenize_metadata(
        self,
        prepared: PreparedSparseMultiLOD,
    ) -> tuple[PackedIntegerMetadataTokens, PackedIntegerDescriptorRows]:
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
        return metadata, PackedIntegerDescriptorRows(
            values=decoded_values,
            document_row_offsets=rows.document_row_offsets,
        )

    def _metadata_document_token_offsets(
        self,
        prepared: PreparedSparseMultiLOD,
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
        prepared: PreparedSparseMultiLOD,
    ) -> SparseMultiLODEncoderExecutionLayout:
        """Prepare all source-prefix and attention geometry off the NFE path."""

        document_count = prepared.coefficients.document_count
        device = prepared.coefficient_tokens.content_document_offsets.device
        route_document_offsets = torch.arange(
            document_count + 1,
            dtype=torch.int64,
            device=device,
        ) * self.config.epsilon_ztc_field.rvq_stage_count
        route_prefix = prepare_packed_literal_prefix_layout(
            route_document_offsets,
            prepared.coefficient_tokens.content_document_offsets,
        )
        metadata_prefix = prepare_packed_literal_prefix_layout(
            self._metadata_document_token_offsets(prepared),
            route_prefix.document_offsets,
        )
        field_prefix = prepare_packed_literal_prefix_layout(
            torch.arange(
                document_count + 1,
                dtype=torch.int64,
                device=device,
            ),
            prepared.source_execution.content_document_offsets,
        )
        geometry = self._geometry_header(prepared)
        field_geometry_values = torch.tensor(
            tuple(zip(
                geometry.heights,
                geometry.widths,
                geometry.full_levels,
                geometry.cells_per_brick,
                geometry.admitted_scale_counts,
                strict=True,
            )),
            dtype=torch.float32,
            device=device,
        )
        coefficient_layout_geometry = torch.tensor(
            tuple(
                (
                    layout.height,
                    layout.width,
                    layout.levels,
                    layout.cells_per_brick,
                    layout.channels,
                )
                for layout in prepared.coefficients.layouts
            ),
            dtype=torch.int64,
            device=device,
        )
        document_scale_capacities = self._document_scale_capacities(
            geometry,
            device=device,
        )
        return SparseMultiLODEncoderExecutionLayout(
            route_prefix=route_prefix,
            metadata_prefix=metadata_prefix,
            backbone=self.encoder.backbone.prepare_execution_layout(
                document_offsets=metadata_prefix.document_offsets,
                positions=metadata_prefix.local_ordinals,
            ),
            field_prefix=field_prefix,
            field_contextualizer=(
                self.epsilon_ztc_estimators[0].prepare_execution_layout(
                    field_prefix.document_offsets,
                    field_prefix.local_ordinals,
                )
            ),
            field_geometry_values=field_geometry_values,
            document_scale_capacities=document_scale_capacities,
            b_route_root=begin_sparse_tree_traversal(
                document_scale_capacities,
                tuple(
                    scale.row_count
                    for scale in prepared.coefficients.scales
                ),
            ),
            coefficient_layout_geometry=coefficient_layout_geometry,
        )

    def _route_code_statistics(
        self,
        program: EpsilonZTCFieldRVQEncoding,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        return torch.stack(tuple(perplexities)), torch.stack(
            tuple(utilizations)
        )

    @staticmethod
    def _geometry_header(
        prepared: PreparedSparseMultiLOD,
    ) -> SparseMultiLODGeometryHeader:
        layouts = prepared.coefficients.layouts
        return SparseMultiLODGeometryHeader(
            heights=tuple(layout.height for layout in layouts),
            widths=tuple(layout.width for layout in layouts),
            full_levels=tuple(layout.levels for layout in layouts),
            cells_per_brick=tuple(
                layout.cells_per_brick for layout in layouts
            ),
            admitted_scale_counts=prepared.coefficients.document_scale_counts,
        )

    @staticmethod
    def _document_scale_capacities(
        geometry: SparseMultiLODGeometryHeader,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        document_count = len(geometry.heights)
        field_lengths = (
            len(geometry.widths),
            len(geometry.full_levels),
            len(geometry.cells_per_brick),
            len(geometry.admitted_scale_counts),
        )
        if document_count == 0 or any(
            length != document_count for length in field_lengths
        ):
            raise ValueError(
                "geometry header fields must describe the same nonempty pack"
            )
        capacities = []
        for height, width, full_levels, cells_per_brick, admitted in zip(
            geometry.heights,
            geometry.widths,
            geometry.full_levels,
            geometry.cells_per_brick,
            geometry.admitted_scale_counts,
            strict=True,
        ):
            if height <= 0 or width <= 0 or cells_per_brick <= 0:
                raise ValueError("geometry dimensions must be positive")
            if full_levels < 0 or full_levels >= (
                torch.iinfo(torch.int64).bits - 1
            ):
                raise ValueError("geometry full_levels exceeds address type")
            if admitted <= 0 or admitted > full_levels + 1:
                raise ValueError(
                    "admitted_scale_count must be in [1, full_levels + 1]"
                )
            document_capacities = []
            for scale in range(geometry.scale_count):
                if scale >= admitted:
                    document_capacities.append(0)
                    continue
                spatial_divisor = 1 << (
                    full_levels
                    if scale == 0
                    else full_levels - scale + 1
                )
                cells = (
                    (height // spatial_divisor)
                    * (width // spatial_divisor)
                )
                document_capacities.append(
                    -(-cells // cells_per_brick)
                )
            capacities.append(tuple(document_capacities))
        return torch.tensor(
            tuple(capacities),
            dtype=torch.int64,
            device=device,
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

    @staticmethod
    def _execution_from_scale_ordinals(
        route: SparseTreeRoute,
        scale_ordinals: tuple[torch.Tensor, ...],
    ) -> SparseTreeExecution:
        """Lower already traversed addresses without expanding the tree again."""

        logical_counts_by_scale = torch.stack(tuple(
            offsets.diff().to(torch.int64)
            for offsets in route.scale_document_offsets
        ))
        document_counts = logical_counts_by_scale.sum(dim=0)
        logical_content_document_offsets = torch.cat((
            document_counts.new_zeros(1),
            document_counts.cumsum(0),
        ))
        if route.scale_active_row_counts:
            active_row_counts = route.scale_active_row_counts
        else:
            active_row_counts = tuple(
                offsets.new_full((1,), ordinals.shape[0])
                for offsets, ordinals in zip(
                    route.scale_document_offsets,
                    scale_ordinals,
                    strict=True,
                )
            )
        total_capacity = sum(rows.shape[0] for rows in scale_ordinals)
        total_active = torch.stack(active_row_counts).sum()
        content_document_offsets = logical_content_document_offsets.clone()
        content_document_offsets[-1].fill_(total_capacity)
        scale_prefix_counts = (
            logical_counts_by_scale.cumsum(dim=0)
            - logical_counts_by_scale
        )
        document_count = document_counts.shape[0]
        documents = torch.arange(
            document_count,
            dtype=torch.int64,
            device=document_counts.device,
        )
        scale_sequence_indices = []
        tail_prefix = total_active.new_zeros(())
        scale_active_masks = []
        for scale, offsets in enumerate(route.scale_document_offsets):
            counts = logical_counts_by_scale[scale]
            scale_row_count = scale_ordinals[scale].shape[0]
            active_row_count = active_row_counts[scale].reshape(())
            active = torch.arange(
                scale_row_count,
                dtype=torch.int64,
                device=offsets.device,
            ).lt(active_row_count)
            scale_active_masks.append(active)
            padded_counts = counts.clone()
            padded_counts[-1] += scale_row_count - active_row_count
            row_documents = torch.repeat_interleave(
                documents,
                padded_counts,
                output_size=scale_row_count,
            )
            local_rows = torch.arange(
                scale_row_count,
                dtype=torch.int64,
                device=offsets.device,
            ) - torch.repeat_interleave(
                offsets[:-1],
                padded_counts,
                output_size=scale_row_count,
            )
            active_positions = (
                logical_content_document_offsets.index_select(
                    0, row_documents
                )
                + scale_prefix_counts[scale].index_select(0, row_documents)
                + local_rows
            )
            tail_positions = (
                total_active
                + tail_prefix
                + torch.arange(
                    scale_row_count,
                    dtype=torch.int64,
                    device=offsets.device,
                )
                - active_row_count
            )
            scale_sequence_indices.append(torch.where(
                active,
                active_positions,
                tail_positions,
            ))
            tail_prefix = tail_prefix + scale_row_count - active_row_count
        scale_sequence_indices_tuple = tuple(scale_sequence_indices)
        scale_ids = tuple(
            torch.full(
                (ordinals.shape[0],),
                scale,
                dtype=torch.int64,
                device=ordinals.device,
            )
            for scale, ordinals in enumerate(scale_ordinals)
        )

        def reorder(values: tuple[torch.Tensor, ...]) -> torch.Tensor:
            scale_major = torch.cat(values)
            return scale_major.new_empty(scale_major.shape).index_copy(
                0,
                torch.cat(scale_sequence_indices_tuple),
                scale_major,
            )

        return SparseTreeExecution(
            scale_ordinals=scale_ordinals,
            scale_document_offsets=route.scale_document_offsets,
            content_document_offsets=content_document_offsets,
            scale_sequence_indices=scale_sequence_indices_tuple,
            sequence_index_base=0,
            sequence_scale_ids=reorder(scale_ids),
            sequence_ordinals=reorder(scale_ordinals),
            scale_active_row_counts=active_row_counts,
            sequence_active=reorder(tuple(scale_active_masks)),
        )

    def _align_policy_targets(
        self,
        prepared: PreparedSparseMultiLOD,
        route: SparseTreeRoute,
        execution: SparseTreeExecution,
        document_scale_input_scales: torch.Tensor,
        source_content_latents: torch.Tensor,
        layout_geometry: torch.Tensor,
    ) -> SparseMultiLODOnPolicyTargets:
        """Join B-policy rows to sampled rows in work proportional to K."""

        source_scales = prepared.coefficients.scales
        band_count = max(
            len(execution.scale_ordinals),
            len(source_scales),
        )
        selected_by_source = [
            torch.zeros(
                rows.row_count,
                dtype=torch.bool,
                device=rows.values.device,
            )
            for rows in source_scales
        ]
        aligned_values = []
        aligned_valid_counts = []
        aligned_input_scales = []
        aligned_present = []
        aligned_latents = []
        document_count = prepared.coefficients.document_count
        for scale in range(band_count):
            projection_index = 0 if scale == 0 else 1
            if scale < len(execution.scale_ordinals):
                query_ordinals = execution.scale_ordinals[scale]
                query_offsets = execution.scale_document_offsets[scale]
            else:
                reference = source_scales[scale]
                query_ordinals = reference.ordinals[:0]
                query_offsets = torch.zeros(
                    document_count + 1,
                    dtype=torch.int64,
                    device=reference.ordinals.device,
                )
            query_count = query_ordinals.shape[0]
            active_row_count = (
                execution.scale_active_row_counts[scale]
                if execution.scale_active_row_counts
                else query_offsets[-1:].to(torch.int64)
            )
            query_active = torch.arange(
                query_count,
                dtype=torch.int64,
                device=query_ordinals.device,
            ).lt(active_row_count)
            capacity_offsets = query_offsets.clone()
            capacity_offsets[-1].fill_(query_count)
            query_documents = self._row_document_ids(
                capacity_offsets,
                query_count,
            )
            row_input_scales = (
                document_scale_input_scales[:, scale].index_select(
                    0,
                    query_documents,
                )[:, None]
                if scale < document_scale_input_scales.shape[1]
                else document_scale_input_scales.new_empty((0, 1))
            )
            row_geometry = layout_geometry.index_select(0, query_documents)
            row_heights = row_geometry[:, 0]
            row_widths = row_geometry[:, 1]
            row_levels = row_geometry[:, 2]
            row_cells_per_brick = row_geometry[:, 3]
            row_channels = row_geometry[:, 4]
            valid_scale = row_levels.ge(scale)
            spatial_shifts = (
                row_levels
                if scale == 0
                else row_levels - scale + 1
            ).clamp_min(0)
            spatial_divisors = torch.ones_like(
                spatial_shifts
            ).bitwise_left_shift(spatial_shifts)
            cell_counts = (
                torch.div(
                    row_heights,
                    spatial_divisors,
                    rounding_mode="floor",
                )
                * torch.div(
                    row_widths,
                    spatial_divisors,
                    rounding_mode="floor",
                )
            )
            valid_cells = (
                cell_counts - query_ordinals * row_cells_per_brick
            ).clamp_min(0).minimum(row_cells_per_brick)
            query_valid_counts = (
                valid_cells
                * row_channels
                * (1 if scale == 0 else 3)
                * valid_scale.to(torch.int64)
            ).to(torch.int32) * query_active.to(torch.int32)
            if scale >= len(source_scales):
                aligned_values.append(torch.zeros(
                    (
                        query_count,
                        self.config.patch_dimensions[projection_index],
                    ),
                    dtype=self.encoder.coefficient_projection_dtype,
                    device=query_ordinals.device,
                ))
                aligned_valid_counts.append(query_valid_counts)
                aligned_input_scales.append(row_input_scales)
                aligned_present.append(torch.zeros(
                    query_count,
                    dtype=torch.bool,
                    device=query_ordinals.device,
                ))
                aligned_latents.append(source_content_latents.new_zeros(
                    (query_count, source_content_latents.shape[-1])
                ))
                continue

            source = source_scales[scale]
            source_documents = self._row_document_ids(
                source.document_offsets,
                source.row_count,
            )
            source_indices, source_present = sparse_ordered_lookup(
                query_documents,
                query_ordinals,
                source_documents,
                source.ordinals,
            )
            source_present = source_present & query_active
            if source.row_count == 0:
                gathered_values = source.values.new_zeros(
                    (query_count, source.values.shape[-1])
                )
                gathered_valid_counts = query_valid_counts
                gathered_latents = source_content_latents.new_zeros(
                    (query_count, source_content_latents.shape[-1])
                )
            else:
                gathered_values = source.values.index_select(
                    0,
                    source_indices,
                )
                gathered_valid_counts = source.valid_counts.to(
                    torch.int32
                ).index_select(0, source_indices)
                source_sequence_indices = (
                    prepared.coefficient_tokens.scale_sequence_indices[scale]
                ).index_select(0, source_indices) - (
                    prepared.coefficient_tokens.sequence_index_base
                )
                gathered_latents = source_content_latents.index_select(
                    0,
                    source_sequence_indices,
                )
                selected_by_source[scale] = torch.zeros(
                    source.row_count,
                    dtype=torch.int64,
                    device=source.values.device,
                ).scatter_add(
                    0,
                    source_indices,
                    source_present.to(torch.int64),
                ).gt(0)
            aligned_values.append(torch.where(
                source_present[:, None],
                gathered_values,
                torch.zeros_like(gathered_values),
            ))
            aligned_valid_counts.append(torch.where(
                source_present,
                gathered_valid_counts,
                query_valid_counts,
            ))
            aligned_input_scales.append(row_input_scales)
            aligned_present.append(source_present)
            aligned_latents.append(torch.where(
                source_present[:, None],
                gathered_latents,
                torch.zeros_like(gathered_latents),
            ))
        scale_major_latents = torch.cat(tuple(aligned_latents))
        policy_content_latents = scale_major_latents.new_empty(
            scale_major_latents.shape
        ).index_copy(
            0,
            torch.cat(execution.scale_sequence_indices),
            scale_major_latents,
        )
        return SparseMultiLODOnPolicyTargets(
            route=route,
            execution=execution,
            scale_values=tuple(aligned_values),
            scale_valid_counts=tuple(aligned_valid_counts),
            scale_input_scales=tuple(aligned_input_scales),
            scale_present=tuple(aligned_present),
            ground_truth_selected=tuple(selected_by_source),
            document_scale_input_scales=document_scale_input_scales,
            content_latents=policy_content_latents,
        )

    def _project_coefficient_tokens(
        self,
        tokens,
    ) -> torch.Tensor:
        """Project the A-sampled coefficient sequence without repacking rows."""

        projection_dtype = self.encoder.coefficient_projection_dtype
        normalized = tuple(
            values.to(projection_dtype) * scale.to(projection_dtype)
            for values, scale in zip(
                tokens.scale_values,
                tokens.scale_input_scales,
                strict=True,
            )
        )
        detail_values = torch.cat(normalized[1:], dim=0)
        detail_indices = torch.cat(
            tokens.scale_sequence_indices[1:],
            dim=0,
        )
        return self.encoder.project_content_rows(
            (normalized[0], detail_values),
            (
                tokens.scale_sequence_indices[0] - tokens.sequence_index_base,
                detail_indices - tokens.sequence_index_base,
            ),
        )

    @staticmethod
    def _field_positions(
        scale_ids: torch.Tensor,
        ordinals: torch.Tensor,
    ) -> torch.Tensor:
        """Encode stable scale/Morton addresses, independent of route density.

        Six high bits name one of 64 scales and the remaining 57 bits name a
        scale-local coefficient row.  Unlike packed sequence indices, these
        coordinates do not shift when an earlier policy edge is missed or
        added, so the same short field program means the same function in A,
        B, and public decoding.
        """

        return scale_ids.to(torch.int64).bitwise_left_shift(57).bitwise_or(
            ordinals.to(torch.int64).bitwise_and((1 << 57) - 1)
        )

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
        states: torch.Tensor,
        execution: SparseTreeExecution,
        geometry: SparseMultiLODGeometryHeader,
        encoder_execution_layout: SparseMultiLODEncoderExecutionLayout,
        *,
        estimator_index: int,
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
        estimate = self.epsilon_ztc_estimators[estimator_index](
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
                contextualizer_layout=(
                    encoder_execution_layout.field_contextualizer
                ),
            )
        )
        return estimate.program

    @staticmethod
    def _align_content_sequence_by_document(
        content_latents: torch.Tensor,
        source_document_offsets: torch.Tensor,
        routed_document_offsets: torch.Tensor,
        routed_row_count: int,
    ) -> torch.Tensor:
        """Give every lossy public-route row deterministic stream semantics."""

        routed_counts = routed_document_offsets.diff().to(torch.int64)
        documents = torch.repeat_interleave(
            torch.arange(
                routed_counts.shape[0],
                dtype=torch.int64,
                device=routed_counts.device,
            ),
            routed_counts,
            output_size=routed_row_count,
        )
        local_rows = torch.arange(
            routed_row_count,
            dtype=torch.int64,
            device=routed_counts.device,
        ) - routed_document_offsets[:-1].index_select(0, documents)
        source_counts = source_document_offsets.diff().to(torch.int64)
        present = local_rows.lt(source_counts.index_select(0, documents))
        source_positions = (
            source_document_offsets[:-1].index_select(0, documents)
            + local_rows.minimum(
                source_counts.index_select(0, documents).sub(1)
            )
        )
        gathered = content_latents.index_select(0, source_positions)
        return torch.where(
            present[:, None],
            gathered,
            torch.zeros_like(gathered),
        )

    def _sample_epsilon_ztc_route(
        self,
        content_latents: torch.Tensor,
        program: EpsilonZTCFieldRVQEncoding,
        source_route: SparseTreeRoute,
        source_execution: SparseTreeExecution,
        log_relative_epsilon: torch.Tensor,
        *,
        document_scale_capacities: torch.Tensor,
        traversal_root: SparseTreeTraversalState,
        estimator_probability: float | None,
        temperature: float,
        generator: torch.Generator | None,
    ) -> tuple[SparseTreeRouteSample, torch.Tensor]:
        """Run B sequencewise over the causal latent prefix it sparsifies."""

        state = traversal_root
        root_capacities = state.root_capacities
        masks_by_scale = []
        offsets_by_scale = []
        ordinals_by_scale = []
        latents_by_scale = []
        logits_by_scale = []
        targets_by_scale = []
        active_by_scale = []
        active_counts_by_scale = []
        overflow_counts_by_scale = []
        document_log_epsilon = log_relative_epsilon.reshape(-1).expand(
            document_scale_capacities.shape[0]
        )
        while state.scale < state.scale_count:
            scale = state.scale
            active = torch.arange(
                state.ordinals.shape[0],
                dtype=torch.int64,
                device=state.ordinals.device,
            ).lt(state.row_count)
            active_by_scale.append(active)
            active_counts_by_scale.append(state.row_count)
            ordinals_by_scale.append(state.ordinals)
            source_ordinals = source_execution.scale_ordinals[scale]
            source_offsets = source_execution.scale_document_offsets[scale]
            source_documents = self._row_document_ids(
                source_offsets,
                source_ordinals.shape[0],
            )
            if source_ordinals.shape[0] == 0:
                source_present = torch.zeros_like(
                    state.ordinals,
                    dtype=torch.bool,
                )
                frontier_latents = content_latents.new_zeros(
                    (state.ordinals.shape[0], content_latents.shape[-1])
                )
                source_sequence_indices = torch.zeros_like(state.ordinals)
            else:
                source_indices, source_present = sparse_ordered_lookup(
                    state.document_ids,
                    state.ordinals,
                    source_documents,
                    source_ordinals,
                )
                source_present = source_present & active
                source_sequence_indices = source_execution.scale_sequence_indices[
                    scale
                ].index_select(0, source_indices) - (
                    source_execution.sequence_index_base
                )
                gathered = content_latents.index_select(
                    0,
                    source_sequence_indices,
                )
                frontier_latents = torch.where(
                    source_present[:, None],
                    gathered,
                    torch.zeros_like(gathered),
                )
            latents_by_scale.append(frontier_latents)
            current_offsets = torch.cat((
                state.document_row_counts.new_zeros(1),
                state.document_row_counts.cumsum(0),
            ))
            capacity_offsets = current_offsets.clone()
            capacity_offsets[-1].fill_(state.ordinals.shape[0])
            field = self.epsilon_ztc_estimators[1].rvq.decode(
                program.token_ids,
                program.token_document_offsets,
                capacity_offsets,
                self._field_positions(
                    torch.full_like(state.ordinals, scale),
                    state.ordinals,
                ),
            )
            source_field = program.field.index_select(
                source_sequence_indices
            )
            field = ContinuousEpsilonZTCField(
                log_critical_epsilon=torch.where(
                    source_present[:, None],
                    source_field.log_critical_epsilon,
                    field.log_critical_epsilon,
                ),
                precision=torch.where(
                    source_present[:, None],
                    source_field.precision,
                    field.precision,
                ),
            )
            logits = epsilon_ztc_mask_logits(
                field,
                document_log_epsilon.index_select(0, state.document_ids),
            )
            target_ordinals = source_execution.scale_ordinals[scale]
            target_offsets = source_route.scale_document_offsets[scale]
            target_documents = self._row_document_ids(
                target_offsets,
                target_ordinals.shape[0],
            )
            if target_ordinals.shape[0] == 0:
                targets = torch.zeros_like(state.ordinals, dtype=torch.uint8)
            else:
                target_indices, target_present = sparse_ordered_lookup(
                    state.document_ids,
                    state.ordinals,
                    target_documents,
                    target_ordinals,
                )
                target_present = target_present & active
                gathered_targets = source_route.scale_successor_masks[
                    scale
                ].index_select(0, target_indices)
                targets = torch.where(
                    target_present,
                    gathered_targets,
                    torch.zeros_like(gathered_targets),
                )
            logits_by_scale.append(logits)
            targets_by_scale.append(targets.to(torch.int64))
            if estimator_probability is None:
                selected_masks = logits.argmax(dim=-1).to(torch.uint8)
            else:
                learned_masks = torch.multinomial(
                    (logits.float() / temperature).softmax(dim=-1),
                    1,
                    generator=generator,
                )[:, 0].to(torch.uint8)
                use_estimator = torch.rand(
                    state.ordinals.shape[0],
                    device=state.ordinals.device,
                    generator=generator,
                ).lt(estimator_probability)
                selected_masks = torch.where(
                    use_estimator,
                    learned_masks,
                    targets,
                )
            decoded, state = advance_sparse_tree_traversal(
                state,
                selected_masks,
            )
            masks_by_scale.append(decoded.successor_masks)
            offsets_by_scale.append(decoded.document_offsets)
            overflow_counts_by_scale.append(decoded.overflow_count)
        sampled_route = SparseTreeRoute(
            scale_successor_masks=tuple(masks_by_scale),
            scale_document_offsets=tuple(offsets_by_scale),
            root_capacities=root_capacities,
            scale_active_row_counts=tuple(active_counts_by_scale),
            scale_overflow_counts=tuple(overflow_counts_by_scale),
        )
        sampled_execution = self._execution_from_scale_ordinals(
            sampled_route,
            tuple(ordinals_by_scale),
        )
        scale_major_latents = torch.cat(tuple(latents_by_scale))
        sampled_content_latents = scale_major_latents.new_empty(
            scale_major_latents.shape
        ).index_copy(
            0,
            torch.cat(sampled_execution.scale_sequence_indices),
            scale_major_latents,
        )
        return SparseTreeRouteSample(
            route=sampled_route,
            scale_ordinals=tuple(ordinals_by_scale),
            successor_logits=torch.cat(tuple(logits_by_scale)),
            successor_targets=torch.cat(tuple(targets_by_scale)),
            successor_active=torch.cat(tuple(active_by_scale)),
        ), sampled_content_latents

    def encode_dnn_with_auxiliary(
        self,
        prepared: PreparedSparseMultiLOD,
        execution_layout: SparseMultiLODEncoderExecutionLayout,
    ) -> SparseMultiLODEncoderDNNForward:
        tokens = prepared.coefficient_tokens
        with torch.profiler.record_function("sparse_encoder_metadata"):
            metadata, decoded_metadata = self._tokenize_metadata(prepared)
            geometry = self._geometry_header(prepared)
            document_scale_capacities = (
                execution_layout.document_scale_capacities
            )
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
        with torch.profiler.record_function("sparse_encoder_projection"):
            coefficient_rows = self._project_coefficient_tokens(tokens)
        source_execution = prepared.source_execution
        with torch.profiler.record_function("sparse_encoder_a_field"):
            a_program = self._estimate_epsilon_ztc_program(
                coefficient_rows,
                source_execution,
                geometry,
                execution_layout,
                estimator_index=0,
            )
        with torch.profiler.record_function("sparse_encoder_prefix_pack"):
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
        with torch.profiler.record_function("sparse_encoder_backbone"):
            hidden = self.encoder.backbone.forward_prepared(
                packed.values,
                packed.local_ordinals,
                execution_layout.backbone,
            )
            content_hidden = hidden.index_select(
                0, packed.continuous_positions
            )
            encoded = ContinuousSITEncoding(
                metadata_token_ids=metadata.token_ids,
                metadata_document_offsets=metadata.document_token_offsets,
                content_latents=self.encoder.latent_projection(
                    content_hidden
                ),
                content_document_offsets=tokens.content_document_offsets,
                metadata_rvq_fit_loss=metadata.codebook_fit_loss,
            )
        with torch.profiler.record_function("sparse_encoder_b_field"):
            b_program = self._estimate_epsilon_ztc_program(
                self.decoder.latent_embedding(encoded.content_latents),
                source_execution,
                geometry,
                execution_layout,
                estimator_index=1,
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
        prepared: PreparedSparseMultiLOD,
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
        a_route_perplexity, a_route_utilization = (
            self._route_code_statistics(a_program)
        )
        b_route_perplexity, b_route_utilization = (
            self._route_code_statistics(b_program)
        )
        sampled_policy, sampled_content_latents = (
            self._sample_epsilon_ztc_route(
                encoded.content_latents,
                b_program,
                prepared.tree_route,
                source_execution,
                prepared.log_relative_epsilon,
                document_scale_capacities=document_scale_capacities,
                traversal_root=execution_layout.b_route_root,
                estimator_probability=route_estimator_probability,
                temperature=route_sampling_temperature,
                generator=generator,
            )
        )
        policy_route = sampled_policy.route
        policy_execution = self._execution_from_scale_ordinals(
            policy_route,
            sampled_policy.scale_ordinals,
        )
        policy_targets = self._align_policy_targets(
            prepared,
            policy_route,
            policy_execution,
            document_scale_input_scales,
            encoded.content_latents,
            execution_layout.coefficient_layout_geometry,
        )._replace(content_latents=sampled_content_latents)
        row_log_relative_epsilon = (
            prepared.log_relative_epsilon.reshape(-1).expand(
                prepared.coefficients.document_count
            ).index_select(
                0,
                self._row_document_ids(
                    tokens.content_document_offsets,
                    tokens.row_count,
                ),
            )
        )
        sequence_successor_logits = epsilon_ztc_mask_logits(
            a_program.field,
            row_log_relative_epsilon,
        )
        scale_major_sequence_indices = torch.cat(
            tokens.scale_sequence_indices
        ) - tokens.sequence_index_base
        successor_logits = sequence_successor_logits.index_select(
            0, scale_major_sequence_indices
        )
        successor_targets = torch.cat(
            tokens.scale_successor_masks
        ).to(torch.int64)
        public_encoding = SparseMultiLODEncoding(
            metadata_token_ids=encoded.metadata_token_ids,
            metadata_document_offsets=(
                encoded.metadata_document_offsets
            ),
            geometry=geometry,
            geometry_word_count=(
                geometry.word_count + prepared.log_relative_epsilon.numel()
            ),
            log_relative_epsilon=prepared.log_relative_epsilon,
            content_latents=sampled_content_latents,
            content_document_offsets=(
                policy_execution.content_document_offsets
            ),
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
            a_route_stage_perplexity=a_route_perplexity,
            b_route_stage_perplexity=b_route_perplexity,
            a_route_stage_codebook_utilization=a_route_utilization,
            b_route_stage_codebook_utilization=b_route_utilization,
        )
        return SparseMultiLODEncoderForward(
            encoding=public_encoding,
            successor_logits=successor_logits,
            successor_targets=successor_targets,
            policy_successor_logits=sampled_policy.successor_logits,
            policy_successor_targets=sampled_policy.successor_targets,
            policy_successor_active=sampled_policy.successor_active,
            on_policy_targets=policy_targets,
        )

    def encode(
        self,
        prepared: PreparedSparseMultiLOD,
        execution_layout: SparseMultiLODEncoderExecutionLayout,
    ) -> SparseMultiLODEncoding:
        return self.encode_with_auxiliary(
            prepared,
            execution_layout,
        ).encoding

    def _decoder_row_scales(
        self,
        scale_document_offsets: tuple[torch.Tensor, ...],
        scale_row_counts: tuple[int, ...],
        document_scale_input_scales: torch.Tensor,
        scale_active_row_counts: tuple[torch.Tensor, ...] = (),
    ) -> tuple[torch.Tensor, ...]:
        scales = []
        for scale, (offsets, row_count) in enumerate(zip(
            scale_document_offsets,
            scale_row_counts,
            strict=True,
        )):
            capacity_offsets = offsets.clone()
            capacity_offsets[-1].fill_(row_count)
            scales.append(
                document_scale_input_scales[:, scale]
                .repeat_interleave(
                    capacity_offsets.diff().to(torch.int64),
                    output_size=row_count,
                )[:, None]
            )
        return tuple(scales)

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
        backbone_layout = self.decoder.backbone.prepare_execution_layout(
            document_offsets=metadata_prefix_layout.document_offsets,
            positions=metadata_prefix_layout.local_ordinals,
        )
        hidden = self.decoder.backbone.forward_prepared(
            packed.values,
            packed.local_ordinals,
            backbone_layout,
        )
        row_scales = self._decoder_row_scales(
            execution.scale_document_offsets,
            tuple(values.shape[0] for values in execution.scale_ordinals),
            document_scale_input_scales,
            execution.scale_active_row_counts,
        )
        content_hidden = hidden.index_select(0, content_indices)
        detail_indices = torch.cat(
            execution.scale_sequence_indices[1:],
            dim=0,
        )
        coarse_values, detail_values = self.decoder.project_content_rows(
            content_hidden,
            (execution.scale_sequence_indices[0], detail_indices),
        )
        normalized_values = (
            coarse_values,
            *detail_values.split(tuple(
                indices.shape[0]
                for indices in execution.scale_sequence_indices[1:]
            )),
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
            scale_successor_masks=route.scale_successor_masks,
            scale_input_scales=row_scales,
            scale_active=tuple(
                torch.arange(
                    ordinals.shape[0],
                    dtype=torch.int64,
                    device=ordinals.device,
                ).lt(active_count)
                for ordinals, active_count in zip(
                    execution.scale_ordinals,
                    execution.scale_active_row_counts,
                    strict=True,
                )
            ) if execution.scale_active_row_counts else (),
        )

    def _decode_epsilon_ztc_route(
        self,
        code: EpsilonZTCFieldRVQCode,
        log_relative_epsilon: torch.Tensor,
        document_scale_capacities: torch.Tensor,
    ) -> tuple[SparseTreeRoute, SparseTreeExecution]:
        """Decode the public B field directly, with no second topology model."""

        state = begin_sparse_tree_traversal(document_scale_capacities)
        masks_by_scale = []
        offsets_by_scale = []
        ordinals_by_scale = []
        document_log_epsilon = log_relative_epsilon.reshape(-1).expand(
            document_scale_capacities.shape[0]
        )
        while state.scale < state.scale_count:
            scale = state.scale
            ordinals_by_scale.append(state.ordinals)
            offsets = torch.cat((
                state.document_row_counts.new_zeros(1),
                state.document_row_counts.cumsum(0),
            ))
            field = self.epsilon_ztc_estimators[1].rvq.decode(
                code.token_ids,
                code.token_document_offsets,
                offsets,
                self._field_positions(
                    torch.full_like(state.ordinals, scale),
                    state.ordinals,
                ),
            )
            logits = epsilon_ztc_mask_logits(
                field,
                document_log_epsilon.index_select(0, state.document_ids),
            )
            decoded, state = advance_sparse_tree_traversal(
                state,
                logits.argmax(dim=-1).to(torch.uint8),
            )
            masks_by_scale.append(decoded.successor_masks)
            offsets_by_scale.append(decoded.document_offsets)
        route = SparseTreeRoute(
            scale_successor_masks=tuple(masks_by_scale),
            scale_document_offsets=tuple(offsets_by_scale),
            root_capacities=state.root_capacities,
        )
        return route, self._execution_from_scale_ordinals(
            route,
            tuple(ordinals_by_scale),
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
        source_route, source_execution = self._decode_epsilon_ztc_route(
            encoding.tree_route_code,
            encoding.log_relative_epsilon,
            document_scale_capacities,
        )
        routed_source_latents = self._align_content_sequence_by_document(
            encoding.content_latents,
            encoding.content_document_offsets,
            source_execution.content_document_offsets,
            source_execution.sequence_ordinals.shape[0],
        )
        return self._decode_execution(
            encoding._replace(
                content_latents=routed_source_latents,
                content_document_offsets=(
                    source_execution.content_document_offsets
                ),
            ),
            source_route,
            source_execution,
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
                content_document_offsets=(
                    policy.execution.content_document_offsets
                ),
            ),
            policy.route,
            policy.execution,
            document_scale_input_scales,
        )


    def forward(
        self,
        prepared: PreparedSparseMultiLOD,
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

    def update_sparse_router_bias_(self) -> None:
        self.encoder.update_sparse_router_bias_()
        self.decoder.update_sparse_router_bias_()

    def refresh_low_precision_training_state_(self) -> None:
        self.encoder.refresh_low_precision_training_state_()
        self.decoder.refresh_low_precision_training_state_()

    def scalar_2of4_optimizer_parameters(self):
        """Expose the boundary embedding support contract to the optimizer."""

        return tuple(
            specification
            for owner in (self.encoder, self.decoder)
            for specification in owner.scalar_2of4_optimizer_parameters()
        )


__all__ = [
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
]
