"""Public values and capacity workspaces for sparse multi-LOD SIT."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch.nn.attention.flex_attention import BlockMask
from de_fault_transformer.packed_literal_prefix import PackedLiteralPrefixLayout

from src.data.sparse_multilod import SparseTreeExecution, SparseTreeRoute
from src.data.sparse_metadata_triton import SparseScaleDecodeWorkspace
from .counted_coefficient_operands_triton import CountedCoefficientProjectionWorkspace
from .counted_coefficient_outputs_triton import CountedCoefficientOutputWorkspace
from .counted_epsilon_ztc_route_workspace import CountedEpsilonZTCRouteWorkspace
from .counted_epsilon_ztc_rvq_workspace import CountedEpsilonZTCFieldRVQWorkspace
from .epsilon_successor import CountedEpsilonSuccessorSequence
from .epsilon_ztc_field_types import (
    ContinuousEpsilonZTCField,
    EpsilonZTCFieldEstimate,
    EpsilonZTCFieldRVQCode,
)
from .sparse_encoder_layout_triton import SparseEncoderPrefixLayouts
from .sparse_multilod_indices_triton import SparseMultiLODIndexWorkspace
from .sparse_packed_attention import SparseAttentionBandTensors
from .sparse_route_address_select_join import SparseRouteAddressSelectJoinWorkspace
from .sparse_route_join_workspace import SparseRouteJoinWorkspace
from .spectral_image_tokenizer_transformer import PackedCausalTransformerWorkspace

class SparseMultiLODEncoderExecutionLayout(NamedTuple):
    """Background-authored prefix placement and causal attention geometry."""

    prefixes: SparseEncoderPrefixLayouts
    backbone_band: SparseAttentionBandTensors
    backbone: BlockMask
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
    route_rng_state: torch.Tensor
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
    document_scale_input_scales: torch.Tensor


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
    source_values: torch.Tensor
    source_positions: torch.Tensor
    source_present: torch.Tensor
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
    valid_counts: torch.Tensor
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
    """Existing A/B operands and direct fields retained for training evidence.

    ``*_estimator_header_states`` are the complete capacity-backed metadata
    token series.  The matching estimator packed states expose only their
    ragged device logical token terminal through the execution layout.
    """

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


class SparseMultiLODExecutionWorkspace(NamedTuple):
    """Caller-owned stable arenas reused by one complete model operation."""

    a_route: CountedEpsilonZTCRouteWorkspace
    b_route: CountedEpsilonZTCRouteWorkspace
    ground_truth_projection: CountedCoefficientProjectionWorkspace
    a_projection: CountedCoefficientProjectionWorkspace
    decoder_projection: CountedCoefficientOutputWorkspace
    a_rvq: CountedEpsilonZTCFieldRVQWorkspace
    b_rvq: CountedEpsilonZTCFieldRVQWorkspace
    route_field_decode: CountedEpsilonZTCFieldRVQWorkspace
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



class SparseMultiLODSITConfig(NamedTuple):
    """Open-depth address and compact public route-code dimensions."""

    route_prior_pseudocount: float
    scale_normalization_fractional_bits: int
    sample_weighting_function: str
    sample_weighting_count_bounds: tuple[int, int] | None
    coefficient_output_denormalization: bool



__all__ = [
    "CountedRouteSupervision",
    "SparseMultiLODAuxiliaryStates",
    "SparseMultiLODDecode",
    "SparseMultiLODDecoding",
    "SparseMultiLODEncoderExecutionLayout",
    "SparseMultiLODEncoding",
    "SparseMultiLODExecutionWorkspace",
    "SparseMultiLODForward",
    "SparseMultiLODGeometryHeader",
    "SparseMultiLODOnPolicyTargets",
    "SparseMultiLODSITConfig",
]
