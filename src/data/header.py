"""THE signal-processing header: the single import surface for coefficients.

CONSOLIDATION (2026-08-28, user directive): every consumer of coefficient
processing — sources, codec, trainers, evaluators, data-generation tools —
imports these names from this module. There is exactly one definition of
each concept below; a module elsewhere in this repository that re-implements
any of them is a defect to delete, not an alternative. This ends the
edit/restore wars by construction: the seam has one home, and a change to
the seam is a change to this header's exports.

The one concept-per-definition map:

- Refinement/serialization order: the declared product schedule
  (`dyadic_product_schedule`) and the causal product-refinement index. The
  2-D plane instance is `plane_morton_order` below — derived from the same
  schedule, not a separate 2-D helper. The former `src/data/morton.py`
  fixed-2-D implementation is deleted; the byte layout of the pre-existing
  packed-brick dataset artifact remains quarantined as private
  format-versioned code inside `coefficients.py` and is not an ordering
  anyone may import.
- Documents -> coefficients: each source compiles one value-free declared
  document layout through `lower_declared_document_layout`, attaches values
  through `materialize_prepared_source_documents`, and completes the shared
  topology through `complete_task_basis_document_layout` before materializing
  support fields and metadata.
- Coefficients -> model: `task_basis_encoder_packet` is the only
  presentation of coefficients and metadata to the transformer. Neural
  embedding/unembedding of coefficient rows exists exactly once, on the
  model: `encoder.basis_row_embedding` / `decoder.basis_row_unembedding`
  applied by `src/dnn/modules/task_basis_operations.embed_task_basis_rows`
  (not imported here — the model layer sits above this header).
- Ragged composition: `pack_basis_autoencoding_packets` concatenates complete
  document relations and rebases every named foreign-key namespace. It does
  not reopen a source, reinterpret coefficient coordinates, or create a
  cross-document attention relation.
- Selection: `select_coefficient_row_pdf_budget` is THE value-free selection
  reduction. Every source supplies one complete-row PDF and scalar
  coefficient-row budget; `coefficient_row_replay_uniforms` lowers operational
  replay identity without adding a policy coordinate. The separate
  `materialize_selected_task_basis_documents` operation adjusts selected
  geometry and attaches the selected values, retained energy, and post-analysis
  rate receipt.
- Alignment: `align_basis_rows` uses the one source-authored identity join over
  `(document_ids, complete_row_positions)`.
- Bounded causal execution: `local_causal_reachable_rows` is the one exact
  present-row cone union; document continuation schedules and receipts consume
  that same relation without an alternate offsets-bearing reachability API.
- Support/value measurement: bounded `basis_coefficient_metric_covers` feed
  the one mergeable `TaskBasisCoefficientMetricAccumulator`.
"""

from __future__ import annotations

import torch

from .haar import (
    PackedSubbands,
    analyze_flat_values as analyze_haar_flat_values,
    analyze_requested_haar_support,
    butterfly_fold,
    butterfly_unfold,
    haar_idwt2,
    requested_haar_raster_support,
)
from .coefficients import (
    CoefficientBatch,
    CoefficientDocument,
    CoefficientLayout,
    CoefficientSubbands,
    coefficient_band_slices,
    unpack_subbands,
)

from .basis_geometry import (
    stacked_axis_records,
    BASIS_GEOMETRY_AXIS_RECORD,
    BASIS_GEOMETRY_REFINEMENT_STAGE_EVENT_RECORD,
    BASIS_GEOMETRY_SUMMARY_RECORD,
    SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN,
    SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN,
    pack_basis_geometry,
    select_records,
)
from .basis_refinement_graph import (
    edge_parent_positions,
    critical_epsilon_field,
    refinement_topology,
)
from .basis_rejection import (
    CoefficientRowPDFSelection,
    PackedDocumentLogEpsilonProbabilityMeasure,
    coefficient_row_replay_uniforms,
    document_coefficient_row_budgets,
    epsilon_ztc_complete_coefficient_row_pdf,
    select_coefficient_row_pdf_budget,
    uniform_complete_coefficient_row_pdf,
)
from .source_sampling import (
    box_muller_normal,
    coordinate_uniforms,
    counter_uniforms,
    exclusive_prefix_offsets,
    float_range,
    integer_range,
    mix_uint64,
    mixed_stream_seed,
    packed_owner_ids,
    packed_owner_local_positions,
    unsigned_remainder,
)
from .basis_rows import (
    BasisCompleteRowIdentityJoin,
    COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
    PackedBasisLayout,
    PackedBasisGraphField,
    PackedBasisRowLayout,
    PackedBasisRateObservations,
    PackedBasisCriticalEpsilonField,
    PackedBasisRefinementTopology,
    document_coefficient_value_l2_rms,
    live_row_energy,
    live_scalar_mask,
    PackedBasisRows,
    RealizedTaskBasisSelectionRateReceipt,
    align_basis_rows,
    basis_complete_row_storage_positions,
    basis_row_layout_document_scalar_counts,
    basis_rows_with_values,
    basis_graph_field_document_relation,
    join_basis_complete_row_identity_positions,
    select_basis_layout_positions,
    select_basis_row_layout_positions,
)
from .document_lowering import (
    CompleteTaskBasisDocumentLayout,
    CompleteTaskBasisDocuments,
    ExplicitCoefficientDocumentLayout,
    PackedGeometryPayloadRows,
    PreparedSourceDocumentLayout,
    PreparedSourceDocumentValues,
    SelectedTaskBasisDocumentLayout,
    SelectedTaskBasisDocuments,
    TaskBasisGeometryLayout,
    complete_task_basis_document_layout,
    complete_task_basis_documents,
    complete_task_basis_rows,
    concatenate_geometry_payload_rows,
    empty_geometry_payload_rows,
    lower_declared_document_layout,
    materialize_prepared_source_documents,
    materialize_selected_task_basis_documents,
    pack_explicit_coefficient_document_layouts,
    pack_geometry_payload_row_documents,
    pack_task_basis_geometry_layouts,
    support_rms_log2_q16,
)
from .rate_distortion_prior import (
    RateDistortionPriorRows,
    complete_coefficient_rate_distortion_prior,
)
from .coefficient_population_preconditioning import (
    CoefficientPopulationPreconditioning,
    CoefficientPopulationSigmaEntry,
    CoefficientRowPopulationCoordinateLaw,
    PackedCoefficientPopulationSigma,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
    bind_coefficient_population_preconditioning,
    bind_configured_coefficient_preconditioning,
    coefficient_population_preconditioning_from_mapping,
    coefficient_population_sigmas,
    pack_coefficient_population_sigma,
    precondition_coefficient_values,
    restore_coefficient_values,
)
from .sampled_fields import (
    PackedSampledFieldGeometry,
    PackedSampledFieldSourceEvidence,
    PackedSampledFields,
    packed_sampled_field_geometry,
)
from .finite_product_chirplet import (
    CHIRP_RATE_Q16_DENOMINATOR,
    FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD,
    FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD,
    PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY,
    FiniteProductChirpletAnalysisPlan,
    FiniteProductChirpletDocumentValueSelection,
    FiniteProductChirpletRequestedValuePlan,
    FiniteProductRequestedSourceBlockRelation,
    FiniteProductChirpletValueGenerator,
    FiniteProductPyramidEmission,
    FiniteProductPyramidRequestedValueRelation,
    FiniteProductPyramidStructure,
    PackedFiniteProductBlockCoordinates,
    FiniteProductChirpletDocumentAnalysis,
    analyze_finite_product_chirplets,
    analyze_selected_finite_product_chirplets,
    apply_finite_product_pyramid_inverse_values,
    apply_finite_product_pyramid_requested_values,
    apply_finite_product_pyramid_values,
    compile_finite_product_chirplet_requested_values,
    compile_finite_product_chirplet_structure,
    compile_finite_product_pyramid_requested_values,
    compile_finite_product_pyramid_structure,
    finite_product_block_coordinates,
    finite_product_requested_source_block_relation,
    restore_finite_product_requested_source_blocks,
    synthesize_finite_product_chirplets,
)
from .finite_product_chirplet_documents import (
    FiniteProductSourceDocumentPlan,
    FiniteProductTaskBasisDocumentPlan,
    compile_finite_product_task_basis_document_plan,
    materialize_finite_product_task_basis_documents,
)
from .audio_chirplet_frame import (
    AudioChirpletPyramidGenerator,
    AudioChirpletWindowPyramidStructure,
    AudioChirpletWindowSupport,
    audio_chirplet_root_time_extent,
    compile_audio_chirplet_window_pyramid_structure,
    compile_audio_chirplet_window_support,
)
from .model_tensor_packets import (
    BasisEncoderTensorPacket,
    PackedBasisAutoencoding,
    pack_basis_autoencoding_packets,
    task_basis_encoder_packet,
)
from .task_basis_types import (
    AnalyzedTaskBasisSource,
    CoefficientRowSelectionPreparation,
    PreparedTaskBasisAutoencoding,
    PreparedTaskBasisMicrobatch,
    UniformIntegerCoefficientRowBudgetDistribution,
)
from .epsilon_ztc_estimator_relation import (
    PackedEpsilonZTCCandidateEdges,
    PackedEpsilonZTCCensoredSequenceLayout,
    PreparedEpsilonZTCRelation,
    prepare_epsilon_ztc_relation,
)
from .frozen_epsilon_ztc_edge_field import (
    FROZEN_EPSILON_ZTC_EDGE_FIELD_PAYLOAD_VERSION,
    FrozenEpsilonZTCArtifactIdentity,
    FrozenEpsilonZTCEdgeFieldBinding,
    FrozenEpsilonZTCEdgeFieldPayload,
    FrozenEpsilonZTCEdgeFieldRequest,
    FrozenEpsilonZTCEdgeFieldResponse,
    FrozenEpsilonZTCModelIdentity,
    bind_frozen_epsilon_ztc_edge_field,
)
from .source_authority import (
    ImmutableCoefficientDocumentAuthority,
    ImmutableSourceIntervalIdentity,
    canonical_immutable_tensor_product_sha256,
)
from .local_causal_cones import (
    local_causal_cone_starts,
    local_causal_reachable_rows,
    maximal_capacity_partition,
)
from .product_refinement import (
    PackedCausalRootSpans,
    ProductRefinementSchedule,
    bounded_maximum_stage,
    concatenate_offsets,
    leading_bases,
    source_order_values,
    mixed_radix_coordinates,
    mixed_radix_ordinals,
    _event_digits,
    _schedule_suffix_divisors,
    causal_product_order,
    construct_product_refinement_index,
    dyadic_product_schedule,
    lexicographic_relation_order,
    pack_product_refinement_indices,
    refinement_schedule_event_rows,
)
from .task_basis_document_execution import (
    PackedTaskBasisDocumentContinuationSchedule,
    TaskBasisDocumentContinuationSpan,
    TaskBasisDocumentReceiptRelation,
    TaskBasisNormalizedRowError,
    accumulate_task_basis_document_span_receipt_relation,
    allocate_task_basis_document_receipt_relation,
    materialize_task_basis_document_rows,
    task_basis_complete_population_normalized_span_error,
    task_basis_document_continuation_schedule,
    task_basis_document_continuation_span,
)
from .task_basis_microbatch_sampling import (
    TaskBasisMicrobatchSelection,
    TaskBasisSourceDocumentGroup,
    task_basis_microbatch_source_groups,
    uniform_task_basis_microbatch_selections,
)
from .task_metric_relation import (
    BasisCoefficientMetricCover,
    GroupedCoordinateCovarianceAccumulator,
    PrimaryTaskBasisDocumentMetrics,
    TaskBasisCoefficientMetricAccumulator,
    TaskBasisCoefficientMetricSummary,
    TaskMetricRelation,
    TaskMetricTable,
    accumulate_task_basis_coefficient_metric_cover_,
    accumulate_grouped_coordinate_covariance_,
    accumulate_normalized_group_histogram_counts_,
    allocate_task_basis_coefficient_metric_accumulator,
    allocate_grouped_coordinate_covariance_accumulator,
    allocate_normalized_group_histogram_counts,
    basis_coefficient_metric_cover_from_layout,
    basis_coefficient_metric_covers,
    epsilon_rate_observation_metric_table,
    finalize_task_basis_coefficient_metric_accumulator,
    finalize_normalized_group_histogram_kl,
    finalize_grouped_coordinate_covariance,
    merge_grouped_coordinate_covariance_accumulator_,
    merge_task_basis_coefficient_metric_accumulator_,
    normalized_group_histogram_kl,
    realized_coefficient_selection_metric_table,
    task_metric_table,
    task_basis_coordinate_metric_relation,
)
from .grouped_reductions import grouped_mean, grouped_sum
from .packed_literal_interleave import (
    PackedLiteralPrefixLayout,
    prepare_packed_literal_prefix_layout,
)
from .audio_chirplet_synthesis import (
    PackedAudioChirpletSynthesis,
    RecoveredAudioChirpletFunctional,
    recovered_audio_chirplet_functional,
    synthesize_audio_chirplets,
)
from .haar_source_form import (
    HaarSynthesisGeometry,
    haar_synthesis_geometry,
    synthesize_haar_raster_amplitudes,
)


def schedule_morton_digits(
    coordinates: torch.Tensor,
    schedule: ProductRefinementSchedule,
) -> torch.Tensor:
    """Decode full-depth generalized-Morton digits for finest-lattice rows.

    This is the one public digit decoder; it applies the same per-event
    reduction the causal index construction uses internally.
    """

    values = torch.as_tensor(coordinates, dtype=torch.int64)
    event_count = schedule.stage_event_axis_ids.shape[0]
    stage_count = schedule.stage_event_offsets.shape[0] - 1
    stages = torch.full(
        (values.shape[0],),
        stage_count,
        dtype=torch.int64,
        device=values.device,
    )
    positions = torch.arange(
        values.shape[0],
        dtype=torch.int64,
        device=values.device,
    )
    divisors, axis_ids, radices = _schedule_suffix_divisors(
        schedule,
        device=values.device,
    )
    return torch.stack(
        tuple(
            _event_digits(
                values,
                stages,
                positions,
                event,
                divisors,
                axis_ids,
                radices,
            )
            for event in range(event_count)
        ),
        dim=1,
    )


def schedule_morton_order(
    coordinates: torch.Tensor,
    schedule: ProductRefinementSchedule,
) -> torch.Tensor:
    """Order finest-lattice coordinates by their declared-schedule digits."""

    return lexicographic_relation_order(
        schedule_morton_digits(coordinates, schedule)
    )


def plane_morton_order(
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The 2-D plane instance of the declared synchronized dyadic order.

    Returns ``(order, inverse)``: ``order`` maps Morton rank to row-major
    plane index; ``inverse`` maps plane index to rank. Identical to the
    generic schedule order on two axes — there is no separate 2-D Morton
    implementation in this repository.
    """

    schedule = dyadic_product_schedule(torch.tensor([height, width]), 0)
    rows, columns = torch.meshgrid(
        torch.arange(height, dtype=torch.int64, device=device),
        torch.arange(width, dtype=torch.int64, device=device),
        indexing="ij",
    )
    coordinates = torch.stack(
        (rows.reshape(-1), columns.reshape(-1)),
        dim=1,
    )
    order = schedule_morton_order(coordinates, schedule)
    inverse = torch.empty_like(order)
    inverse.scatter_(
        0,
        order,
        torch.arange(order.shape[0], dtype=torch.int64, device=order.device),
    )
    return order, inverse


__all__ = [
    "box_muller_normal",
    "coordinate_uniforms",
    "counter_uniforms",
    "stacked_axis_records",
    "source_order_values",
    "packed_owner_local_positions",
    "packed_owner_ids",
    "live_scalar_mask",
    "live_row_energy",
    "leading_bases",
    "local_causal_cone_starts",
    "local_causal_reachable_rows",
    "maximal_capacity_partition",
    "integer_range",
    "float_range",
    "haar_idwt2",
    "analyze_haar_flat_values",
    "analyze_requested_haar_support",
    "PackedSubbands",
    "haar_synthesis_geometry",
    "document_coefficient_value_l2_rms",
    "concatenate_offsets",
    "butterfly_unfold",
    "butterfly_fold",
    "bounded_maximum_stage",
    "BASIS_GEOMETRY_AXIS_RECORD",
    "BASIS_GEOMETRY_REFINEMENT_STAGE_EVENT_RECORD",
    "BASIS_GEOMETRY_SUMMARY_RECORD",
    "SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN",
    "SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN",
    "CHIRP_RATE_Q16_DENOMINATOR",
    "CoefficientBatch",
    "CoefficientDocument",
    "CoefficientLayout",
    "CoefficientSubbands",
    "BasisEncoderTensorPacket",
    "AudioChirpletPyramidGenerator",
    "AudioChirpletWindowPyramidStructure",
    "AudioChirpletWindowSupport",
    "BasisCompleteRowIdentityJoin",
    "BasisCoefficientMetricCover",
    "GroupedCoordinateCovarianceAccumulator",
    "PrimaryTaskBasisDocumentMetrics",
    "COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID",
    "CompleteTaskBasisDocumentLayout",
    "CompleteTaskBasisDocuments",
    "CoefficientRowSelectionPreparation",
    "CoefficientRowPDFSelection",
    "PackedDocumentLogEpsilonProbabilityMeasure",
    "PackedEpsilonZTCCandidateEdges",
    "PackedEpsilonZTCCensoredSequenceLayout",
    "CoefficientPopulationPreconditioning",
    "CoefficientPopulationSigmaEntry",
    "CoefficientRowPopulationCoordinateLaw",
    "ExplicitCoefficientDocumentLayout",
    "FROZEN_EPSILON_ZTC_EDGE_FIELD_PAYLOAD_VERSION",
    "FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD",
    "FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD",
    "FiniteProductChirpletAnalysisPlan",
    "FiniteProductChirpletDocumentValueSelection",
    "FiniteProductChirpletRequestedValuePlan",
    "FiniteProductChirpletValueGenerator",
    "FiniteProductPyramidEmission",
    "FiniteProductPyramidRequestedValueRelation",
    "FiniteProductPyramidStructure",
    "FrozenEpsilonZTCArtifactIdentity",
    "FrozenEpsilonZTCEdgeFieldBinding",
    "FrozenEpsilonZTCEdgeFieldPayload",
    "FrozenEpsilonZTCEdgeFieldRequest",
    "FrozenEpsilonZTCEdgeFieldResponse",
    "FrozenEpsilonZTCModelIdentity",
    "HaarSynthesisGeometry",
    "ImmutableCoefficientDocumentAuthority",
    "ImmutableSourceIntervalIdentity",
    "canonical_immutable_tensor_product_sha256",
    "RealizedTaskBasisSelectionRateReceipt",
    "SelectedTaskBasisDocumentLayout",
    "SelectedTaskBasisDocuments",
    "TaskMetricRelation",
    "TaskMetricTable",
    "TaskBasisGeometryLayout",
    "AnalyzedTaskBasisSource",
    "TaskBasisDocumentContinuationSpan",
    "TaskBasisDocumentReceiptRelation",
    "TaskBasisNormalizedRowError",
    "TaskBasisMicrobatchSelection",
    "TaskBasisSourceDocumentGroup",
    "PackedBasisAutoencoding",
    "PackedBasisRateObservations",
    "PackedBasisLayout",
    "PackedBasisGraphField",
    "PackedBasisRowLayout",
    "PackedBasisCriticalEpsilonField",
    "PackedBasisRefinementTopology",
    "PackedBasisRows",
    "PackedTaskBasisDocumentContinuationSchedule",
    "PackedAudioChirpletSynthesis",
    "PackedGeometryPayloadRows",
    "PackedLiteralPrefixLayout",
    "PackedCausalRootSpans",
    "PackedCoefficientRowBoundary",
    "PackedCoefficientRowStatisticalCoordinates",
    "PackedCoefficientPopulationSigma",
    "PackedFiniteProductBlockCoordinates",
    "FiniteProductChirpletDocumentAnalysis",
    "PackedSampledFieldGeometry",
    "PackedSampledFieldSourceEvidence",
    "PackedSampledFields",
    "PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY",
    "ProductRefinementSchedule",
    "PreparedEpsilonZTCRelation",
    "PreparedTaskBasisAutoencoding",
    "PreparedTaskBasisMicrobatch",
    "PreparedSourceDocumentLayout",
    "PreparedSourceDocumentValues",
    "RecoveredAudioChirpletFunctional",
    "align_basis_rows",
    "basis_complete_row_storage_positions",
    "basis_row_layout_document_scalar_counts",
    "basis_rows_with_values",
    "basis_graph_field_document_relation",
    "bind_frozen_epsilon_ztc_edge_field",
    "bind_configured_coefficient_preconditioning",
    "bind_coefficient_population_preconditioning",
    "coefficient_population_preconditioning_from_mapping",
    "analyze_finite_product_chirplets",
    "analyze_selected_finite_product_chirplets",
    "apply_finite_product_pyramid_requested_values",
    "apply_finite_product_pyramid_values",
    "basis_coefficient_metric_cover_from_layout",
    "basis_coefficient_metric_covers",
    "TaskBasisCoefficientMetricAccumulator",
    "TaskBasisCoefficientMetricSummary",
    "accumulate_task_basis_coefficient_metric_cover_",
    "allocate_task_basis_coefficient_metric_accumulator",
    "finalize_task_basis_coefficient_metric_accumulator",
    "merge_task_basis_coefficient_metric_accumulator_",
    "accumulate_grouped_coordinate_covariance_",
    "allocate_grouped_coordinate_covariance_accumulator",
    "finalize_grouped_coordinate_covariance",
    "merge_grouped_coordinate_covariance_accumulator_",
    "epsilon_rate_observation_metric_table",
    "causal_product_order",
    "construct_product_refinement_index",
    "coefficient_population_sigmas",
    "coefficient_band_slices",
    "apply_finite_product_pyramid_inverse_values",
    "compile_finite_product_chirplet_structure",
    "compile_finite_product_task_basis_document_plan",
    "compile_finite_product_chirplet_requested_values",
    "compile_finite_product_pyramid_structure",
    "compile_finite_product_pyramid_requested_values",
    "compile_audio_chirplet_window_pyramid_structure",
    "compile_audio_chirplet_window_support",
    "coefficient_row_replay_uniforms",
    "complete_task_basis_document_layout",
    "complete_task_basis_documents",
    "complete_task_basis_rows",
    "concatenate_geometry_payload_rows",
    "document_coefficient_row_budgets",
    "epsilon_ztc_complete_coefficient_row_pdf",
    "dyadic_product_schedule",
    "edge_parent_positions",
    "exclusive_prefix_offsets",
    "mix_uint64",
    "mixed_stream_seed",
    "mixed_radix_coordinates",
    "mixed_radix_ordinals",
    "empty_geometry_payload_rows",
    "finite_product_block_coordinates",
    "finite_product_requested_source_block_relation",
    "FiniteProductRequestedSourceBlockRelation",
    "FiniteProductSourceDocumentPlan",
    "FiniteProductTaskBasisDocumentPlan",
    "lexicographic_relation_order",
    "lower_declared_document_layout",
    "materialize_prepared_source_documents",
    "materialize_selected_task_basis_documents",
    "materialize_finite_product_task_basis_documents",
    "pack_explicit_coefficient_document_layouts",
    "pack_geometry_payload_row_documents",
    "pack_task_basis_geometry_layouts",
    "packed_sampled_field_geometry",
    "support_rms_log2_q16",
    "join_basis_complete_row_identity_positions",
    "pack_basis_autoencoding_packets",
    "pack_coefficient_population_sigma",
    "pack_basis_geometry",
    "pack_product_refinement_indices",
    "plane_morton_order",
    "restore_finite_product_requested_source_blocks",
    "requested_haar_raster_support",
    "critical_epsilon_field",
    "refinement_topology",
    "realized_coefficient_selection_metric_table",
    "refinement_schedule_event_rows",
    "REFINED_BASIS_ROW_PROJECTION_FAMILY_ID",
    "RateDistortionPriorRows",
    "UniformIntegerCoefficientRowBudgetDistribution",
    "complete_coefficient_rate_distortion_prior",
    "precondition_coefficient_values",
    "prepare_epsilon_ztc_relation",
    "prepare_packed_literal_prefix_layout",
    "recovered_audio_chirplet_functional",
    "restore_coefficient_values",
    "schedule_morton_digits",
    "schedule_morton_order",
    "select_records",
    "select_basis_layout_positions",
    "select_basis_row_layout_positions",
    "select_coefficient_row_pdf_budget",
    "synthesize_audio_chirplets",
    "synthesize_finite_product_chirplets",
    "synthesize_haar_raster_amplitudes",
    "task_basis_encoder_packet",
    "accumulate_task_basis_document_span_receipt_relation",
    "allocate_task_basis_document_receipt_relation",
    "materialize_task_basis_document_rows",
    "task_basis_complete_population_normalized_span_error",
    "task_basis_document_continuation_schedule",
    "task_basis_document_continuation_span",
    "task_basis_microbatch_source_groups",
    "uniform_task_basis_microbatch_selections",
    "uniform_complete_coefficient_row_pdf",
    "accumulate_normalized_group_histogram_counts_",
    "allocate_normalized_group_histogram_counts",
    "finalize_normalized_group_histogram_kl",
    "normalized_group_histogram_kl",
    "grouped_mean",
    "grouped_sum",
    "task_metric_table",
    "task_basis_coordinate_metric_relation",
    "unsigned_remainder",
    "unpack_subbands",
    "audio_chirplet_root_time_extent",
]
